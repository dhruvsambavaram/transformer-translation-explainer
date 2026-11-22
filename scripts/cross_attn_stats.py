"""Does cross-attention look at the right French word? Calibrated over the 1,000 test sentences.

    python scripts/cross_attn_stats.py

For English words with an unambiguous French counterpart (dog -> chien, snow -> neige, ...), take the decoder
step that WRITES that word (teacher-forced on the reference: the query is the previous token's row) and ask,
per decoder layer and per head:
  - hit rate: is the French word the most-attended French token (ignoring <bos>, final punctuation, <eos>)?
  - weight: how much attention lands on it (summed over its pieces)
  - chance: the same weight if attention were uniform (1 / sentence length)
Only pairs where the French counterpart appears exactly once in the sentence are counted.
Also prints the visualizer's example (Un chien noir court dans la neige.: the steps after "A" and "A black").
Note runs/base-s42 is a retrain of the shipped checkpoint and gives identical numbers.
Models: the shipped original, the fixed-init one, and 3 seeds of each recipe (runs/base-s4*, runs/small-emb-s4*).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_pairs, load_tokenizers  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, load_model  # noqa: E402

# English word -> French word forms (lower-case). Picked to be unambiguous in Multi30k captions.
LEXICON = {
    'dog': ['chien'], 'dogs': ['chiens'], 'man': ['homme'], 'men': ['hommes'], 'woman': ['femme'], 'women': ['femmes'],
    'boy': ['garçon'], 'girl': ['fille'], 'child': ['enfant'], 'children': ['enfants'], 'people': ['personnes', 'gens'],
    'street': ['rue'], 'water': ['eau'], 'snow': ['neige'], 'beach': ['plage'], 'grass': ['herbe'], 'hat': ['chapeau'],
    'shirt': ['chemise'], 'jacket': ['veste'], 'bike': ['vélo'], 'bicycle': ['vélo'], 'car': ['voiture'], 'guitar': ['guitare'],
    'ball': ['balle', 'ballon'], 'crowd': ['foule'], 'group': ['groupe'], 'building': ['bâtiment'], 'table': ['table'],
    'red': ['rouge', 'rouges'], 'blue': ['bleu', 'bleue', 'bleus', 'bleues'], 'black': ['noir', 'noire', 'noirs', 'noires'],
    'white': ['blanc', 'blanche', 'blancs', 'blanches'], 'green': ['vert', 'verte', 'verts', 'vertes'],
    'yellow': ['jaune', 'jaunes'], 'two': ['deux'], 'three': ['trois'], 'young': ['jeune', 'jeunes'],
    'small': ['petit', 'petite'], 'little': ['petit', 'petite'], 'large': ['grand', 'grande'], 'big': ['grand', 'grande'],
    'stage': ['scène'], 'field': ['terrain', 'champ'], 'wall': ['mur'], 'city': ['ville'], 'baby': ['bébé'],
}


def word_spans(pieces):
    """Group SentencePiece pieces into words: [(word, [piece indices])], indices are into `pieces`."""
    spans = []
    for k, p in enumerate(pieces):
        if p.startswith('▁') or not spans:
            spans.append([p.lstrip('▁'), [k]])
        else:
            spans[-1][0] += p
            spans[-1][1].append(k)
    return [(w.lower(), ks) for w, ks in spans]


def parking(pieces):
    """Indices into [<bos>] + pieces + [<eos>] where attention 'parks'."""
    S = len(pieces) + 2
    return {0, S - 1} | ({S - 2} if pieces and pieces[-1] in ('▁.', '.', '▁!', '!', '▁?', '?') else set())


def measure(model, fr, en, pairs):
    hits, weights, chance, chance_hit, n_words = [], [], [], [], 0
    for fr_text, en_text in pairs:
        fp, ep = fr.encode(fr_text, out_type=str), en.encode(en_text, out_type=str)
        fwords, ewords = word_spans(fp), word_spans(ep)
        targets = []  # (english piece index of the word's first piece, french piece indices of the counterpart)
        for w, eks in ewords:
            forms = LEXICON.get(w)
            if not forms:
                continue
            match = [ks for fw, ks in fwords if fw.strip('.,!?') in forms]
            if len(match) == 1:
                targets.append((eks[0], match[0]))
        if not targets:
            continue
        src = torch.tensor([[BOS_ID] + fr.encode(fr_text) + [EOS_ID]])
        tgt = torch.tensor([[BOS_ID] + en.encode(en_text)])
        with torch.no_grad():
            src_mask, tgt_mask = model.make_src_mask(src), model.make_tgt_mask(tgt)
            memory = model.encode(src, src_mask)
            x = model.pos_encoding(model.tgt_embedding(tgt) * model.d_model ** 0.5)
            cross = []
            for layer in model.decoder_layers:
                x, _, cw = layer(x, memory, src_mask, tgt_mask)
                cross.append(cw[0])  # [heads, T, S]
        A = torch.stack(cross).numpy()  # [layers, heads, T, S]
        S = A.shape[-1]
        park = parking(fp)
        cand = np.array([j not in park for j in range(S)])
        for e_first, f_ks in targets:
            row = A[:, :, e_first, :]  # query = the token BEFORE the English word (row e_first in [bos]+pieces)
            row = np.concatenate([row, row.mean(1, keepdims=True)], 1)  # heads + mean -> [layers, H+1, S]
            fj = [k + 1 for k in f_ks]  # +1 for <bos>
            w = row[..., fj].sum(-1)
            masked = np.where(cand, row, -1)
            top = masked.argmax(-1)
            hits.append(np.isin(top, fj))
            weights.append(w)
            chance.append(len(fj) / S)
            chance_hit.append(len(fj) / cand.sum())
            n_words += 1
    return np.array(hits), np.array(weights), np.array(chance), np.array(chance_hit), n_words


def example(model, fr, en, prefix):
    fr_text = 'Un chien noir court dans la neige.'
    pieces = ['<bos>'] + fr.encode(fr_text, out_type=str) + ['<eos>']
    src = torch.tensor([[BOS_ID] + fr.encode(fr_text) + [EOS_ID]])
    tgt = torch.tensor([[BOS_ID] + en.encode(prefix)])
    with torch.no_grad():
        src_mask, tgt_mask = model.make_src_mask(src), model.make_tgt_mask(tgt)
        memory = model.encode(src, src_mask)
        x = model.pos_encoding(model.tgt_embedding(tgt) * model.d_model ** 0.5)
        out = []
        for layer in model.decoder_layers:
            x, _, cw = layer(x, memory, src_mask, tgt_mask)
            out.append(cw[0, :, -1].mean(0).numpy())
        nxt = en.id_to_piece(int(model.output_projection(x[0, -1]).argmax()))
    return nxt, [sorted(zip(pieces, r.round(2)), key=lambda t: -t[1])[:3] for r in out]


def main():
    pairs = load_pairs('test_2016_flickr')
    models = [('original (shipped)', 'checkpoints/transformer_best.pth', 'tokenizers'),
              ('fixed (small-emb-s42)', 'runs/small-emb-s42/model.pth', 'runs/small-emb-s42')]
    models += [(f'base-s{s}', f'runs/base-s{s}/model.pth', f'runs/base-s{s}') for s in (42, 43, 44)]
    models += [(f'small-emb-s{s}', f'runs/small-emb-s{s}/model.pth', f'runs/small-emb-s{s}') for s in (43, 44)]
    report = {}
    for name, ckpt, toks in models:
        fr, en = load_tokenizers(toks)
        model = load_model(ckpt)
        hits, w, chance, chit, n = measure(model, fr, en, pairs)
        H = w.shape[2] - 1
        r = {'words': n, 'chance_weight': round(float(chance.mean()), 3), 'chance_hit': round(float(chit.mean()), 3), 'layers': []}
        print(f'── {name}: {n} word pairs · chance weight {chance.mean():.2f} · chance hit {chit.mean():.2f}')
        for l in range(w.shape[1]):
            heads = [{'hit': round(float(hits[:, l, h].mean()), 3), 'weight': round(float(w[:, l, h].mean()), 3)} for h in range(H + 1)]
            r['layers'].append({'mean_of_heads': heads[H], 'heads': heads[:H]})
            print(f'  layer {l + 1}  mean-of-heads hit {heads[H]["hit"]:.2f} weight {heads[H]["weight"]:.2f}  |  heads: '
                  + '  '.join(f'h{h + 1} {heads[h]["hit"]:.2f}/{heads[h]["weight"]:.2f}' for h in range(H)))
        r['example'] = {}
        for prefix in ('A', 'A black'):
            nxt, ex = example(model, fr, en, prefix)
            r['example'][prefix] = {'next': nxt, 'layers': [[[p, float(v)] for p, v in e] for e in ex]}
            print(f'  example "{prefix} ▸ {nxt}":  ' + '  |  '.join(f'L{l + 1}: ' + ', '.join(f'{p} {v:.2f}' for p, v in e) for l, e in enumerate(ex)))
        report[name] = r
    Path('results/cross_attention.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
