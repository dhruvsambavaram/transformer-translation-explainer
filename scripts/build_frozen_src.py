"""Precompute the frozen French banks for the static-vs-contextual experiment (post 4).

    python scripts/build_frozen_src.py fasttext bpemb camembert-static camembert

Needs, in data/pretrained/ (gitignored):
  fasttext/cc.fr.300.vec.gz                        https://fasttext.cc/docs/en/crawl-vectors.html
  bpemb/fr.wiki.bpe.vs5000.model + .d300.w2v.txt   https://bpemb.h-its.org/fr/
  hf/ (HF_HOME) with almanach/camembert-base       https://huggingface.co/almanach/camembert-base
Writes data/pretrained/banks/<name>.pt: {bank [rows, dim] fp16, units [rows], lookup {french sentence: ids},
contextual, stats}. Covers every French sentence of train / val / test_2016_flickr.
"""
import gzip
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_pairs  # noqa: E402
from transformer_mt.frozen_src import BANK_DIR, OFFSET, words  # noqa: E402
from transformer_mt.model import UNK_ID  # noqa: E402

P = Path('data/pretrained')


def sentences():
    seen, out = set(), []
    for split in ('train', 'val', 'test_2016_flickr'):
        for fr, _ in load_pairs(split):
            if fr not in seen:
                seen.add(fr)
                out.append(fr)
    return out


def fasttext(sents):
    vocab = {w for s in sents for w in words(s)}
    want = vocab | {w.lower() for w in vocab}
    vecs = {}
    with gzip.open(P / 'fasttext/cc.fr.300.vec.gz', 'rt', encoding='utf-8') as f:
        next(f)
        for line in f:
            w, rest = line.split(' ', 1)
            if w in want and w not in vecs:
                vecs[w] = np.array(rest.split(), dtype=np.float32)
    units, row, oov = [], {}, set()
    for w in sorted(vocab):
        key = w if w in vecs else w.lower() if w.lower() in vecs else None
        if key is None:
            oov.add(w)
            continue
        row[w] = len(units)
        units.append(w)
    bank = np.stack([vecs[w if w in vecs else w.lower()] for w in units])
    lookup = {s: [row[w] + OFFSET if w in row else UNK_ID for w in words(s)] for s in sents}
    n_tok = sum(len(v) for v in lookup.values())
    n_oov = sum(i == UNK_ID for v in lookup.values() for i in v)
    return bank, units, lookup, False, {'types': len(vocab), 'oov_types': len(oov), 'oov_token_rate': n_oov / n_tok,
                                        'oov_examples': sorted(oov)[:30]}


def bpemb(sents):
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(P / 'bpemb/fr.wiki.bpe.vs5000.model'))
    vecs = {}
    with open(P / 'bpemb/data/fr/fr.wiki.bpe.vs5000.d300.w2v.txt' if (P / 'bpemb/data').exists()
              else P / 'bpemb/fr.wiki.bpe.vs5000.d300.w2v.txt', encoding='utf-8') as f:
        next(f)
        for line in f:
            w, rest = line.rstrip('\n').split(' ', 1)
            vecs[w] = np.array(rest.split(), dtype=np.float32)
    units = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    dim = len(next(iter(vecs.values())))
    bank = np.stack([vecs.get(u, np.zeros(dim, np.float32)) for u in units])
    missing = [u for u in units if u not in vecs]
    prep = lambda s: ''.join('0' if c.isdigit() else c for c in s.lower())  # BPEmb's own preprocessing  # noqa: E731
    lookup = {s: [i + OFFSET for i in sp.encode(prep(s))] for s in sents}
    return bank, units, lookup, False, {'pieces': len(units), 'pieces_without_vector': missing[:20],
                                        'tokens_per_sentence': float(np.mean([len(v) for v in lookup.values()]))}


def camembert(sents, contextual):
    os.environ.setdefault('HF_HOME', str(P / 'hf'))
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained('almanach/camembert-base')
    model = AutoModel.from_pretrained('almanach/camembert-base').eval()
    if not contextual:
        bank = model.embeddings.word_embeddings.weight.detach().numpy()
        units = tok.convert_ids_to_tokens(list(range(bank.shape[0])))
        lookup = {s: [i + OFFSET for i in tok(s, add_special_tokens=False)['input_ids']] for s in sents}
        return bank, units, lookup, False, {'pieces': len(units),
                                            'tokens_per_sentence': float(np.mean([len(v) for v in lookup.values()]))}
    rows, units, lookup = [], [], {}
    torch.set_num_threads(os.cpu_count())
    with torch.no_grad():
        for b in range(0, len(sents), 64):
            batch = sents[b:b + 64]
            enc = tok(batch, return_tensors='pt', padding=True)
            hs = model(**enc, output_hidden_states=True).hidden_states  # 13 x [B, T, 768]
            feat = torch.stack(hs[-4:]).mean(0)  # mean of the last 4 layers (Devlin et al. 2019, feature-based)
            for k, s in enumerate(batch):
                ids = enc['input_ids'][k][enc['attention_mask'][k].bool()].tolist()[1:-1]  # drop <s> </s>
                f = feat[k, 1:1 + len(ids)]
                lookup[s] = list(range(len(units) + OFFSET, len(units) + OFFSET + len(ids)))
                units += tok.convert_ids_to_tokens(ids)
                rows.append(f.half())
            if b % 3200 == 0:
                print(f'  camembert {b}/{len(sents)}', flush=True)
    bank = torch.cat(rows).float().numpy()
    return bank, units, lookup, True, {'rows': len(units), 'layers': 'mean of last 4 (9-12)',
                                       'tokens_per_sentence': float(np.mean([len(v) for v in lookup.values()]))}


def main():
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    sents = sentences()
    print(f'{len(sents)} distinct French sentences')
    for name in sys.argv[1:]:
        fn = {'fasttext': fasttext, 'bpemb': bpemb, 'camembert-static': lambda s: camembert(s, False),
              'camembert': lambda s: camembert(s, True)}[name]
        bank, units, lookup, contextual, stats = fn(sents)
        torch.save({'bank': torch.from_numpy(np.ascontiguousarray(bank)).half(), 'units': units, 'lookup': lookup,
                    'contextual': contextual, 'stats': stats}, BANK_DIR / f'{name}.pt')
        print(f'{name}: bank {bank.shape} · {stats}', flush=True)


if __name__ == '__main__':
    main()
