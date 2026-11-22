"""Greedy vs. beam search (width 3) on the 1,000-sentence Multi30k test set, scored with SacreBLEU.

    python scripts/evaluate.py                       # the shipped model -> results/
    python scripts/evaluate.py --checkpoint runs/small-emb-s42/model.pth --tokenizers runs/small-emb-s42 --out results/fixed
Writes <out>/metrics.json and <out>/test_translations.tsv.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers, make_loader  # noqa: E402
from transformer_mt.decoding import beam_search, greedy_decode, ids_to_text  # noqa: E402
from transformer_mt.model import load_model  # noqa: E402


def run(decoder, model, loader, tgt_tok):
    outputs, start = [], time.perf_counter()
    for batch in loader:
        for row in decoder(model, batch['src']).tolist():
            outputs.append(ids_to_text(row, tgt_tok))
    return outputs, time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default='checkpoints/transformer_best.pth')
    ap.add_argument('--tokenizers', default='tokenizers')
    ap.add_argument('--out', default='results')
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    fr_tok, en_tok = load_tokenizers(args.tokenizers)
    model = load_model(args.checkpoint)
    loader = make_loader('test_2016_flickr', fr_tok, en_tok, batch_size=64)
    sources = [s for b in loader for s in b['src_text']]
    refs = [r for b in loader for r in b['tgt_text']]

    bleu = BLEU(tokenize='13a', lowercase=False, smooth_method='exp')
    greedy, t_greedy = run(greedy_decode, model, loader, en_tok)
    beam, t_beam = run(lambda m, s: beam_search(m, s, beam_width=3), model, loader, en_tok)
    g, b = bleu.corpus_score(greedy, [refs]), bleu.corpus_score(beam, [refs])

    metrics = {
        'signature': str(bleu.get_signature()),
        'greedy': {'beam_width': 1, 'bleu': round(g.score, 2), 'detail': str(g), 'seconds': round(t_greedy, 2)},
        'beam': {'beam_width': 3, 'bleu': round(b.score, 2), 'detail': str(b), 'seconds': round(t_beam, 2)},
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    with open(out / 'test_translations.tsv', 'w') as f:
        f.write('french\treference\tgreedy\tbeam3\n')
        for row in zip(sources, refs, greedy, beam):
            f.write('\t'.join(x.replace('\t', ' ') for x in row) + '\n')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
