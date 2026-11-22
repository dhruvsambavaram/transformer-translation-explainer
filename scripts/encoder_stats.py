"""Model-wide encoder statistics that the token inspector uses to put one sentence in context.

    python scripts/encoder_stats.py            # the shipped model
    python scripts/encoder_stats.py --fixed    # the small-init model (runs/small-emb-s42)

Over the example sentences (web/public/model/examples.json), for the trained model and for the
same architecture at random initialisation, it reports:
  - each encoder layer's input vector length and attention-score spread (std),
  - how sharp each layer's attention is (largest weight in each head's row),
  - how much layer-2 attention goes to <bos> / final punctuation / <eos>,
  - the distribution of cosine similarity between *different* tokens after the encoder.
The printed numbers are copied into web/src/lib/inspect.ts (STATS_BY_MODEL).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, Transformer, load_model  # noqa: E402


def collect(model, fr, examples):
    s = {k: [[], []] for k in ('len', 'score', 'max')}
    parked, cos_other = [], []
    for ex in examples:
        ids = [BOS_ID] + fr.encode(ex['fr']) + [EOS_ID]
        S = len(ids)
        src = torch.tensor([ids])
        mask = model.make_src_mask(src)
        with torch.no_grad():
            x = model.pos_encoding(model.src_embedding(src) * model.d_model ** 0.5)
            attn = []
            for l, layer in enumerate(model.encoder_layers):
                s['len'][l] += x[0].norm(dim=-1).tolist()
                x, w = layer(x, mask)
                s['score'][l] += layer.self_attn.scores.flatten().tolist()
                s['max'][l] += w[0][:, 1:-1].max(-1).values.flatten().tolist()
                attn.append(w[0])
        park = [0, S - 1] + ([S - 2] if fr.id_to_piece(ids[S - 2]) in ('.', '!', '?', '▁.') else [])
        for i in range(1, S - 1):
            parked.append(attn[1][:, i, park].sum(-1).mean().item())
            c = F.cosine_similarity(x[0][i].unsqueeze(0), x[0], dim=-1)
            cos_other += [c[j].item() for j in range(S) if j != i and ids[j] != ids[i]]
    return s, np.array(parked), np.array(cos_other)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixed', action='store_true', help='the small-init model in runs/small-emb-s42')
    args = ap.parse_args()
    if args.fixed:
        fr, _ = load_tokenizers('runs/small-emb-s42')
        examples = json.loads(Path('web/public/model-fixed/examples.json').read_text())
        init, trained = dict(emb_std=128 ** -0.5), lambda: load_model('runs/small-emb-s42/model.pth')
    else:
        fr, _ = load_tokenizers()
        examples = json.loads(Path('web/public/model/examples.json').read_text())
        init, trained = {}, load_model
    torch.manual_seed(0)
    for name, model in [('random init', Transformer(**init).eval()), ('trained', trained())]:
        s, parked, cos = collect(model, fr, examples)
        print(f'── {name} (embedding table std {model.src_embedding.weight.std().item():.2f})')
        for l in range(2):
            m = np.array(s['max'][l])
            print(f'  layer {l + 1}: input length median {np.median(s["len"][l]):6.1f} · score std {np.std(s["score"][l]):5.1f}'
                  f' · rows with one weight > 0.9: {np.mean(m > 0.9):.2f} · median max weight {np.median(m):.2f}')
        if name == 'trained':
            print(f'  layer 2: mean share of attention on <bos>/./<eos> = {parked.mean():.2f}')
            print(f'  cosine between different tokens after the encoder: median {np.median(cos):.2f}, '
                  f'p90 {np.percentile(cos, 90):.2f}, p99 {np.percentile(cos, 99):.2f}  ({len(examples)} sentences)')


if __name__ == '__main__':
    main()
