"""Model-wide encoder statistics that the token inspector uses to put one sentence in context.

    python scripts/encoder_stats.py

Over the example sentences (web/public/model/examples.json) it reports:
  - how sharp each encoder layer's attention is (largest weight in each query row),
  - how much layer-2 attention goes to <bos> / final punctuation / <eos>,
  - the distribution of cosine similarity between *different* tokens after the encoder.
The printed numbers are copied into web/src/lib/inspect.ts (STATS).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, load_model  # noqa: E402


def main():
    model = load_model()
    fr, _ = load_tokenizers()
    examples = json.loads(Path('web/public/model/examples.json').read_text())
    sharp = [[], []]
    parked, cos_other = [], []
    for ex in examples:
        ids = [BOS_ID] + fr.encode(ex['fr']) + [EOS_ID]
        S = len(ids)
        src = torch.tensor([ids])
        mask = model.make_src_mask(src)
        with torch.no_grad():
            x = model.pos_encoding(model.src_embedding(src) * model.d_model ** 0.5)
            attn = []
            for layer in model.encoder_layers:
                x, w = layer(x, mask)
                attn.append(w[0])
        h = x[0]
        park = [0, S - 1] + ([S - 2] if fr.id_to_piece(ids[S - 2]) in ('.', '!', '?', '▁.') else [])
        for l in range(2):
            sharp[l] += attn[l][:, 1:-1].max(-1).values.flatten().tolist()
        for i in range(1, S - 1):
            parked.append(attn[1][:, i, park].sum(-1).mean().item())
            c = F.cosine_similarity(h[i].unsqueeze(0), h, dim=-1)
            cos_other += [c[j].item() for j in range(S) if j != i and ids[j] != ids[i]]
    for l in range(2):
        a = np.array(sharp[l])
        print(f'layer {l + 1}: share of head rows with one weight > 0.9 = {np.mean(a > 0.9):.2f}, median max weight = {np.median(a):.2f}')
    print(f'layer 2: mean share of attention on <bos>/./<eos> = {np.mean(parked):.2f}')
    a = np.array(cos_other)
    print(f'cosine between different tokens after the encoder: median {np.median(a):.2f}, '
          f'p90 {np.percentile(a, 90):.2f}, p99 {np.percentile(a, 99):.2f}  ({len(examples)} sentences)')


if __name__ == '__main__':
    main()
