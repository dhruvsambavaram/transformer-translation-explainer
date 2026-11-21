"""Reproduce the batched-greedy <eos> bug and its fix on the 1,000-sentence Multi30k test set.

    python scripts/reproduce_eos_bug.py

Same model, same weights, three pipelines:
  1. buggy   - batch loop stops only when *all* sentences emit <eos> on the same step,
               and the text decoder drops <eos> but keeps every token after it
  2. fix #1  - same loop, but text is cut at the first <eos>
  3. fix #2  - finished sentences are frozen (padded), so the loop can stop early (transformer_mt/decoding.py)
"""
import sys
import time
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers, make_loader  # noqa: E402
from transformer_mt.decoding import greedy_decode, ids_to_text  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, PAD_ID, load_model  # noqa: E402


@torch.no_grad()
def buggy_greedy_decode(model, src, max_len=64):
    """The original loop: it never freezes finished sentences."""
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)
    out = torch.full((src.size(0), 1), BOS_ID, dtype=torch.long)
    steps = 0
    for _ in range(max_len):
        logits = model.output_projection(model.decode(out, memory, src_mask, model.make_tgt_mask(out)))
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nxt], dim=1)
        steps += 1
        if (nxt == EOS_ID).all():  # only true if every sentence says <eos> on the *same* step
            break
    return out, steps


def buggy_ids_to_text(ids, tokenizer):
    """The original text decoder: removes <eos> but keeps whatever came after it."""
    return tokenizer.decode([t for t in ids if t not in (BOS_ID, EOS_ID, PAD_ID)])


def main():
    fr_tok, en_tok = load_tokenizers()
    model = load_model()
    loader = make_loader('test_2016_flickr', fr_tok, en_tok, batch_size=64)
    refs = [r for b in loader for r in b['tgt_text']]
    bleu = BLEU(tokenize='13a', lowercase=False, smooth_method='exp')

    buggy, fix1, step_counts = [], [], []
    t0 = time.perf_counter()
    for batch in loader:
        out, steps = buggy_greedy_decode(model, batch['src'])
        step_counts.append(steps)
        for row in out.tolist():
            buggy.append(buggy_ids_to_text(row, en_tok))
            fix1.append(ids_to_text(row, en_tok))
    t_buggy = time.perf_counter() - t0

    t0 = time.perf_counter()
    fix2 = [ids_to_text(row, en_tok) for b in loader for row in greedy_decode(model, b['src']).tolist()]
    t_fix2 = time.perf_counter() - t0

    print(f'batches: {len(step_counts)} · decoder steps per batch (buggy loop): {sorted(set(step_counts))}\n')
    for name, hyps, secs in [('buggy', buggy, t_buggy), ('fix #1: cut at first <eos>', fix1, t_buggy),
                             ('fix #2: + freeze finished', fix2, t_fix2)]:
        s = bleu.corpus_score(hyps, [refs])
        print(f'{name:28s} BLEU {s.score:5.2f} · length ratio {s.sys_len / s.ref_len:.3f} · {secs:4.1f} s')
    print('\nexample (buggy):', repr(buggy[0]))
    print('example (fixed):', repr(fix2[0]))


if __name__ == '__main__':
    main()
