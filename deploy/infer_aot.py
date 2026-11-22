"""Tier 3: load the AOTInductor packages from deploy/export_aot.py. No transformer_mt/ source needed.

    python deploy/infer_aot.py "Un chien court dans la neige."
"""
import argparse
import time
from pathlib import Path

import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'deploy/build'
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3  # same as transformer_mt/model.py


@torch.no_grad()
def greedy(enc, dec, src, max_len=64):
    memory = enc(src)
    out = [BOS_ID]
    for _ in range(max_len):
        log_probs = dec(torch.tensor([out]), memory, src)[0]
        log_probs[[BOS_ID, PAD_ID]] = float('-inf')
        nxt = int(log_probs.argmax())
        if nxt == EOS_ID:
            break
        out.append(nxt)
    return out[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='?', default='Un chien court dans la neige.')
    ap.add_argument('--runs', type=int, default=20)
    args = ap.parse_args()

    enc = torch._inductor.aoti_load_package(str(BUILD / 'encoder.pt2'))
    dec = torch._inductor.aoti_load_package(str(BUILD / 'decoder.pt2'))
    fr = spm.SentencePieceProcessor(model_file=str(ROOT / 'tokenizers/fr.model'))
    en = spm.SentencePieceProcessor(model_file=str(ROOT / 'tokenizers/en.model'))
    src = torch.tensor([[BOS_ID] + fr.encode(args.text) + [EOS_ID]])

    t0 = time.perf_counter()
    ids = greedy(enc, dec, src)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(args.runs):
        greedy(enc, dec, src)
    steady = (time.perf_counter() - t0) / args.runs

    print(f'[AOTInductor .pt2 on cpu] {en.decode(ids)}')
    print(f'first call {first * 1e3:8.1f} ms   steady {steady * 1e3:6.1f} ms/sentence')


if __name__ == '__main__':
    main()
