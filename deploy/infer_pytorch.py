"""Tiers 1 and 2: run the model with PyTorch itself.

    python deploy/infer_pytorch.py "Un chien court dans la neige."            # eager
    python deploy/infer_pytorch.py "Un chien court dans la neige." --compile  # torch.compile (JIT)

Eager mode is an interpreter: Python walks the model and calls a native kernel per op.
torch.compile is a JIT: on first call it traces the model and generates kernels tuned for
*this* machine. The result lives in this process only; there is no file you can ship.
Both need the source code (transformer_mt/), the .pth weights, Python and PyTorch.
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers  # noqa: E402
from transformer_mt.decoding import greedy_decode, ids_to_text  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='?', default='Un chien court dans la neige.')
    ap.add_argument('--compile', action='store_true', help='wrap encoder/decoder with torch.compile')
    ap.add_argument('--device', default=None, help='cpu | mps | cuda (default: best available)')
    ap.add_argument('--runs', type=int, default=20)
    args = ap.parse_args()

    device = args.device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model = load_model(device=device)          # needs model.py *and* the .pth state_dict
    if args.compile:
        model.encode = torch.compile(model.encode, dynamic=True)
        model.decode = torch.compile(model.decode, dynamic=True)
    fr_tok, en_tok = load_tokenizers()
    src = torch.tensor([[BOS_ID] + fr_tok.encode(args.text) + [EOS_ID]], device=device)

    t0 = time.perf_counter()
    out = greedy_decode(model, src)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(args.runs):
        greedy_decode(model, src)
    steady = (time.perf_counter() - t0) / args.runs

    mode = 'torch.compile' if args.compile else 'eager'
    print(f'[{mode} on {device}] {ids_to_text(out[0].tolist(), en_tok)}')
    print(f'first call {first * 1e3:8.1f} ms   steady {steady * 1e3:6.1f} ms/sentence')


if __name__ == '__main__':
    main()
