"""Tier 4: run the exported ONNX graphs with ONNX Runtime. No PyTorch, no model source code.

    pip install onnxruntime sentencepiece numpy
    python deploy/infer_onnx.py "Un chien court dans la neige."
    python deploy/infer_onnx.py "Un chien court dans la neige." --provider CoreMLExecutionProvider

encoder.onnx / decoder.onnx (from scripts/export_web.py) hold the graph *and* the weights.
They are the "bytecode"; ONNX Runtime is the "VM". The same files run here, in the browser
(onnxruntime-web, WASM/WebGPU — that is what web/ does), on a phone, or on a server GPU;
only the execution provider changes.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import sentencepiece as spm

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'web/public/model'
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3  # same as transformer_mt/model.py


def greedy(enc, dec, src, max_len=64):
    memory = enc.run(['memory'], {'src': src})[0]
    out = [BOS_ID]
    for _ in range(max_len):
        log_probs = dec.run(['log_probs'], {'tgt': np.array([out], dtype=np.int64),
                                            'memory': memory, 'src': src})[0][0]
        log_probs[[BOS_ID, PAD_ID]] = -np.inf
        nxt = int(log_probs.argmax())
        if nxt == EOS_ID:
            break
        out.append(nxt)
    return out[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('text', nargs='?', default='Un chien court dans la neige.')
    ap.add_argument('--provider', default='CPUExecutionProvider',
                    help=f'one of {ort.get_available_providers()}')
    ap.add_argument('--runs', type=int, default=20)
    args = ap.parse_args()

    providers = list(dict.fromkeys([args.provider, 'CPUExecutionProvider']))  # CPU as fallback
    enc = ort.InferenceSession(str(MODEL / 'encoder.onnx'), providers=providers)
    dec = ort.InferenceSession(str(MODEL / 'decoder.onnx'), providers=providers)
    fr = spm.SentencePieceProcessor(model_file=str(ROOT / 'tokenizers/fr.model'))
    en = spm.SentencePieceProcessor(model_file=str(ROOT / 'tokenizers/en.model'))
    src = np.array([[BOS_ID] + fr.encode(args.text) + [EOS_ID]], dtype=np.int64)

    t0 = time.perf_counter()
    ids = greedy(enc, dec, src)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(args.runs):
        greedy(enc, dec, src)
    steady = (time.perf_counter() - t0) / args.runs

    print(f'[onnxruntime {ort.__version__} / {enc.get_providers()[0]}] {en.decode(ids)}')
    print(f'first call {first * 1e3:8.1f} ms   steady {steady * 1e3:6.1f} ms/sentence')


if __name__ == '__main__':
    main()
