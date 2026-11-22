# Four ways to run the same model

The same trained Transformer (`checkpoints/transformer_best.pth`) is run four ways here, from
"needs my whole Python setup" to "one file that runs anywhere". Each tier has a programming-language
analogy.

| Tier | PyTorch | Analogy | What you ship | Portable? |
|---|---|---|---|---|
| 1 | Eager `model.to(device)` | Interpreter calling native C libraries | `transformer_mt/` source + `.pth` + Python + PyTorch | Needs Python + PyTorch |
| 2 | `torch.compile()` | JIT (like the JVM's HotSpot): optimized for *this* machine, at run time | Same as tier 1; the compiled code lives only in the running process | ❌ Not a shippable file |
| 3 | `torch.export` + AOTInductor | AOT compiler (like `gcc`): a native binary for one target | `encoder.pt2` / `decoder.pt2` (an arm64 Mach-O `.so` inside) + libtorch | ⚠️ A file, but one build per OS/arch/GPU |
| 4 | ONNX export + ONNX Runtime | Portable bytecode (`.class`) + a VM (the JVM) | `encoder.onnx` / `decoder.onnx` + any ONNX Runtime | ✅ Browser, phone, server, CPU or GPU |

The `.pth` file is only a `state_dict` (named weight tensors). Without `model.py` it can't run: it's the
data without the program.

## Run it

```bash
python -m venv .venv && .venv/bin/pip install torch sentencepiece onnx onnxruntime numpy

python deploy/infer_pytorch.py --device cpu              # tier 1
python deploy/infer_pytorch.py --device cpu --compile    # tier 2
python deploy/export_aot.py && python deploy/infer_aot.py   # tier 3
python deploy/infer_onnx.py                              # tier 4 (no torch import)
python deploy/infer_onnx.py --provider CoreMLExecutionProvider
```

The ONNX files come from `scripts/export_web.py`. The browser version of tier 4 is the explainer
itself: `web/src/lib/translator.ts` loads the same two files with `onnxruntime-web` (WASM).

## Measured

Greedy decoding of "Un chien court dans la neige." → "A dog runs through the snow.", one sentence,
batch 1. MacBook (Apple Silicon), torch 2.15, onnxruntime 1.32, average of 20 runs after the first.

| Tier | Device | First call | Steady state |
|---|---|---:|---:|
| 1 Eager | CPU | 7.8 ms | 6.0 ms |
| 1 Eager | MPS (GPU) | 125 ms | 45.7 ms |
| 2 `torch.compile` | CPU | **17,479 ms** (compiling) | 2.6 ms |
| 3 AOTInductor `.pt2` | CPU | 3.2 ms | 1.5 ms |
| 4 ONNX Runtime | CPU | 2.3 ms | 1.9 ms |
| 4 ONNX Runtime | CoreML EP | 66.5 ms | 24.7 ms |

Takeaways:

- The JIT pays its compile cost at run time, on every fresh process. AOT pays it once, at build time.
- For a model this small (128-d, 2+2 layers, batch 1), the GPU is *slower* than the CPU: the cost of
  launching each kernel outweighs the arithmetic. Execution providers are a choice, not an automatic upgrade.
- These are single-machine numbers for a tiny model. Don't read them as a general ranking of the runtimes.
