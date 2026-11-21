# Transformer Translation Explainer: French → English, step by step

**▶ Live demo: https://dhruvsambavaram.github.io/transformer-translation-explainer/**

I built an encoder–decoder Transformer **from scratch in PyTorch**, trained it to translate French into English,
and then made an interactive page that shows what happens inside it while it translates. The trained model
(≈2.5M parameters) runs **entirely in your browser** with ONNX Runtime WebAssembly. Type any French sentence
and step through tokenization, embeddings, every attention head, and each next-token decision.

![Explainer overview](docs/hero.png)

## Why

[Transformer Explainer](https://poloclub.github.io/transformer-explainer/) and
[LLM Visualization](https://bbycroft.net/llm) are excellent visual guides to **decoder-only** GPT models.
Translation uses the original **encoder–decoder** design, which has a piece GPT doesn't: **cross-attention**,
where each English word looks back at the French sentence. I wanted to see that alignment happen in a model
I had written and trained myself.

![Cross-attention: "dog" attends to "chien" and "noir"](docs/cross-attention.png)

## What the page shows

| Stage | What you see |
|---|---|
| 1. Tokenization | French text → SentencePiece BPE pieces and their IDs |
| 2. Embedding + position | 128-d token embeddings, sinusoidal position encodings, and their sum, as heatmaps |
| 3. Encoder self-attention | 2 layers × 4 heads (or the head mean) as an attention matrix |
| 4. Masked decoder self-attention | Causal mask shown as hatched "can't look" cells |
| 5. Cross-attention | Links from each English token to the French tokens it attends to, plus the full alignment matrix |
| 6. Next-token prediction | Top-8 probabilities per step. With beam search, the 3 beams kept and their `Σ log p / L^0.6` scores |

A step slider (or ▶ Replay) moves through the decoding one token at a time, and panels 4–6 follow it.

## Model

Written by hand: no `nn.Transformer`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, pretrained weights
or generation utilities.

- 2 encoder + 2 decoder layers, d_model = 128, 4 heads × 32, feed-forward 128 → 512 → 128 (ReLU, dropout 0.1)
- Separate French/English embeddings, sinusoidal positions, post-norm residual blocks
- Separate 4,000-piece SentencePiece BPE vocabularies per language
- Teacher forcing, cross-entropy over non-padding tokens, AdamW (3e-4), gradient clipping 1.0

## Results

Trained for 15 epochs (**6.4 minutes on a laptop CPU**) on [Multi30k](https://github.com/multi30k/dataset)
(29k training pairs). The best validation perplexity is **11.41**. Scores are on the 1,000-sentence Flickr 2016 test set:

| Decoding | Beam width | BLEU | Decode time (CPU, batch 64) |
|---|---:|---:|---:|
| Greedy | 1 | 28.30 | 2.7 s |
| Beam search | 3 | **29.74** | 14.5 s |

SacreBLEU `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0` · corpus-level · from `scripts/evaluate.py`.

**A bug worth sharing.** My first greedy decoder scored only **9.2 BLEU**. In a batch, greedy decoding keeps
running until *every* sentence has finished, and I was removing the EOS token but keeping whatever came after it
(`"A man in an orange hat looking at something......................"`). The hypothesis/reference length ratio
of 2.86 gave it away. Cutting each output at its first EOS took greedy to 28.3. The real gain from beam search
is about **+1.4 BLEU**, not +20.

**Typical mistakes** (`results/test_translations.tsv` has all 1,000):
- Rare words get swapped for common ones: *terrier de Boston* → "white bird", *réparent* (fixing) → "climbing".
- Repetition: "…in the snow with snow in the background with snow and snow."
- Long sentences lose details. This is a small model trained on short captions.

## Repository layout

```
transformer_mt/          model.py (architecture, returns attention), decoding.py (greedy + beam), data.py
notebooks/               transformer_fr_en.ipynb: training run, loss curve, decoding comparison
scripts/evaluate.py      greedy vs. beam BLEU on the test set → results/
scripts/export_web.py    PyTorch → ONNX (encoder + decoder with attention outputs) + vocab JSON, with parity check
checkpoints/             transformer_best.pth (lowest validation loss)
tokenizers/              fr.model, en.model (SentencePiece)
web/                     Svelte + TypeScript explainer (onnxruntime-web, D3)
```

## Run it yourself

```bash
pip install -r requirements.txt
python scripts/evaluate.py          # downloads Multi30k to ./data on first run
python scripts/export_web.py        # regenerates web/public/model/

cd web
npm install
npm test                            # TS tokenizer == SentencePiece; browser decoding == PyTorch
npm run dev                         # http://localhost:5173/transformer-translation-explainer/
```

The tests check that the browser reproduces Python exactly: the TypeScript BPE tokenizer matches SentencePiece on
all 1,000 test sentences, and in-browser greedy and beam decoding match the PyTorch translations.

## Stack

PyTorch · SentencePiece · SacreBLEU · ONNX / ONNX Runtime Web (WASM) · Svelte 5 · TypeScript · Vite · D3 · GitHub Pages

## Credits

- Inspiration: [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) (Cho et al., Georgia Tech Polo Club)
  and [LLM Visualization](https://bbycroft.net/llm) (Brendan Bycroft). No code from either project is used.
- Data: [Multi30k](https://github.com/multi30k/dataset) (Elliott et al., 2016)
- Architecture: Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)

MIT License
