# Transformer Translation Explainer: French → English, step by step

**▶ Live demo: https://dhruvsambavaram.github.io/transformer-translation-explainer/**

I built an encoder–decoder Transformer **from scratch in PyTorch**, trained it to translate French into English,
and then made an interactive page that shows what happens inside it while it translates. The trained model
(≈2.5M parameters) runs **entirely in your browser** with ONNX Runtime WebAssembly.

![Demo: encode once, then generate word by word with beam search](docs/demo.gif)

## How to use it

1. **Try ▶** encodes your French sentence once. The pulse runs through tokenization, embedding, and both
   encoder layers, and the result is kept as the *memory*.
2. **Generate next word ▶** runs **one decoder forward pass**. It animates through masked self-attention,
   cross-attention into the French memory, the feed-forward layers, and the softmax, then adds one English word.
   Keep clicking (or **⏩ Finish**) until `<eos>`.
3. Pick a **decoding mode** at any point, even mid-sentence:
   - **Greedy**: always take the most likely word.
   - **Sample**: temperature + top-k sampling, with 🎲 **Re-roll** to redo a step and see a different pick.
   - **Beam k=3**: each click extends all 3 partial translations and shows every candidate kept or pruned
     by `Σ log p / L^0.6`.
4. **Click any block** to open it: raw `Q·Kᵀ/√32` scores → softmax weights per head, the cross-attention
   alignment, embedding + sinusoidal position vectors, feed-forward outputs, and next-word probabilities.
   Hover a token to highlight its row through the lane. Click a word in the timeline to replay its forward pass.

![The whole model on one canvas: encoder lane on top, decoder lane below](docs/hero.png)

## Why

[Transformer Explainer](https://poloclub.github.io/transformer-explainer/) and
[LLM Visualization](https://bbycroft.net/llm) are excellent visual guides to **decoder-only** GPT models.
Translation uses the original **encoder–decoder** design, which has a piece GPT doesn't: **cross-attention**,
where each English word looks back at the French sentence. I wanted to see that alignment happen in a model
I had written and trained myself.

![Cross-attention: predicting "dog" reads "chien" and "noir"](docs/cross-attention.png)

![Beam search: every candidate, kept or pruned](docs/beam-search.png)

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

Reproduce it: `python scripts/reproduce_eos_bug.py` runs the original buggy pipeline and both fixes on the test set.
The original loop never stopped early: every batch ran all 64 steps, because finished sentences kept alternating
between `.` and `<eos>` out of sync. Freezing finished sentences also makes greedy decoding ~3× faster.
[Watch the 40-second explainer video](docs/eos-bug-explained.mp4).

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
web/                     Svelte + TypeScript explainer: step-by-step engine (src/lib/translator.ts),
                         SentencePiece BPE port (tokenizer.ts), canvas + detail components
```

## Run it yourself

```bash
pip install -r requirements.txt
python scripts/evaluate.py          # downloads Multi30k to ./data on first run
python scripts/export_web.py        # regenerates web/public/model/

# the "Fixed init" model in the demo's model menu (embedding table starts at std 1/√128; ~7 min on CPU)
python scripts/train.py --name small-emb-s42 --emb-std paper --seed 42
python scripts/evaluate.py --checkpoint runs/small-emb-s42/model.pth --tokenizers runs/small-emb-s42 --out results/fixed
python scripts/export_web.py --fixed  # regenerates web/public/model-fixed/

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
