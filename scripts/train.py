"""Train one configuration from scratch and record everything the experiment posts need.

    python scripts/train.py --name base                         # reproduces the shipped model's recipe
    python scripts/train.py --name v1000 --vocab 1000           # tokenizer experiment
    python scripts/train.py --name small-emb --emb-std paper    # layer-1 experiment: embeddings start at 1/sqrt(128)
    python scripts/train.py --name pre-ln --norm-first          # layer-1 experiment: Pre-LayerNorm blocks
    python scripts/train.py --name emb-norm --emb-norm          # layer-1 experiment: one extra LayerNorm on the input
    python scripts/train.py --name camembert-L0 --src camembert --enc-layers 0 --emb-std paper
                                                                # post 4: frozen pretrained French side (build the banks
                                                                # first: scripts/build_frozen_src.py)

Same recipe as notebooks/transformer_fr_en.ipynb: separate BPE vocabularies per language learned on the
training split, AdamW 3e-4, batch 128, gradient clipping 1.0, 15 epochs, best epoch by validation loss.
Writes runs/<name>/{fr.model, en.model, model.pth, result.json}. Comparisons use greedy BLEU on the
validation set; test BLEU is recorded too, for the final write-up only.
"""
import argparse
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
from sacrebleu.metrics import BLEU
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import TranslationDataset, collate, load_pairs  # noqa: E402
from transformer_mt.decoding import greedy_decode, ids_to_text  # noqa: E402
from transformer_mt.frozen_src import SOURCES, FrozenSource  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Transformer  # noqa: E402


def train_tokenizer(sentences, vocab, model_type):
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences), model_writer=buf, model_type=model_type, vocab_size=vocab,
        character_coverage=1.0, pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        shuffle_input_sentence=False, num_threads=1, minloglevel=2)
    return buf.getvalue()


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total, tokens, grad_norms = 0.0, 0, []
    with torch.set_grad_enabled(train):
        for batch in loader:
            src, tgt = batch['src'].to(device), batch['tgt'].to(device)
            out = model(src, tgt[:, :-1])
            loss = criterion(out.reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
            if train:
                optimizer.zero_grad()
                loss.backward()
                grad_norms.append(float(nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                optimizer.step()
            n = int((tgt[:, 1:] != PAD_ID).sum())
            total, tokens = total + loss.item() * n, tokens + n
    return total / tokens, grad_norms


@torch.no_grad()
def bleu_greedy(model, pairs, fr, en, device):
    loader = DataLoader(TranslationDataset(pairs, fr, en), batch_size=64, collate_fn=collate)
    hyps, refs = [], []
    for batch in loader:
        for row in greedy_decode(model, batch['src'].to(device)).tolist():
            hyps.append(ids_to_text(row, en))
        refs += batch['tgt_text']
    return round(BLEU(tokenize='13a', smooth_method='exp').corpus_score(hyps, [refs]).score, 2)


@torch.no_grad()
def layer1_stats(model, pairs, fr, device):
    """Share of encoder head rows whose largest weight is > 0.9, and mean entropy (nats), per layer."""
    sharp, ent = [[] for _ in model.encoder_layers], [[] for _ in model.encoder_layers]
    if not model.encoder_layers:
        return {'sharp_share': [], 'entropy': []}
    for f, _ in pairs:
        src = torch.tensor([[BOS_ID] + fr.encode(f) + [EOS_ID]], device=device)
        _, attns = model.encode(src, model.make_src_mask(src), return_attn=True)
        for l, w in enumerate(attns):
            w = w[0, :, 1:-1]  # [heads, real tokens, keys]
            sharp[l] += (w.max(-1).values > 0.9).flatten().tolist()
            ent[l] += (-(w.clamp_min(1e-12).log() * w).sum(-1)).flatten().tolist()
    return {'sharp_share': [round(float(np.mean(s)), 3) for s in sharp],
            'entropy': [round(float(np.mean(e)), 3) for e in ent]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--vocab', type=int, default=4000, help='pieces per language')
    ap.add_argument('--tokenizer', default='bpe', choices=['bpe', 'unigram', 'char'])
    ap.add_argument('--norm-first', action='store_true')
    ap.add_argument('--emb-norm', action='store_true', help='LayerNorm on embedding+position before layer 1 (BERT-style)')
    ap.add_argument('--qk-norm', action='store_true', help='LayerNorm on queries and keys in every attention block')
    ap.add_argument('--pe-scale', type=float, default=1.0, help='multiply the position pattern (experiment)')
    ap.add_argument('--emb-lr-mult', type=float, default=1.0, help='learning-rate multiplier for the two embedding tables (experiment)')
    ap.add_argument('--emb-std', default=None, help="initial embedding std: a number, or 'paper' = d_model**-0.5")
    ap.add_argument('--src', default='bpe', choices=('bpe',) + SOURCES,
                    help='French side: bpe = trainable BPE + embedding table (default); otherwise a frozen pretrained bank')
    ap.add_argument('--enc-layers', type=int, default=2, help='encoder layers on top of the French vectors (0 = none)')
    ap.add_argument('--epochs', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    out = Path('runs') / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    t0 = time.time()
    train, val, test = load_pairs('train'), load_pairs('val'), load_pairs('test_2016_flickr')
    tok = {}
    for side, col in (('fr', 0), ('en', 1)):
        if side == 'fr' and args.src != 'bpe':
            tok[side] = FrozenSource(args.src)
            continue
        proto = train_tokenizer([p[col] for p in train], args.vocab, args.tokenizer)
        (out / f'{side}.model').write_bytes(proto)
        tok[side] = spm.SentencePieceProcessor(model_proto=proto)
    fr, en = tok['fr'], tok['en']
    V = (fr.get_piece_size(), en.get_piece_size())  # char vocabularies are smaller than --vocab

    train_ds = TranslationDataset(train, fr, en, max_len=64)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, generator=gen, collate_fn=collate)
    val_loader = DataLoader(TranslationDataset(val, fr, en), batch_size=64, collate_fn=collate)

    emb_std = (128 ** -0.5 if args.emb_std == 'paper' else float(args.emb_std)) if args.emb_std else None
    frozen = args.src != 'bpe'
    model = Transformer(src_vocab_size=4 if frozen else V[0], tgt_vocab_size=V[1], norm_first=args.norm_first, emb_std=emb_std,
                        emb_norm=args.emb_norm, pe_scale=args.pe_scale, qk_norm=args.qk_norm,
                        num_encoder_layers=args.enc_layers,
                        src_feat_dim=fr.bank.shape[1] if frozen else None).to(args.device)
    if frozen:
        model.src_features.attach(fr.bank)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    emb = [model.src_embedding.weight, model.tgt_embedding.weight]
    rest = [p for p in model.parameters() if all(p is not e for e in emb)]
    opt = torch.optim.AdamW([{'params': rest}, {'params': emb, 'lr': 3e-4 * args.emb_lr_mult}], lr=3e-4)
    params = sum(p.numel() for p in model.parameters())
    tables = (model.src_embedding.weight.numel() + model.tgt_embedding.weight.numel()
              + sum(p.numel() for p in model.output_projection.parameters()))

    history, best, init_stats = [], (float('inf'), 0), layer1_stats(model.eval(), val[:200], fr, args.device)
    for epoch in range(1, args.epochs + 1):
        tl, gn = run_epoch(model, train_loader, criterion, args.device, opt)
        vl, _ = run_epoch(model, val_loader, criterion, args.device)
        history.append({'epoch': epoch, 'train_loss': round(tl, 4), 'val_loss': round(vl, 4),
                        'grad_norm_median': round(float(np.median(gn)), 3)})
        print(f'[{args.name}] epoch {epoch:2d}  train {tl:.4f}  val {vl:.4f}  grad-norm {np.median(gn):.2f}  ({(time.time() - t0) / 60:.1f} min)', flush=True)
        if vl < best[0]:
            best = (vl, epoch)
            torch.save(model.state_dict(), out / 'model.pth')
    train_minutes = (time.time() - t0) / 60

    model.load_state_dict(torch.load(out / 'model.pth', map_location=args.device))
    model.eval()
    lens = lambda tk, col: float(np.mean([len(tk.encode(p[col])) for p in val]))  # noqa: E731
    result = {
        'config': vars(args), 'vocab': V, 'params': params, 'table_params': tables, 'table_share': round(tables / params, 3),
        'tokens_per_sentence_val': {'fr': round(lens(fr, 0), 2), 'en': round(lens(en, 1), 2)},
        'unk_rate_test_fr': round(float(np.mean([t == UNK_ID for p in test for t in fr.encode(p[0])])), 5),
        'best_epoch': best[1], 'best_val_loss': round(best[0], 4), 'train_minutes': round(train_minutes, 2),
        'bleu_val_greedy': bleu_greedy(model, val, fr, en, args.device),
        'bleu_test_greedy': bleu_greedy(model, test, fr, en, args.device),
        'encoder_attention': {'trained': layer1_stats(model, val[:200], fr, args.device), 'init': init_stats},
        'history': history,
    }
    (out / 'result.json').write_text(json.dumps(result, indent=2))
    print(f'[{args.name}] done: val BLEU {result["bleu_val_greedy"]}  test BLEU {result["bleu_test_greedy"]}  '
          f'layer-1 sharp {result["encoder_attention"]["trained"]["sharp_share"]}  ({train_minutes:.1f} min)', flush=True)


if __name__ == '__main__':
    main()
