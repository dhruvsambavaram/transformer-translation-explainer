"""Frozen, pretrained French representations for the static-vs-contextual experiment (post 4).

A *bank* is a frozen feature table plus a lookup from each Multi30k French sentence to rows of it:
  fasttext          static, one row per word type        (cc.fr.300, Common Crawl + Wikipedia)
  bpemb             static, one row per BPE piece        (BPEmb fr, SentencePiece BPE 5k, French Wikipedia)
  camembert-static  static, one row per CamemBERT piece  (CamemBERT's input embedding table)
  camembert         contextual, one row per token occurrence (mean of CamemBERT's last 4 layers)
Rows are offset by 4 so ids 0-3 stay PAD/UNK/BOS/EOS, which get small trainable vectors in the model.
Build the banks with scripts/build_frozen_src.py.
"""
import re
from pathlib import Path

import torch

from .model import UNK_ID

BANK_DIR = Path('data/pretrained/banks')
SOURCES = ('fasttext', 'bpemb', 'camembert-static', 'camembert')
OFFSET = 4

WORD_RE = re.compile(r"\w+['’]|\w+(?:-\w+)*|[^\w\s]")


def words(text):
    """French word tokenizer for fastText: keeps elisions (l', d') and hyphenated words (t-shirt) together."""
    return WORD_RE.findall(text)


class FrozenSource:
    """Duck-types the parts of a SentencePiece processor that the training/eval code uses for the source side."""

    def __init__(self, name):
        data = torch.load(BANK_DIR / f'{name}.pt', weights_only=False)
        self.name, self.bank, self.units = name, data['bank'], data['units']
        self.lookup, self.contextual = data['lookup'], data['contextual']

    def encode(self, text, out_type=int):
        ids = self.lookup.get(text)
        if ids is None:
            raise KeyError(f'{self.name}: sentence not in the bank (only Multi30k sentences are precomputed): {text!r}')
        return [self.units[i - OFFSET] if i >= OFFSET else '<unk>' for i in ids] if out_type is str else list(ids)

    def get_piece_size(self):
        return self.bank.shape[0] + OFFSET

    def id_to_piece(self, i):
        return self.units[i - OFFSET] if i >= OFFSET else ['<pad>', '<unk>', '<s>', '</s>'][i]


class FrozenFeatures(torch.nn.Module):
    """ids -> frozen pretrained vectors (fp16 bank, not saved in the checkpoint) + trainable vectors for PAD/UNK/BOS/EOS."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.special = torch.nn.Embedding(OFFSET, dim)
        torch.nn.init.normal_(self.special.weight, std=0.02)
        self.bank = None

    def attach(self, bank):
        assert bank.shape[1] == self.dim
        self.bank = torch.cat([torch.zeros(OFFSET, self.dim, dtype=bank.dtype), bank])  # rows 0-3 handled by `special`

    def forward(self, ids):
        f = self.bank.to(ids.device)[ids].float()
        sp = ids < OFFSET
        return torch.where(sp.unsqueeze(-1), self.special(ids.clamp(max=OFFSET - 1)), f)


__all__ = ['FrozenSource', 'FrozenFeatures', 'SOURCES', 'BANK_DIR', 'OFFSET', 'UNK_ID', 'words', 'load_run']


def load_run(run_dir, device='cpu'):
    """Rebuild a model trained by scripts/train.py (any --src / --enc-layers) -> (model, fr, en)."""
    import json

    import sentencepiece as spm

    from .model import Transformer
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / 'result.json').read_text())['config']
    src = cfg.get('src', 'bpe')
    en = spm.SentencePieceProcessor(model_file=str(run_dir / 'en.model'))
    fr = FrozenSource(src) if src != 'bpe' else spm.SentencePieceProcessor(model_file=str(run_dir / 'fr.model'))
    model = Transformer(src_vocab_size=4 if src != 'bpe' else fr.get_piece_size(), tgt_vocab_size=en.get_piece_size(),
                        norm_first=cfg.get('norm_first', False), emb_norm=cfg.get('emb_norm', False),
                        qk_norm=cfg.get('qk_norm', False), num_encoder_layers=cfg.get('enc_layers', 2),
                        src_feat_dim=fr.bank.shape[1] if src != 'bpe' else None)
    if src != 'bpe':
        model.src_features.attach(fr.bank)
    model.load_state_dict(torch.load(run_dir / 'model.pth', map_location=device))
    return model.eval(), fr, en
