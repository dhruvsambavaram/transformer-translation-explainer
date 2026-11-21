"""Multi30k French->English data: download (pinned revision, checksummed) and SentencePiece tokenizers."""
import gzip
import hashlib
import os
import urllib.request
from pathlib import Path

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from .model import BOS_ID, EOS_ID, PAD_ID

DATA_DIR = Path(os.environ.get('DATA_ROOT', 'data')) / 'multi30k_en_fr'
REVISION = 'a3d2e0d26b56f3846f66a952536ffed4e401d05a'
BASE_URL = f'https://raw.githubusercontent.com/multi30k/dataset/{REVISION}/data/task1/raw'
SHA256 = {
    'train.en.gz': 'd79cfa999dd4c51d2cb42499b6796d5a882c3a8a961923c25a898c90f8bbd56f',
    'train.fr.gz': '622e75069e9f4c577425c4f277116ce66e63a2401c0a2312d90073cb12379a3c',
    'val.en.gz': '14f7d25ddd868909a9213e361768460edcacdd6ab9d1e77b92560dc10c10dc28',
    'val.fr.gz': 'ca3106f1a72390591d25f6c45cb4cd39dec4cd3f123e099748a3ce5256c160e9',
    'test_2016_flickr.en.gz': '611d361c6334bc7246101d48097c13cf5c4413c5befc793cc629934359d532d9',
    'test_2016_flickr.fr.gz': '6d326e188d259fb1d04ac19eae3af956559b3a0b93d7635e56c90987c40c8b90',
}


def read_lines(filename):
    path = DATA_DIR / filename
    if not path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f'{BASE_URL}/{filename}', timeout=60) as r:
            path.write_bytes(r.read())
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256[filename]:
        raise RuntimeError(f'Checksum mismatch for {path}; delete it and rerun.')
    return gzip.decompress(payload).decode('utf-8').splitlines()


def load_pairs(split):
    """Returns a list of (french, english) sentence pairs. split: train | val | test_2016_flickr."""
    return list(zip(read_lines(f'{split}.fr.gz'), read_lines(f'{split}.en.gz')))


def load_tokenizers(directory='tokenizers'):
    fr = spm.SentencePieceProcessor(model_file=f'{directory}/fr.model')
    en = spm.SentencePieceProcessor(model_file=f'{directory}/en.model')
    return fr, en


class TranslationDataset(Dataset):
    def __init__(self, pairs, src_tok, tgt_tok, max_len=None):
        self.samples = []
        for i, (fr, en) in enumerate(pairs):
            src = [BOS_ID] + src_tok.encode(fr) + [EOS_ID]
            tgt = [BOS_ID] + tgt_tok.encode(en) + [EOS_ID]
            if max_len and max(len(src), len(tgt)) > max_len:
                continue
            self.samples.append((torch.tensor(src), torch.tensor(tgt), fr, en, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate(samples):
    src, tgt, fr, en, ids = zip(*samples)
    return {
        'src': pad_sequence(src, batch_first=True, padding_value=PAD_ID),
        'tgt': pad_sequence(tgt, batch_first=True, padding_value=PAD_ID),
        'src_text': list(fr), 'tgt_text': list(en), 'ids': list(ids),
    }


def make_loader(split, src_tok, tgt_tok, batch_size=64):
    return DataLoader(TranslationDataset(load_pairs(split), src_tok, tgt_tok),
                      batch_size=batch_size, shuffle=False, collate_fn=collate)
