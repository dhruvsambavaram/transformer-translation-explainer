"""Tier 3: ahead-of-time build with torch.export + AOTInductor.

    python deploy/export_aot.py            # writes deploy/build/{encoder,decoder}.pt2
    python deploy/infer_aot.py "Un chien court dans la neige."

torch.export captures the full graph (no Python control flow left) with dynamic sequence
lengths. AOTInductor then compiles that graph into native code for one target -- this OS,
this CPU architecture (or this CUDA arch) -- and packages it as a .pt2 file.
Like a C binary: fast and shippable, but rebuilt per platform, and it still needs libtorch
(Python or C++) to load.
"""
import sys
import warnings
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, load_model  # noqa: E402

# model.py keeps the last attention scores on self.scores for the visualizer; harmless here.
warnings.filterwarnings('ignore', message='The tensor attributes')

OUT = Path(__file__).resolve().parent / 'build'


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src):
        return self.m.encode(src, self.m.make_src_mask(src))


class DecoderStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tgt, memory, src):
        m = self.m
        x = m.decode(tgt, memory, m.make_src_mask(src), m.make_tgt_mask(tgt))
        return torch.log_softmax(m.output_projection(x[:, -1]), -1)


def main():
    OUT.mkdir(exist_ok=True)
    model = load_model()
    fr_tok, en_tok = load_tokenizers()
    src = torch.tensor([[BOS_ID] + fr_tok.encode('Un chien court dans la neige.') + [EOS_ID]])
    tgt = torch.tensor([[BOS_ID] + en_tok.encode('A dog runs')])
    S, T = torch.export.Dim('S', min=2, max=128), torch.export.Dim('T', min=1, max=128)

    with torch.no_grad():
        enc_ep = torch.export.export(Encoder(model), (src,), dynamic_shapes={'src': {1: S}})
        memory = enc_ep.module()(src)
        dec_ep = torch.export.export(DecoderStep(model), (tgt, memory, src),
                                     dynamic_shapes={'tgt': {1: T}, 'memory': {1: S}, 'src': {1: S}})
        for name, ep in [('encoder', enc_ep), ('decoder', dec_ep)]:
            path = torch._inductor.aoti_compile_and_package(ep, package_path=str(OUT / f'{name}.pt2'))
            print(f'{path}  {Path(path).stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main()
