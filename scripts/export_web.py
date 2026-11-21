"""Export the trained model + tokenizers for the in-browser explainer.

    python scripts/export_web.py
Writes web/public/model/{encoder.onnx, decoder.onnx, fr_vocab.json, en_vocab.json, examples.json}
and checks that ONNX Runtime reproduces the PyTorch outputs.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from sentencepiece import sentencepiece_model_pb2 as sp_pb2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_tokenizers  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID, load_model  # noqa: E402

OUT = Path('web/public/model')


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src):
        mask = self.m.make_src_mask(src)
        tok = self.m.src_embedding(src) * (self.m.d_model ** 0.5)
        embed = self.m.pos_encoding(tok)
        memory, attns = self.m.encode(src, mask, return_attn=True)
        return memory, torch.stack(attns, 0), tok, embed  # attn: [layers, batch, heads, S, S]


class DecoderStep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tgt, memory, src):
        src_mask, tgt_mask = self.m.make_src_mask(src), self.m.make_tgt_mask(tgt)
        h, self_w, cross_w = self.m.decode(tgt, memory, src_mask, tgt_mask, return_attn=True)
        logits = self.m.output_projection(h[:, -1])
        return torch.log_softmax(logits, -1), torch.stack(self_w, 0), torch.stack(cross_w, 0)


def export(module, args, path, inputs, outputs, axes):
    torch.onnx.export(module, args, str(path), input_names=inputs, output_names=outputs,
                      dynamic_axes=axes, opset_version=17, dynamo=False)


def vocab_json(tok_path):
    proto = sp_pb2.ModelProto()
    proto.ParseFromString(Path(tok_path).read_bytes())
    return {
        'normalizer': proto.normalizer_spec.name,
        'add_dummy_prefix': proto.normalizer_spec.add_dummy_prefix,
        'remove_extra_whitespaces': proto.normalizer_spec.remove_extra_whitespaces,
        'pieces': [[p.piece, round(p.score, 4), p.type] for p in proto.pieces],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model()
    fr_tok, en_tok = load_tokenizers()
    src = torch.tensor([[BOS_ID] + fr_tok.encode('Un chien court dans la neige.') + [EOS_ID]])
    tgt = torch.tensor([[BOS_ID] + en_tok.encode('A dog runs')])

    enc, dec = Encoder(model).eval(), DecoderStep(model).eval()
    with torch.no_grad():
        memory, enc_attn, _, _ = enc(src)
        ref = dec(tgt, memory, src)
    export(enc, (src,), OUT / 'encoder.onnx', ['src'], ['memory', 'enc_attn', 'tok_embed', 'embed'],
           {'src': {1: 'S'}, 'memory': {1: 'S'}, 'enc_attn': {3: 'S', 4: 'S'},
            'tok_embed': {1: 'S'}, 'embed': {1: 'S'}})
    export(dec, (tgt, memory, src), OUT / 'decoder.onnx', ['tgt', 'memory', 'src'],
           ['log_probs', 'self_attn', 'cross_attn'],
           {'tgt': {1: 'T'}, 'memory': {1: 'S'}, 'src': {1: 'S'},
            'self_attn': {3: 'T', 4: 'T'}, 'cross_attn': {3: 'T', 4: 'S'}})

    # Parity check with ONNX Runtime
    e = ort.InferenceSession(str(OUT / 'encoder.onnx'))
    d = ort.InferenceSession(str(OUT / 'decoder.onnx'))
    mem_o, attn_o, _, _ = e.run(None, {'src': src.numpy()})
    lp_o, _, _ = d.run(None, {'tgt': tgt.numpy(), 'memory': mem_o, 'src': src.numpy()})
    assert np.allclose(mem_o, memory.numpy(), atol=1e-4) and np.allclose(attn_o, enc_attn.numpy(), atol=1e-5)
    assert np.allclose(lp_o, ref[0].numpy(), atol=1e-3), 'decoder mismatch'
    print('ONNX parity OK')

    (OUT / 'fr_vocab.json').write_text(json.dumps(vocab_json('tokenizers/fr.model'), ensure_ascii=False))
    (OUT / 'en_vocab.json').write_text(json.dumps(vocab_json('tokenizers/en.model'), ensure_ascii=False))

    # Example sentences (first 40 test pairs) + tokenization ground truth for the JS tokenizer test
    with open('results/test_translations.tsv') as f:
        rows = list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
    examples = [{'fr': r['french'], 'en': r['reference'], 'greedy': r['greedy'], 'beam': r['beam3'],
                 'fr_ids': fr_tok.encode(r['french'])} for r in rows]
    (OUT / 'examples.json').write_text(json.dumps(examples[:40], ensure_ascii=False))
    Path('web/tests').mkdir(parents=True, exist_ok=True)
    Path('web/tests/tokenizer_cases.json').write_text(json.dumps(
        [{'text': r['fr'], 'ids': r['fr_ids']} for r in examples], ensure_ascii=False))
    metrics = json.loads(Path('results/metrics.json').read_text())
    metrics['training'] = json.loads(Path('results/training_history.json').read_text())
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    for p in sorted(OUT.iterdir()):
        print(f'{p.name:20s} {p.stat().st_size / 1e6:6.2f} MB')


if __name__ == '__main__':
    main()
