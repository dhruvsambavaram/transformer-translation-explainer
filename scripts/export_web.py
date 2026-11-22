"""Export the trained model + tokenizers for the in-browser explainer.

    python scripts/export_web.py                     # the shipped model -> web/public/model/
    python scripts/export_web.py --fixed             # the small-init model -> web/public/model-fixed/
Writes <out>/{encoder.onnx, decoder.onnx, fr_vocab.json, en_vocab.json, examples.json, metrics.json}
and checks that ONNX Runtime reproduces the PyTorch outputs.
The fixed model needs `python scripts/evaluate.py --checkpoint runs/small-emb-s42/model.pth
--tokenizers runs/small-emb-s42 --out results/fixed` first.
"""
import argparse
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

FIXED_RUN = Path('runs/small-emb-s42')


def training_block(result):
    """runs/*/result.json -> the results/training_history.json format the web app reads."""
    h = result['history']
    best = min(h, key=lambda e: e['val_loss'])
    return {'device': result['config']['device'], 'epochs': len(h), 'training_minutes': result['train_minutes'],
            'trainable_parameters': result['params'], 'best_epoch': best['epoch'],
            'best_val_loss': best['val_loss'], 'best_val_perplexity': round(float(np.exp(best['val_loss'])), 2),
            'train_loss': [e['train_loss'] for e in h], 'val_loss': [e['val_loss'] for e in h]}


class Encoder(nn.Module):
    """src -> memory plus everything the explainer draws for the encoder lane."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, src):
        m = self.m
        mask = m.make_src_mask(src)
        tok = m.src_embedding(src) * (m.d_model ** 0.5)
        x = embed = m.pos_encoding(tok)
        attn, scores, hidden = [], [], []
        for layer in m.encoder_layers:
            x, w = layer(x, mask)
            attn.append(w)
            scores.append(layer.self_attn.scores)
            hidden.append(x)
        # attn/scores: [layers, batch, heads, S, S]; hidden: [layers, batch, S, 128]
        return x, torch.stack(attn), torch.stack(scores), tok, embed, torch.stack(hidden)


class DecoderStep(nn.Module):
    """One decoder forward pass over the English prefix; returns next-token log-probs + internals."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tgt, memory, src):
        m = self.m
        src_mask, tgt_mask = m.make_src_mask(src), m.make_tgt_mask(tgt)
        x = embed = m.pos_encoding(m.tgt_embedding(tgt) * (m.d_model ** 0.5))
        sa, ss, ca, cs, hidden = [], [], [], [], []
        for layer in m.decoder_layers:
            x, sw, cw = layer(x, memory, src_mask, tgt_mask)
            sa.append(sw)
            ss.append(layer.self_attn.scores)
            ca.append(cw)
            cs.append(layer.cross_attn.scores)
            hidden.append(x)
        log_probs = torch.log_softmax(m.output_projection(x[:, -1]), -1)
        return (log_probs, torch.stack(sa), torch.stack(ss), torch.stack(ca), torch.stack(cs),
                embed, torch.stack(hidden))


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
    ap = argparse.ArgumentParser()
    ap.add_argument('--fixed', action='store_true', help='export the small-init model (runs/small-emb-s42)')
    args = ap.parse_args()
    if args.fixed:
        OUT, ckpt, toks, res = Path('web/public/model-fixed'), FIXED_RUN / 'model.pth', FIXED_RUN, Path('results/fixed')
    else:
        OUT, ckpt, toks, res = Path('web/public/model'), 'checkpoints/transformer_best.pth', Path('tokenizers'), Path('results')
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(ckpt)
    fr_tok, en_tok = load_tokenizers(str(toks))
    src = torch.tensor([[BOS_ID] + fr_tok.encode('Un chien court dans la neige.') + [EOS_ID]])
    tgt = torch.tensor([[BOS_ID] + en_tok.encode('A dog runs')])

    enc, dec = Encoder(model).eval(), DecoderStep(model).eval()
    with torch.no_grad():
        memory, enc_attn = enc(src)[:2]
        ref = dec(tgt, memory, src)
    export(enc, (src,), OUT / 'encoder.onnx', ['src'],
           ['memory', 'enc_attn', 'enc_scores', 'tok_embed', 'embed', 'enc_hidden'],
           {'src': {1: 'S'}, 'memory': {1: 'S'}, 'enc_attn': {3: 'S', 4: 'S'}, 'enc_scores': {3: 'S', 4: 'S'},
            'tok_embed': {1: 'S'}, 'embed': {1: 'S'}, 'enc_hidden': {2: 'S'}})
    export(dec, (tgt, memory, src), OUT / 'decoder.onnx', ['tgt', 'memory', 'src'],
           ['log_probs', 'self_attn', 'self_scores', 'cross_attn', 'cross_scores', 'dec_embed', 'dec_hidden'],
           {'tgt': {1: 'T'}, 'memory': {1: 'S'}, 'src': {1: 'S'},
            'self_attn': {3: 'T', 4: 'T'}, 'self_scores': {3: 'T', 4: 'T'},
            'cross_attn': {3: 'T', 4: 'S'}, 'cross_scores': {3: 'T', 4: 'S'},
            'dec_embed': {1: 'T'}, 'dec_hidden': {2: 'T'}})

    # Parity check with ONNX Runtime
    e = ort.InferenceSession(str(OUT / 'encoder.onnx'))
    d = ort.InferenceSession(str(OUT / 'decoder.onnx'))
    mem_o, attn_o = e.run(None, {'src': src.numpy()})[:2]
    lp_o = d.run(None, {'tgt': tgt.numpy(), 'memory': mem_o, 'src': src.numpy()})[0]
    # dynamic-shape check: a longer English prefix and a different French sentence
    src2 = torch.tensor([[BOS_ID] + fr_tok.encode('Deux femmes marchent sur la plage avec leurs chiens.') + [EOS_ID]])
    tgt2 = torch.tensor([[BOS_ID] + en_tok.encode('Two women are walking on the beach with')])
    with torch.no_grad():
        mem2 = enc(src2)[0]
        ref2 = dec(tgt2, mem2, src2)
    out2 = d.run(None, {'tgt': tgt2.numpy(), 'memory': e.run(None, {'src': src2.numpy()})[0], 'src': src2.numpy()})
    for a, b in zip(out2, ref2):
        assert np.allclose(a, b.numpy(), atol=1e-3), 'dynamic-shape decoder mismatch'
    assert np.allclose(mem_o, memory.numpy(), atol=1e-4) and np.allclose(attn_o, enc_attn.numpy(), atol=1e-5)
    assert np.allclose(lp_o, ref[0].numpy(), atol=1e-3), 'decoder mismatch'
    print('ONNX parity OK')

    (OUT / 'fr_vocab.json').write_text(json.dumps(vocab_json(toks / 'fr.model'), ensure_ascii=False))
    (OUT / 'en_vocab.json').write_text(json.dumps(vocab_json(toks / 'en.model'), ensure_ascii=False))

    # Example sentences (first 40 test pairs) + tokenization ground truth for the JS tokenizer test
    with open(res / 'test_translations.tsv') as f:
        rows = list(csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE))
    examples = [{'fr': r['french'], 'en': r['reference'], 'greedy': r['greedy'], 'beam': r['beam3'],
                 'fr_ids': fr_tok.encode(r['french'])} for r in rows]
    (OUT / 'examples.json').write_text(json.dumps(examples[:40], ensure_ascii=False))
    if not args.fixed:
        Path('web/tests').mkdir(parents=True, exist_ok=True)
        Path('web/tests/tokenizer_cases.json').write_text(json.dumps(
            [{'text': r['fr'], 'ids': r['fr_ids']} for r in examples], ensure_ascii=False))
        training = json.loads(Path('results/training_history.json').read_text())
    else:
        training = training_block(json.loads((FIXED_RUN / 'result.json').read_text()))
    metrics = json.loads((res / 'metrics.json').read_text())
    metrics['training'] = training
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    for p in sorted(OUT.iterdir()):
        print(f'{p.name:20s} {p.stat().st_size / 1e6:6.2f} MB')


if __name__ == '__main__':
    main()
