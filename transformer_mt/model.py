"""A small encoder-decoder Transformer written from scratch (no nn.Transformer / nn.MultiheadAttention).

Every attention block can also hand back its attention weights, which is what the
web explainer visualises. The parameter names match the trained checkpoint.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal position encodings, added to the token embeddings."""

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


def scaled_dot_product_attention(query, key, value, mask=None):
    """softmax(Q K^T / sqrt(d_k)) V. Positions where mask == 0 get no attention."""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    weights = F.softmax(scores, dim=-1)
    return torch.matmul(weights, value), weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model, self.num_heads, self.d_k = d_model, num_heads, d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.qk_norm = False

    def enable_qk_norm(self):
        """QK-norm: LayerNorm each head's queries and keys before Q·Kᵀ, so the scores can't grow huge (experiment)."""
        self.qk_norm = True
        self.q_norm, self.k_norm = nn.LayerNorm(self.d_k), nn.LayerNorm(self.d_k)

    def forward(self, query, key, value, mask=None):
        b = query.size(0)
        Q = self.W_q(query).view(b, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(b, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(b, -1, self.num_heads, self.d_k).transpose(1, 2)
        if self.qk_norm:
            Q, K = self.q_norm(Q), self.k_norm(K)
        out, weights = scaled_dot_product_attention(Q, K, V, mask)
        # raw scaled scores (before masking / softmax), kept only for visualisation
        self.scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        out = out.transpose(1, 2).contiguous().view(b, -1, self.d_model)
        return self.W_o(out), weights  # weights: [batch, heads, q_len, k_len]


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_first=False):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        if self.norm_first:  # pre-norm: attention and FFN see LayerNorm(x); the skip path stays un-normalised
            h = self.norm1(x)
            attn, w = self.self_attn(h, h, h, mask)
            x = x + self.dropout(attn)
            return x + self.dropout(self.feed_forward(self.norm2(x))), w
        attn, w = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn))  # post-norm: skip connection, then LayerNorm
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x, w


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1, norm_first=False):
        super().__init__()
        self.norm_first = norm_first
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        if self.norm_first:
            h = self.norm1(x)
            attn, self_w = self.self_attn(h, h, h, tgt_mask)
            x = x + self.dropout(attn)
            attn, cross_w = self.cross_attn(self.norm2(x), memory, memory, src_mask)
            x = x + self.dropout(attn)
            return x + self.dropout(self.feed_forward(self.norm3(x))), self_w, cross_w
        attn, self_w = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn))
        attn, cross_w = self.cross_attn(x, memory, memory, src_mask)
        x = self.norm2(x + self.dropout(attn))
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x, self_w, cross_w


class Transformer(nn.Module):
    def __init__(self, src_vocab_size=4000, tgt_vocab_size=4000, d_model=128, num_heads=4,
                 num_encoder_layers=2, num_decoder_layers=2, d_ff=512, dropout=0.1, max_len=512,
                 norm_first=False, emb_std=None, emb_norm=False, pe_scale=1.0, qk_norm=False, src_feat_dim=None):
        """norm_first: pre-LayerNorm blocks (default: post-norm, as trained).
        emb_std: initial std of the embedding tables (default: PyTorch's 1.0; the original paper's recipe is d_model**-0.5).
        emb_norm: LayerNorm on (embedding + position) before the first layer, on both sides (as in BERT / BART).
        pe_scale: multiply the sinusoidal position pattern (length 8) by this factor. Experiment only.
        qk_norm: LayerNorm on queries and keys in every attention block (as in ViT-22B, Gemma 3, Qwen3).
        src_feat_dim: read the French side from a frozen pretrained bank (transformer_mt/frozen_src.py) of this width,
            through a trainable Linear -> LayerNorm adapter, instead of the trainable embedding table. Call
            model.src_features.attach(bank) before use. num_encoder_layers may be 0 (memory = adapter output)."""
        super().__init__()
        self.norm_first, self.emb_norm = norm_first, emb_norm
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, dropout, norm_first) for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, d_ff, dropout, norm_first) for _ in range(num_decoder_layers)])
        if norm_first:  # pre-norm stacks need a final LayerNorm on each side
            self.enc_norm, self.dec_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        if qk_norm:
            for mod in self.modules():
                if isinstance(mod, MultiHeadAttention):
                    mod.enable_qk_norm()
        if pe_scale != 1.0:
            self.pos_encoding.pe.mul_(pe_scale)
        if emb_norm:
            self.src_emb_norm, self.tgt_emb_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        if emb_std is not None:
            for emb in (self.src_embedding, self.tgt_embedding):
                nn.init.normal_(emb.weight, std=emb_std)
                with torch.no_grad():
                    emb.weight[PAD_ID].zero_()
        self.src_feat_dim = src_feat_dim
        if src_feat_dim:
            from .frozen_src import FrozenFeatures
            self.src_features = FrozenFeatures(src_feat_dim)
            self.src_adapter = nn.Sequential(nn.Linear(src_feat_dim, d_model), nn.LayerNorm(d_model))
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model

    @staticmethod
    def make_src_mask(src):
        return (src != PAD_ID).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, src_len]

    @staticmethod
    def make_tgt_mask(tgt):
        n = tgt.size(1)
        pad = (tgt != PAD_ID).unsqueeze(1).unsqueeze(2)
        causal = torch.tril(torch.ones(n, n, device=tgt.device, dtype=torch.bool))
        return pad & causal.unsqueeze(0).unsqueeze(0)  # [batch, 1, tgt_len, tgt_len]

    def encode(self, src, src_mask, return_attn=False):
        if self.src_feat_dim:  # frozen pretrained vectors -> 128 numbers of length ≈ √128, then the same position pattern
            x = self.pos_encoding(self.src_adapter(self.src_features(src)))
        else:
            x = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        x = self.dropout(self.src_emb_norm(x) if self.emb_norm else x)
        attns = []
        for layer in self.encoder_layers:
            x, w = layer(x, src_mask)
            attns.append(w)
        if self.norm_first:
            x = self.enc_norm(x)
        return (x, attns) if return_attn else x

    def decode(self, tgt, memory, src_mask, tgt_mask, return_attn=False):
        x = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        x = self.dropout(self.tgt_emb_norm(x) if self.emb_norm else x)
        self_attns, cross_attns = [], []
        for layer in self.decoder_layers:
            x, sw, cw = layer(x, memory, src_mask, tgt_mask)
            self_attns.append(sw)
            cross_attns.append(cw)
        if self.norm_first:
            x = self.dec_norm(x)
        return (x, self_attns, cross_attns) if return_attn else x

    def forward(self, src, tgt):
        src_mask, tgt_mask = self.make_src_mask(src), self.make_tgt_mask(tgt)
        return self.output_projection(self.decode(tgt, self.encode(src, src_mask), src_mask, tgt_mask))


def load_model(checkpoint='checkpoints/transformer_best.pth', device='cpu'):
    model = Transformer().to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.eval()
