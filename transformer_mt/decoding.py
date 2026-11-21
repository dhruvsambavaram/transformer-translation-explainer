"""Greedy decoding and beam search, written with plain tensor operations."""
import torch
import torch.nn.functional as F

from .model import BOS_ID, EOS_ID, PAD_ID


@torch.no_grad()
def greedy_decode(model, src, max_len=64):
    """Pick the most likely next token at every step.

    Sentences that have produced EOS are frozen (padded) so nothing is appended after EOS.
    """
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)
    out = torch.full((src.size(0), 1), BOS_ID, dtype=torch.long, device=src.device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.output_projection(model.decode(out, memory, src_mask, model.make_tgt_mask(out)))[:, -1]
        logits[:, [BOS_ID, PAD_ID]] = float('-inf')
        nxt = logits.argmax(-1)
        nxt = torch.where(finished, torch.full_like(nxt, PAD_ID), nxt)
        out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
        finished |= nxt == EOS_ID
        if finished.all():
            break
    return out


@torch.no_grad()
def beam_search(model, src, beam_width=3, max_len=64, alpha=0.6):
    """Beam search per sentence; candidates scored by sum(log p) / L**alpha.

    L counts generated tokens including EOS (BOS excluded).
    """
    src_mask = model.make_src_mask(src)
    memory = model.encode(src, src_mask)
    results = []
    for i in range(src.size(0)):
        mem_i, mask_i = memory[i:i + 1], src_mask[i:i + 1]
        beams = [([BOS_ID], 0.0)]
        for _ in range(max_len):
            candidates = []
            alive = [b for b in beams if b[0][-1] != EOS_ID]
            candidates += [b for b in beams if b[0][-1] == EOS_ID]
            if not alive:
                break
            seqs = torch.tensor([b[0] for b in alive], device=src.device)
            logits = model.output_projection(model.decode(
                seqs, mem_i.expand(len(alive), -1, -1), mask_i, model.make_tgt_mask(seqs)))[:, -1]
            logits[:, [BOS_ID, PAD_ID]] = float('-inf')
            logp = F.log_softmax(logits, dim=-1)
            top_lp, top_id = logp.topk(beam_width, dim=-1)
            for (seq, score), lps, ids in zip(alive, top_lp.tolist(), top_id.tolist()):
                candidates += [(seq + [t], score + lp) for lp, t in zip(lps, ids)]
            candidates.sort(key=lambda c: c[1] / (len(c[0]) - 1) ** alpha, reverse=True)
            beams = candidates[:beam_width]
        results.append(beams[0][0])
    width = max(len(r) for r in results)
    return torch.tensor([r + [PAD_ID] * (width - len(r)) for r in results], device=src.device)


def ids_to_text(ids, tokenizer):
    """Drop BOS, cut at the first EOS, drop PAD, then detokenize."""
    clean = []
    for t in ids:
        if t == EOS_ID:
            break
        if t not in (BOS_ID, PAD_ID):
            clean.append(t)
    return tokenizer.decode(clean)
