"""Post 4: static vs contextual French representations, compared three ways.

    python scripts/representation_probes.py            # after scripts/run_post4.sh

Representations: the four frozen banks (fastText, BPEmb, CamemBERT's input table, CamemBERT contextual), our trained
embedding table, and the vectors each TRAINED translation model hands its decoder (the "memory"), for every run
<src>-L{0,2}-s{42,43,44}, bpe-L0-s*, and small-emb-s* (= ours, 2 encoder layers).
All comparisons are per WORD: a word split into several pieces is the average of its pieces.

1. Translation: test BLEU (greedy), mean and range over 3 seeds; validation loss after epoch 3 (learning speed).
2. Word meaning (static semantics): for ~70 words in 9 hand-made categories (animals, colours, clothes, ...), does a
   word's nearest neighbour belong to the same category? Chance = (category size - 1) / (words - 1).
3. Context: (a) homographs labelled by the English reference (porte = wears/door, glace = ice/ice cream, ...):
   leave-one-out nearest-centroid balanced accuracy. A static vector scores exactly 50% (chance).
   (b) self-similarity (Ethayarajh 2019): cosine between the same word's vectors in different sentences, minus the
   cosine between random different words. Static vectors score 1 - baseline; lower = more context-dependent.
Writes results/post4_representations.json.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_mt.data import load_pairs  # noqa: E402
from transformer_mt.frozen_src import OFFSET, FrozenSource, load_run  # noqa: E402
from transformer_mt.model import BOS_ID, EOS_ID  # noqa: E402

SEEDS = (42, 43, 44)
CATEGORIES = {
    'animals': 'chien chat cheval vache oiseau mouton chèvre taureau chameau éléphant'.split(),
    'colours': 'rouge bleu vert jaune noir blanc rose orange violet gris'.split(),
    'people': 'homme femme garçon fille enfant bébé personne dame adolescent'.split(),
    'clothes': 'chemise chapeau veste pantalon robe casquette manteau jupe casque'.split(),
    'places': 'plage rue parc ville montagne forêt lac rivière champ route'.split(),
    'vehicles': 'voiture vélo bus moto bateau camion train avion'.split(),
    'numbers': 'deux trois quatre cinq six'.split(),
    'body': 'main tête bras jambe visage cheveux bouche pied'.split(),
    'instruments': 'guitare piano batterie violon tambour trompette saxophone'.split(),
}
# French homograph -> {sense: regex on the English reference}. Sentences matching 0 or 2+ senses are skipped.
HOMOGRAPHS = {
    'porte': {'wears/carries': r'\b(wear|carr|hold)', 'door': r'\bdoors?\b'},
    'glace': {'ice': r'\bice\b(?! ?-?cream)', 'ice cream': r'ice ?-?cream'},
    'joue': {'plays': r'\bplay', 'cheek': r'\bcheek'},
    'marche': {'walks': r'\bwalk', 'step': r'\bsteps?\b'},
    'été': {'summer': r'\bsummer', 'been': r'\bbeen\b'},
    'tire': {'pulls': r'\b(pull|drag|tow)', 'shoots': r'\b(shoot|fir)'},
    'tour': {'tower': r'\btower', 'turn': r'\bturn'},
    'court': {'runs': r'\brun', 'short': r'\bshort'},
}
PUNCT = re.compile(r'^[^\w]+$')


def word_groups(units):
    """Units (pieces, or fastText words) -> [(word lower-case, [unit indices])]. '▁' starts a word; punctuation stands alone."""
    if not any(u.startswith('▁') for u in units):  # fastText: units are already words
        return [(u.lower(), [k]) for k, u in enumerate(units)]
    out = []
    for k, u in enumerate(units):
        bare = u.lstrip('▁')
        if not out or u.startswith('▁') or PUNCT.match(bare) or PUNCT.match(out[-1][0]):
            out.append([bare.lower(), [k]])
        else:
            out[-1][0] += bare.lower()
            out[-1][1].append(k)
    return [(w, ks) for w, ks in out if w]


def norm_word(w):
    return w.strip("'’").lower()


class Rep:
    """A way of turning a French sentence into one vector per word."""

    def __init__(self, name, fr, fn):
        self.name, self.fr, self.fn = name, fr, fn

    def words(self, text):
        units = self.fr.encode(text, out_type=str)
        ids = self.fr.encode(text)
        vecs = self.fn(ids)  # [len(units), d]
        return [(norm_word(w), vecs[ks].mean(0)) for w, ks in word_groups(units)]


def bank_rep(name, fr):
    bank = fr.bank.float().numpy()
    return Rep(name, fr, lambda ids: np.stack([bank[i - OFFSET] if i >= OFFSET else np.zeros(bank.shape[1]) for i in ids]))


def table_rep(name, model, fr):
    W = model.src_embedding.weight.detach().numpy()
    return Rep(name, fr, lambda ids: W[ids])


def memory_rep(name, model, fr):
    def fn(ids):
        src = torch.tensor([[BOS_ID] + ids + [EOS_ID]])
        with torch.no_grad():
            return model.encode(src, model.make_src_mask(src))[0, 1:-1].numpy()
    return Rep(name, fr, fn)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def semantics(rep, corpus):
    """Type-level vector = average over up to 30 occurrences in the corpus (identical to the static row for static reps)."""
    want = {w for ws in CATEGORIES.values() for w in ws}
    acc = defaultdict(list)
    for s in corpus:
        present = {norm_word(t) for t in re.findall(r"\w+", s.lower())} & want
        if not any(len(acc[w]) < 30 for w in present):
            continue
        for w, v in rep.words(s):
            if w in want and len(acc[w]) < 30:
                acc[w].append(v)
    cat = {w: c for c, ws in CATEGORIES.items() for w in ws if w in acc}
    W = list(cat)
    V = np.stack([np.mean(acc[w], 0) for w in W])
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    S = V @ V.T
    np.fill_diagonal(S, -np.inf)
    nn = S.argmax(1)
    hit = np.mean([cat[W[nn[i]]] == cat[w] for i, w in enumerate(W)])
    chance = np.mean([(sum(1 for x in W if cat[x] == cat[w]) - 1) / (len(W) - 1) for w in W])
    show = {w: [W[j] for j in np.argsort(-S[i])[:3]] for i, w in enumerate(W) if w in ('chien', 'rouge', 'homme', 'plage', 'guitare', 'vélo')}
    return {'nn_same_category': round(float(hit), 3), 'chance': round(float(chance), 3), 'words': len(W), 'neighbours': show}


def homographs(rep, pairs):
    out = {}
    for w, senses in HOMOGRAPHS.items():
        X, y = [], []
        for fr, en in pairs:
            if not re.search(r'\b' + w + r'\b', fr.lower()):
                continue
            hit = [k for k, rx in senses.items() if re.search(rx, en.lower())]
            if len(hit) != 1:
                continue
            vs = [v for ww, v in rep.words(fr) if ww == w]
            if len(vs) == 1:
                X.append(vs[0] / (np.linalg.norm(vs[0]) + 1e-9))
                y.append(hit[0])
        y = np.array(y)
        classes = sorted(set(y))
        if len(classes) < 2 or min((y == c).sum() for c in classes) < 5:
            continue
        X = np.stack(X)
        # leave-one-out nearest centroid; exact ties (identical static vectors) count as half right
        sums = {c: X[y == c].sum(0) for c in classes}
        cnt = {c: (y == c).sum() for c in classes}
        correct = np.zeros(len(y))
        for i in range(len(y)):
            sc = {}
            for c in classes:
                n = cnt[c] - (y[i] == c)
                cen = (sums[c] - (X[i] if y[i] == c else 0)) / n
                sc[c] = cos(X[i], cen)
            best = max(sc.values())
            winners = [c for c in classes if abs(sc[c] - best) < 1e-6]
            correct[i] = (y[i] in winners) / len(winners)
        bal = np.mean([correct[y == c].mean() for c in classes])
        out[w] = {'balanced_acc': round(float(bal), 3), 'n': {c: int(cnt[c]) for c in classes}}
    vals = [v['balanced_acc'] for k, v in out.items() if k != 'court']
    return {'mean_balanced_acc': round(float(np.mean(vals)), 3), 'words': out}


def self_similarity(rep, corpus, rng):
    occ = defaultdict(list)
    for s in corpus:
        for w, v in rep.words(s):
            if w.isalpha() and len(occ[w]) < 20:
                occ[w].append(v / (np.linalg.norm(v) + 1e-9))
    words = [w for w, vs in occ.items() if len(vs) >= 5]
    self_sim = np.mean([np.mean([vs[i] @ vs[j] for i in range(len(vs)) for j in range(i + 1, len(vs))]) for vs in (occ[w] for w in words)])
    pool = [(w, v) for w in words for v in occ[w]]
    base = []
    while len(base) < 5000:
        (a, va), (b, vb) = rng.choice(pool), rng.choice(pool)
        if a != b:
            base.append(va @ vb)
    return {'self_sim': round(float(self_sim), 3), 'baseline': round(float(np.mean(base)), 3),
            'adjusted': round(float(self_sim - np.mean(base)), 3), 'words': len(words)}


def evaluate(rep, pairs, corpus):
    rng = random.Random(0)
    return {'semantics': semantics(rep, corpus), 'homographs': homographs(rep, pairs),
            'self_similarity': self_similarity(rep, corpus[:3000], rng)}


def summary(name, r):
    s, h, ss = r['semantics'], r['homographs'], r['self_similarity']
    return (f'{name:28s} meaning: NN same category {s["nn_same_category"]:.2f} (chance {s["chance"]:.2f}) · '
            f'homographs {h["mean_balanced_acc"]:.2f} (chance 0.50) · self-sim adj {ss["adjusted"]:.2f}')


def main():
    pairs = [p for s in ('train', 'val', 'test_2016_flickr') for p in load_pairs(s)]
    corpus = [fr for fr, _ in pairs]
    report = {'inputs': {}, 'memory': {}, 'bleu': {}}
    # 1. translation
    variants = [f'{src}-L{L}' for src in ('fasttext', 'bpemb', 'camembert-static', 'camembert') for L in (0, 2)] + ['bpe-L0', 'small-emb']
    for v in variants:
        rs = [json.loads(p.read_text()) for s in SEEDS if (p := Path(f'runs/{v}-s{s}/result.json')).exists()]
        if not rs:
            continue
        b = [r['bleu_test_greedy'] for r in rs]
        report['bleu'][v] = {'test_greedy': b, 'mean': round(float(np.mean(b)), 2), 'min': min(b), 'max': max(b),
                             'val_greedy_mean': round(float(np.mean([r['bleu_val_greedy'] for r in rs])), 2),
                             'val_loss_epoch3': round(float(np.mean([r['history'][2]['val_loss'] for r in rs])), 3),
                             'trainable_params': rs[0]['params']}
        print(f'{v:20s} test BLEU {np.mean(b):5.2f}  [{min(b):.2f}-{max(b):.2f}]  n={len(b)}  val loss @3 {report["bleu"][v]["val_loss_epoch3"]}', flush=True)
    # 2-3. the representations themselves, before any translation training
    for src in ('fasttext', 'bpemb', 'camembert-static', 'camembert'):
        r = evaluate(bank_rep(src, FrozenSource(src)), pairs, corpus)
        report['inputs'][src] = r
        print(summary(f'input: {src}', r), flush=True)
    for s in SEEDS:
        model, fr, _ = load_run(f'runs/small-emb-s{s}')
        r = evaluate(table_rep('ours table', model, fr), pairs, corpus)
        report['inputs'].setdefault('ours-table', []).append(r)
        print(summary(f'input: ours table s{s}', r), flush=True)
    # ... and what each trained model's decoder actually reads
    for v in variants:
        for s in SEEDS:
            d = Path(f'runs/{v}-s{s}')
            if not (d / 'result.json').exists():
                continue
            model, fr, _ = load_run(d)
            r = evaluate(memory_rep(v, model, fr), pairs, corpus)
            report['memory'].setdefault(v, []).append(r)
            print(summary(f'memory: {v}-s{s}', r), flush=True)
    Path('results/post4_representations.json').write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
