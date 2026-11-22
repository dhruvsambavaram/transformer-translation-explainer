"""Post 4 summary table from results/post4_representations.json (run scripts/representation_probes.py first).

homog* = mean homograph balanced accuracy over porte/glace/joue/marche/tire/tour. 'été' is left out because static
subword tables separate its senses through tokenization alone (▁été in "a été" vs été after "l'"), and 'court'
has only 6 "short" examples.
"""
import json

import numpy as np

FAIR = ['porte', 'glace', 'joue', 'marche', 'tire', 'tour']
NAMES = {'bpe-L0': 'ours table, 0 enc layers', 'small-emb': 'ours table + 2 enc layers'}


def fair(r):
    return float(np.mean([r['homographs']['words'][w]['balanced_acc'] for w in FAIR]))


def mean(rs, f):
    return float(np.mean([f(r) for r in (rs if isinstance(rs, list) else [rs])]))


def main():
    d = json.load(open('results/post4_representations.json'))
    meaning = lambda r: r['semantics']['nn_same_category']  # noqa: E731
    selfsim = lambda r: r['self_similarity']['adjusted']  # noqa: E731
    out = {'inputs': {}, 'memory': {}}
    print(f"{'representation':36s} {'meaning':>8s} {'homog*':>7s} {'selfsim':>7s}  BLEU (3 seeds)")
    for k in ['fasttext', 'bpemb', 'camembert-static', 'camembert', 'ours-table']:
        r = d['inputs'][k]
        out['inputs'][k] = {'meaning': round(mean(r, meaning), 3), 'homog': round(mean(r, fair), 3), 'selfsim': round(mean(r, selfsim), 3)}
        print(f"{'raw ' + k:36s} {mean(r, meaning):8.2f} {mean(r, fair):7.2f} {mean(r, selfsim):7.2f}")
    for k in ['fasttext-L0', 'fasttext-L2', 'bpemb-L0', 'bpemb-L2', 'camembert-static-L0', 'camembert-static-L2',
              'camembert-L0', 'camembert-L2', 'bpe-L0', 'small-emb']:
        rs, b = d['memory'][k], d['bleu'][k]
        out['memory'][k] = {'meaning': round(mean(rs, meaning), 3), 'homog': round(mean(rs, fair), 3),
                            'selfsim': round(mean(rs, selfsim), 3), 'bleu': b}
        print(f"{'decoder reads: ' + NAMES.get(k, k):36s} {mean(rs, meaning):8.2f} {mean(rs, fair):7.2f} {mean(rs, selfsim):7.2f}"
              f"  {b['mean']:6.2f} [{b['min']:.2f}-{b['max']:.2f}]  {b['trainable_params'] / 1e6:.2f}M trainable")
    json.dump(out, open('results/post4_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
