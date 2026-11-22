#!/bin/bash
# Post 4 (static vs contextual French representations): every variant x 3 seeds, one queue per seed.
# Needs the banks: python scripts/build_frozen_src.py fasttext bpemb camembert-static camembert
# "ours" with 2 encoder layers = runs/small-emb-s4{2,3,4} (already trained).
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS=4
queue() {
  local s=$1
  for src in fasttext bpemb camembert-static camembert; do
    for L in 0 2; do
      [ -f "runs/$src-L$L-s$s/result.json" ] && continue
      python scripts/train.py --name "$src-L$L-s$s" --src "$src" --enc-layers "$L" --emb-std paper --seed "$s"
    done
  done
  [ -f "runs/bpe-L0-s$s/result.json" ] || python scripts/train.py --name "bpe-L0-s$s" --enc-layers 0 --emb-std paper --seed "$s"
}
mkdir -p runs/logs
queue 42 > runs/logs/post4-s42.log 2>&1 &
queue 43 > runs/logs/post4-s43.log 2>&1 &
queue 44 > runs/logs/post4-s44.log 2>&1 &
wait
echo "all post-4 runs finished"
