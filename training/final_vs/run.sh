#!/usr/bin/env bash
# All observations and hardware feedback are from files. Never calls make run.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=$PWD/training/final_vs
out=$(mktemp -d "$PWD/runs/final-vs-XXXXXXXX")
echo "$out"
export OPENBLAS_NUM_THREADS=1
if [[ $# == 0 ]]; then
    ./scripts/train-vgm-vs "$out" ../final_vs/extract >"$out/extract.log"
else
    # Reuse the verified RGB export and the exact frozen live episode list.
    old=$(realpath -e "$1")
    ln -s "$old/wrist" "$out/wrist"
    cp "$old/input.json" "$old/handoffs.json" "$out/"
fi
cd "$out"
ik() { bash "$src/ik.sh" "$out" "$1" > "$1.log"; }
if [[ ! -f handoffs.json ]]; then ik live; fi
ik references
for file in experiment memory finish gate freeze; do python3 "$src/$file.py" > "dev-$file.log"; done
for file in experiment memory finish gate; do python3 "$src/$file.py" --test > "test-$file.log"; done
for file in shadow refresh pose; do python3 "$src/$file.py" > "$file.log"; done
for file in dynamics replay join sixd; do ik "$file"; done
python3 "$src/aggregate.py" > aggregate.log
python3 "$src/verify.py"
python3 "$src/chart.py"
python3 "$src/view.py"
if command -v node >/dev/null; then node "$src/check.cjs" >viewer-check.log; fi
