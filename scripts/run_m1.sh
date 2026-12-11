#!/usr/bin/env bash
# M1: train the frame-level baselines on several seeds, then evaluate them on val and test.
# Run from the repository root:   bash scripts/run_m1.sh
# Override any path or setting from the environment, e.g.
#   FEATURES=/data/polyp-features/dinov2_features SEEDS="0 1 2 3 4" bash scripts/run_m1.sh
set -euo pipefail

PY=${PY:-python}
SPLIT=${SPLIT:-split.csv}
FEATURES=${FEATURES:-dinov2_features}
ANN=${ANN:-frame_annotations}
OUT=${OUT:-runs/m1}
SEEDS=${SEEDS:-"0 1 2"}
MODELS=${MODELS:-"mean max abmil frame_transformer"}
EXTRA=${EXTRA:-}            # extra train.py flags, e.g. EXTRA="--epochs 50 --device cuda"

for f in "$SPLIT" "$FEATURES" "$ANN"; do
    [ -e "$f" ] || { echo "missing $f (set SPLIT / FEATURES / ANN)"; exit 1; }
done

runs=()
for model in $MODELS; do
    for seed in $SEEDS; do
        run="$OUT/${model}_s${seed}"
        runs+=("$run")
        if [ -f "$run/predictions_test.pt" ]; then
            echo "== $run already done, skipping"; continue
        fi
        echo "== training $run"
        $PY -m training.train --model "$model" --seed "$seed" \
            --split_csv "$SPLIT" --features_dir "$FEATURES" --ann_dir "$ANN" \
            --out "$run" --eval_test $EXTRA
    done
done

for split in val test; do
    $PY -m evaluation.evaluate_predictions --runs "${runs[@]}" --split "$split" --out "$OUT/metrics_$split.csv"
done
echo "M1 done. Metrics in $OUT/metrics_val.csv and $OUT/metrics_test.csv"
