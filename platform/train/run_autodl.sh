#!/usr/bin/env bash
# Train both variants and compare them on the holdout set, on one CUDA machine.
#
#   bash platform/train/run_autodl.sh trial   # one epoch: check speed and memory
#   bash platform/train/run_autodl.sh full    # both trainings + holdout comparison
#
# Run from the repository root. Paths can be overridden with environment variables.
set -euo pipefail

MODE="${1:?usage: run_autodl.sh trial|full}"
EXPORT="${EXPORT:-../export}"
BASE="${BASE:-../medsam_vit_b.pth}"
OUT="${OUT:-../results}"
CACHE="${CACHE:-../cache}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-2}"
mkdir -p "$OUT"

python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.__version__, torch.cuda.get_device_name(0))"

train() { # name, part, epochs
  python platform/train/finetune.py --export "$EXPORT" --checkpoint "$BASE" \
    --output "$OUT/$1.pth" --train-part "$2" --epochs "$3" \
    --batch-size "$BATCH" --amp --cache-dir "$CACHE"
}

case "$MODE" in
  trial)
    train trial all 1
    ;;
  full)
    train medsam_vit_b-ft-kvasir-v1 all "$EPOCHS"
    train medsam_vit_b-ft-kvasir-decoder-v1 decoder "$EPOCHS"
    python platform/train/evaluate_holdout.py --export "$EXPORT" \
      --split "$OUT/medsam_vit_b-ft-kvasir-v1.split.json" --baseline "$BASE" \
      --candidates "$OUT/medsam_vit_b-ft-kvasir-v1.pth" "$OUT/medsam_vit_b-ft-kvasir-decoder-v1.pth" \
      --device cuda --output "$OUT/holdout_comparison.json"
    ;;
  *)
    echo "unknown mode: $MODE" >&2
    exit 2
    ;;
esac
echo "DONE $MODE"
