#!/usr/bin/env bash
# Per-sequence HOT3D pipeline: Pi3 scene lift → geometric action compiler → dataset export.
#
# Prerequisites:
#   git submodule update --init --recursive
#   conda env with preprocess extras (see docs/PREPROCESS_HOT3D.md)
#
# Example:
#   HOT3D_DATASET=/data/hot3d/dataset \\
#   HOT3D_ASSETS=/data/hot3d/dataset/assets \\
#   OUTPUTS=/data/hot3d_peeled \\
#   RESULTS_JSON=./captions/results.json \\
#   bash scripts/preprocess_hot3d.sh
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

HOT3D_DATASET="${HOT3D_DATASET:?Set HOT3D_DATASET to the HOT3D Aria dataset root}"
HOT3D_ASSETS="${HOT3D_ASSETS:-$HOT3D_DATASET/assets}"
OUTPUTS="${OUTPUTS:?Set OUTPUTS to the output root}"
RESULTS_JSON="${RESULTS_JSON:?Set RESULTS_JSON to captions (file/description entries)}"

PI3_DEVICE="${PI3_DEVICE:-cuda}"
TASK="${TASK:-paper}"
TASK_SEED="${TASK_SEED:-0}"
REMOVE_HANDS="${REMOVE_HANDS:-1}"

for cmd in ffmpeg python; do
  command -v "$cmd" >/dev/null || { echo "[ERROR] Missing $cmd" >&2; exit 1; }
done

if [[ ! -d "$REPO_ROOT/third_party/Pi3" || ! -d "$REPO_ROOT/third_party/hot3d/hot3d" ]]; then
  echo "[ERROR] Run: git submodule update --init --recursive" >&2
  exit 1
fi

PI3_EXTRA=()
if [[ "$REMOVE_HANDS" == "1" ]]; then
  PI3_EXTRA+=(--remove-hands)
fi

for seq_dir in "$HOT3D_DATASET"/*/; do
  [[ -d "$seq_dir" ]] || continue
  seq_name="$(basename "$seq_dir")"
  [[ "$seq_name" == "assets" ]] && continue

  vrs="$seq_dir/recording.vrs"
  cameras="$seq_dir/camera_models.json"
  [[ -f "$vrs" && -f "$cameras" ]] || continue

  chunks_dir="$OUTPUTS/$seq_name/chunks"
  export_dir="$OUTPUTS/$seq_name/dataset"
  mkdir -p "$chunks_dir"

  echo "========== $seq_name =========="

  python preprocess/hot3d/pi3_infer_chunks.py \
    --vrs "$vrs" \
    --camera-models "$cameras" \
    --output-dir "$chunks_dir" \
    --device "$PI3_DEVICE" \
    "${PI3_EXTRA[@]}"

  python preprocess/hot3d/compile.py \
    --chunks-dir "$chunks_dir" \
    --output-dir "$chunks_dir" \
    --sequence-folder "$seq_dir" \
    --vrs "$vrs" \
    --object-library "$HOT3D_ASSETS" \
    --task "$TASK" \
    --task-seed "$TASK_SEED"

  python preprocess/hot3d/export_dataset.py \
    --chunks-dir "$chunks_dir" \
    --results-json "$RESULTS_JSON" \
    --output-root "$export_dir" \
    --project-root "$REPO_ROOT"
done

echo "Done. Outputs under $OUTPUTS"