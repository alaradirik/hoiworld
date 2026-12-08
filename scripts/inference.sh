#!/bin/bash
# Runs HOIWorld on every sample of a dataset split. Run from the repo root.
#
#   WAN_ROOT=/path/to/Wan2.2-Fun-A14B-Control \
#   DATA_ROOT=/path/to/hot3d_peeled/test \
#   MODE=scene_hands \
#   bash scripts/inference.sh
set -e

WAN_ROOT=${WAN_ROOT:?set WAN_ROOT to the Wan2.2-Fun-A14B-Control directory}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to a dataset split (containing metadata.csv)}
CKPT_ROOT=${CKPT_ROOT:-checkpoints/HOIWorld}
MODE=${MODE:-scene_hands}           # scene_hands | scene_objects | hands_objects | all
OUTPUT_DIR=${OUTPUT_DIR:-outputs/hoiworld_$MODE}

python scripts/inference.py \
  --wan_root "$WAN_ROOT" \
  --data_base "$DATA_ROOT" \
  --data_meta "$DATA_ROOT/metadata.csv" \
  --high_noise_ckpt "$CKPT_ROOT/high_noise_lora/step-40000.safetensors" \
  --low_noise_ckpt "$CKPT_ROOT/low_noise_lora/step-40000.safetensors" \
  --mode "$MODE" \
  --num_frames 49 \
  --num_steps 50 \
  --cfg_scale 5.0 \
  --seed 42 \
  --output_dir "$OUTPUT_DIR"
