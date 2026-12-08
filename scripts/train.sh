#!/bin/bash
# Trains the two HOIWorld LoRA experts (high-noise, then low-noise) on top of
# Wan2.2-Fun-A14B-Control with action-biased attention. Run from the repo root.
#
#   WAN_ROOT=/path/to/Wan2.2-Fun-A14B-Control \
#   DATA_ROOT=/path/to/hot3d_peeled/train \
#   OUTPUT_ROOT=outputs/train \
#   NUM_GPUS=8 \
#   bash scripts/train.sh
set -e

WAN_ROOT=${WAN_ROOT:?set WAN_ROOT to the Wan2.2-Fun-A14B-Control directory}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the training split (containing metadata.csv)}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/train}

NUM_GPUS=${NUM_GPUS:-8}
MAX_STEPS=${MAX_STEPS:-$((40000 / NUM_GPUS))}
SAVE_STEPS=${SAVE_STEPS:-$([ "$NUM_GPUS" -gt 1 ] && echo $((MAX_STEPS / 5)) || echo 5000)}
NUM_EPOCHS=${NUM_EPOCHS:-10}
NUM_WORKERS=${NUM_WORKERS:-2}
HIGH_LR=${HIGH_LR:-$([ "$NUM_GPUS" -gt 1 ] && echo 1e-4 || echo 5e-5)}
LOW_LR=${LOW_LR:-$([ "$NUM_GPUS" -gt 1 ] && echo 5e-5 || echo 2e-5)}
MAIN_PROCESS_PORT=${MAIN_PROCESS_PORT:-29500}

# Keep Triton/Inductor caches node-local to avoid lock contention on shared filesystems
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${USER:-user}-triton-cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/${USER:-user}-inductor-cache}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

ACCEL_ARGS=(--num_processes="$NUM_GPUS" --mixed_precision=no)
if [ "$NUM_GPUS" -gt 1 ]; then
  ACCEL_ARGS+=(--multi_gpu --main_process_port="$MAIN_PROCESS_PORT")
fi

# High-noise expert: timesteps [900, 1000]
accelerate launch "${ACCEL_ARGS[@]}" scripts/train_biased_attn.py \
  --dataset_base_path "$DATA_ROOT" \
  --dataset_metadata_path "$DATA_ROOT/metadata.csv" \
  --data_file_keys "video,control_video,reference_image,foreground_mask" \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 1 \
  --dataset_num_workers "$NUM_WORKERS" \
  --model_paths "[
    \"$WAN_ROOT/high_noise_model/diffusion_pytorch_model.safetensors\",
    \"$WAN_ROOT/models_t5_umt5-xxl-enc-bf16.pth\",
    \"$WAN_ROOT/Wan2.1_VAE.pth\"
  ]" \
  --tokenizer_path "$WAN_ROOT/google/umt5-xxl" \
  --learning_rate "$HIGH_LR" \
  --num_epochs "$NUM_EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_ROOT/HOIWorld_high_noise_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "control_video,reference_image,foreground_mask" \
  --max_timestep_boundary 0.358 \
  --min_timestep_boundary 0 \
  --attn_bias_mode "bg_to_fg" \
  --attn_bias_timestep "linear" \
  --attn_bias_learnable true \
  --attn_bias_init 0.0 \
  --prompt_dropout_prob 0.3 \
  --reference_dropout_prob 0.3

# Low-noise expert: timesteps [0, 900)
accelerate launch "${ACCEL_ARGS[@]}" scripts/train_biased_attn.py \
  --dataset_base_path "$DATA_ROOT" \
  --dataset_metadata_path "$DATA_ROOT/metadata.csv" \
  --data_file_keys "video,control_video,reference_image,foreground_mask" \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 2 \
  --dataset_num_workers "$NUM_WORKERS" \
  --model_paths "[
    \"$WAN_ROOT/low_noise_model/diffusion_pytorch_model.safetensors\",
    \"$WAN_ROOT/models_t5_umt5-xxl-enc-bf16.pth\",
    \"$WAN_ROOT/Wan2.1_VAE.pth\"
  ]" \
  --tokenizer_path "$WAN_ROOT/google/umt5-xxl" \
  --learning_rate "$LOW_LR" \
  --num_epochs "$NUM_EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "$OUTPUT_ROOT/HOIWorld_low_noise_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --extra_inputs "control_video,reference_image,foreground_mask" \
  --max_timestep_boundary 1 \
  --min_timestep_boundary 0.358 \
  --attn_bias_mode "bg_to_fg" \
  --attn_bias_timestep "linear" \
  --attn_bias_learnable true \
  --attn_bias_init 0.0 \
  --prompt_dropout_prob 0.3 \
  --reference_dropout_prob 0.3
