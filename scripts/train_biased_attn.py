"""
HOIWorld training entry-point: Wan2.2-Fun-A14B-Control LoRA with action-biased
self-attention (FlexAttention). Mirrors `train.py` but:
  - loads the per-clip action mask (`foreground_mask`, an .npz) and pools it to
    the DiT token grid via a dedicated data operator, and
  - installs biased attention on the DiT expert(s) after LoRA injection, and
  - optionally drops the prompt and the reference image during training.

Reuses `WanTrainingModule` / `wan_parser` from `train.py`.
"""

import os
import random
import sys

import accelerate
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import WanTrainingModule, wan_parser  # noqa: E402

from diffsynth.core import UnifiedDataset  # noqa: E402
from diffsynth.core.data.operators import (  # noqa: E402
    DataProcessingOperator,
    ImageCropAndResize,
    LoadAudio,
    LoadVideo,
    ToAbsolutePath,
)
from diffsynth.diffusion import *  # noqa: E402,F401,F403
from diffsynth.models.wan_video_dit_biased_attn import (  # noqa: E402
    enable_biased_attn,
    pool_fg_mask_to_tokens,
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y", "t")


class LoadForegroundMaskNPZ(DataProcessingOperator):
    """Load an .npz foreground mask and pool it to the DiT token grid."""

    def __init__(self, num_frames, height, width, key="fg_mask"):
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.key = key

    def __call__(self, data: str):
        arr = np.load(data)[self.key]
        return pool_fg_mask_to_tokens(arr, self.num_frames, self.height, self.width)


class WanTrainingModuleBiasedAttn(WanTrainingModule):
    def __init__(
        self,
        *args,
        attn_bias_mode="bg_to_fg",
        attn_bias_timestep="linear",
        attn_bias_timestep_pow=1.0,
        attn_bias_learnable=True,
        attn_bias_init=0.0,
        attn_bias_compile=True,
        prompt_dropout_prob=0.0,
        reference_dropout_prob=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        enable_biased_attn(
            self.pipe,
            mode=attn_bias_mode,
            timestep_schedule=attn_bias_timestep,
            timestep_pow=attn_bias_timestep_pow,
            learnable=attn_bias_learnable,
            init=attn_bias_init,
            compile_flex=attn_bias_compile,
        )
        self.prompt_dropout_prob = prompt_dropout_prob
        self.reference_dropout_prob = reference_dropout_prob

    def get_pipeline_inputs(self, data):
        inputs_shared, inputs_posi, inputs_nega = super().get_pipeline_inputs(data)
        if random.random() < self.prompt_dropout_prob:
            inputs_posi["prompt"] = ""
        if random.random() < self.reference_dropout_prob:
            inputs_shared["reference_image"] = None
        return inputs_shared, inputs_posi, inputs_nega


def biased_attn_parser():
    parser = wan_parser()
    parser.add_argument("--attn_bias_mode", type=str, default="bg_to_fg", choices=["bg_to_fg", "key_fg"],
                        help="bg_to_fg: only background queries attend more to foreground keys. key_fg: all queries.")
    parser.add_argument("--attn_bias_timestep", type=str, default="linear", choices=["linear", "constant"],
                        help="Timestep gate schedule. linear: stronger at high noise.")
    parser.add_argument("--attn_bias_timestep_pow", type=float, default=1.0, help="Exponent for the linear timestep gate.")
    parser.add_argument("--attn_bias_learnable", type=str2bool, default=True, help="Learn per-(layer,head) gate. If false, gate is fixed at --attn_bias_init.")
    parser.add_argument("--attn_bias_init", type=float, default=0.0, help="Initial (or fixed) gate value.")
    parser.add_argument("--attn_bias_compile", type=str2bool, default=True, help="torch.compile the flex_attention call.")
    parser.add_argument("--prompt_dropout_prob", type=float, default=0.0, help="Probability of replacing the prompt with an empty string.")
    parser.add_argument("--reference_dropout_prob", type=float, default=0.0, help="Probability of dropping the reference image.")
    return parser


if __name__ == "__main__":
    parser = biased_attn_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
            num_frames=args.num_frames,
            time_division_factor=4 if not args.framewise_decoding else 1,
            time_division_remainder=1 if not args.framewise_decoding else 0,
        ),
        special_operator_map={
            "foreground_mask": ToAbsolutePath(args.dataset_base_path) >> LoadForegroundMaskNPZ(args.num_frames, args.height, args.width),
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
            "wantodance_music_path": ToAbsolutePath(args.dataset_base_path),
        },
    )
    model = WanTrainingModuleBiasedAttn(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        attn_bias_mode=args.attn_bias_mode,
        attn_bias_timestep=args.attn_bias_timestep,
        attn_bias_timestep_pow=args.attn_bias_timestep_pow,
        attn_bias_learnable=args.attn_bias_learnable,
        attn_bias_init=args.attn_bias_init,
        attn_bias_compile=args.attn_bias_compile,
        prompt_dropout_prob=args.prompt_dropout_prob,
        reference_dropout_prob=args.reference_dropout_prob,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
