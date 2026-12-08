<div align="center">

# HOIWorld

**Peeled Depth as a Unified Action Interface for Dexterous World Models**

[![arXiv](https://img.shields.io/badge/arXiv-2611.36535-b31b1b.svg)](https://arxiv.org/abs/2611.36535)
[![Project Page](https://img.shields.io/badge/Project%20Page-HOIWorld-009e73.svg)](https://alaradirik.github.io/hoiworld/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Models-HOIWorld-yellow.svg)](https://huggingface.co/adirik/HOIWorld)


[**Alara Dirik**](https://alaradirik.github.io/) · **Rolandos Alexandros Potamias** · **Stefanos Zafeiriou**

</div>

<p align="center">
  <img src="https://github.com/alaradirik/hoiworld/blob/webpage/static/images/teaser.png" alt="HOIWorld generates egocentric hand-object interaction videos from hand control, object control, or both." width="100%">
</p>

HOIWorld is a dexterous world model that you can drive with **bimanual hand trajectories, 6-DoF object trajectories, or both**. Given a reference frame, a camera trajectory and the action, it generates an egocentric video of the interaction and imagines whatever the action leaves unspecified: how a grasped object responds to the hands, or which hand motion and contacts produce a given object trajectory.

- **One control video for every action.** A geometric action compiler renders the scene, camera and action into a single view-aligned control video. The static scene appears as plain depth; the controlled hands and objects appear as **peeled depth**, which keeps fingers and grasped surfaces hidden by occlusion.
- **No action-specific encoders.** The peeled hits are drawn in the color channels that a grayscale depth control leaves unused, so the control video enters the depth-control branch of a pretrained video model unchanged. Hand, object and joint control differ only in which meshes are peeled.
- **Action-biased attention.** The only architectural change is a learnable, timestep-gated attention bias that lets background tokens attend more to the action tokens, implemented as a FlexAttention score modifier.

Trained only on HOT3D, HOIWorld outperforms specialized baselines under both hand and object control on HOT3D, and transfers zero-shot to EgoDex and OakInk2.

[Installation](#installation) · [Checkpoints](#checkpoints) · [Data format](#data-format) · [Inference](#inference) · [Training](#training) · [Citation](#citation)

## News

- **2026-12**: Code, checkpoints, and sample preprocessed HOT3D clips (`examples/hot3d_demo/`) released. HOT3D preprocessing and geometric action compiler scripts are coming soon.

## Installation

Use **Python 3.10+** and a CUDA build of **PyTorch 2.5 or newer**; the action-biased attention relies on `torch.nn.attention.flex_attention`.

```bash
git clone https://github.com/alaradirik/HOIWorld.git
cd HOIWorld
conda create -n hoiworld python=3.10 -y
conda activate hoiworld
pip install -e .
```

The inference script also calls `ffmpeg` to write side-by-side comparison videos; install it with your system package manager or `conda install ffmpeg`.

We train and run inference on a single NVIDIA H200 (141 GB). The attention bias runs through `torch.compile`d FlexAttention, which never materializes the full attention matrix; keep compilation enabled (the default), since eager FlexAttention runs out of memory at video resolution.

## Checkpoints

HOIWorld fine-tunes **Wan2.2-Fun-A14B-Control**, a two-expert model with separate high-noise and low-noise DiTs. Download the base model from [Hugging Face](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control) or [ModelScope](https://modelscope.cn/models/PAI/Wan2.2-Fun-A14B-Control). The scripts expect its original layout:

```
Wan2.2-Fun-A14B-Control/
├── high_noise_model/diffusion_pytorch_model*.safetensors
├── low_noise_model/diffusion_pytorch_model*.safetensors
├── models_t5_umt5-xxl-enc-bf16.pth
├── Wan2.1_VAE.pth
└── google/umt5-xxl/
```

Then download the HOIWorld weights, one LoRA per expert:

```bash
hf download adirik/HOIWorld --local-dir checkpoints/HOIWorld
```

Each `step-40000.safetensors` file holds the rank-32 LoRA weights on the self-attention, cross-attention and feed-forward layers of all 40 DiT blocks, together with the per-layer, per-head attention-bias gates. The VAE and text encoder are not modified.

## Data format

A dataset split is a directory with a `metadata.csv`; relative paths in the CSV are resolved against that directory.

| Column | Content |
|---|---|
| `video` | Target RGB clip (`.mp4`); used as ground truth for training and comparisons. |
| `control_video` | Peeled control video (`.mp4`): grayscale scene depth with the peeled action layer in color. |
| `reference_image` | First frame of the clip (`.png` / `.jpg`). |
| `prompt` | Text description of the interaction. |
| `mode` | Control mode: `scene_hands` (hand control), `scene_objects` (object control) or `hands_objects` (joint control without a scene). |
| `foreground_mask` | Action mask (`.npz`) with a `uint8` array `fg_mask` of shape `[T, H, W]`: `1` on visible pixels of the controlled meshes, `0` elsewhere. |

Clips are 49 frames at 832×480. The action mask only drives the attention bias: we pool it to the DiT token grid, with one token per 16×16 pixels and one latent frame per four video frames. The action itself reaches the model through the peeled layer of the control video.

[`examples/hot3d_demo/`](examples/hot3d_demo/) includes three preprocessed HOT3D clips—one per control mode (`scene_hands`, `scene_objects`, `hands_objects`)—to illustrate this layout and test inference out of the box. Scripts for building peeled control videos and action masks from raw HOT3D data will be added to this repository.

## Inference

To try HOIWorld on the bundled demo clips (all three control modes):

```bash
WAN_ROOT=/path/to/Wan2.2-Fun-A14B-Control \
DATA_ROOT=examples/hot3d_demo \
MODE=all \
bash scripts/inference.sh
```

Set `MODE` to `scene_hands`, `scene_objects`, `hands_objects`, or `all`, and point `DATA_ROOT` to any dataset split matching the format above (override `CKPT_ROOT` or `OUTPUT_DIR` if needed). For each clip, the script writes the control, ground-truth and predicted videos, the reference frame, and a `*_comparison.mp4` with control, ground truth and prediction side by side. By default the script samples with 50 denoising steps and a classifier-free guidance scale of 5.0; see `python scripts/inference.py --help` for all options.

## Training

Train the two experts one after the other, the high-noise expert on timesteps [900, 1000] and the low-noise expert on [0, 900):

```bash
WAN_ROOT=/path/to/Wan2.2-Fun-A14B-Control \
DATA_ROOT=/path/to/hot3d/train \
OUTPUT_ROOT=outputs/train \
bash scripts/train.sh
```

We train with the flow-matching objective of the base model, freeze the VAE and the text encoder, and fine-tune the DiT with LoRA together with the attention-bias gates. All hyperparameters are listed in [`scripts/train.sh`](scripts/train.sh); `python scripts/train_biased_attn.py --help` lists the options for the attention bias and the dropout.

## Repository layout

```
scripts/
├── train_biased_attn.py   # HOIWorld training entry point (LoRA + action-biased attention)
├── train.py               # base Wan LoRA trainer, reused by train_biased_attn.py
├── inference.py           # dataset inference and side-by-side comparisons
├── train.sh               # training recipe for both experts
└── inference.sh           # inference with the released checkpoints
diffsynth/
├── models/wan_video_dit_biased_attn.py   # action-biased attention and action-mask pooling
└── ...                                   # Wan model, pipeline and trainer from DiffSynth-Studio
examples/
└── hot3d_demo/                           # 3 sample preprocessed HOT3D clips (one per control mode)
```

## Acknowledgements

This code builds on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), trimmed to the Wan video components HOIWorld needs, and fine-tunes [Wan2.2-Fun-A14B-Control](https://github.com/aigc-apps/VideoX-Fun) from Alibaba PAI, built on [Wan2.2](https://github.com/Wan-Video/Wan2.2). We train on [HOT3D](https://facebookresearch.github.io/hot3d/) and evaluate zero-shot on [EgoDex](https://arxiv.org/abs/2505.11709) and [OakInk2](https://oakink.net/v2/).

## License

The code is released under the [Apache-2.0 license](LICENSE), inherited from DiffSynth-Studio. The released weights are LoRA adapters for Wan2.2-Fun-A14B-Control and are subject to the base model's license. Datasets used for training and evaluation keep their original licenses.

## Citation

```bibtex
@article{dirik2026hoiworld,
  title   = {Peeled Depth as a Unified Action Interface for Dexterous World Models},
  author  = {Dirik, Alara and Potamias, Rolandos Alexandros and Zafeiriou, Stefanos},
  journal = {arXiv preprint arXiv:2611.36535},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.36535}
}
```
