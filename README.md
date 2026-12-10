<div align="center">

# HOIWorld

### **Peeled Depth as a Unified Action Interface for Dexterous World Models**

[![arXiv](https://img.shields.io/badge/arXiv-2611.36535-b31b1b.svg)](https://arxiv.org/abs/2611.36535)
[![Project Page](https://img.shields.io/badge/Project%20Page-HOIWorld-009e73.svg)](https://alaradirik.github.io/hoiworld/)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Models-HOIWorld-yellow.svg)](https://huggingface.co/adirik/HOIWorld)


[**Alara Dirik**](https://alaradirik.github.io/) · **Rolandos Alexandros Potamias** · **Stefanos Zafeiriou**

</div>

<p align="center">
  <img src="https://github.com/alaradirik/hoiworld/blob/webpage/static/images/teaser.png" alt="HOIWorld generates egocentric hand-object interaction videos from hand control, object control, or both." width="100%">
</p>

HOIWorld is a dexterous world model that you can drive with **bimanual hand trajectories, 6-DoF object trajectories, or both**. Given a reference frame, a camera trajectory and the action, it generates an egocentric video of the interaction and imagines whatever the action leaves unspecified: how a grasped object responds to the hands, or which hand motion and contacts produce a given object trajectory.

Trained only on HOT3D, HOIWorld outperforms specialized baselines under both hand and object control on HOT3D, and transfers zero-shot to EgoDex and OakInk2.

[Installation](#installation) · [Checkpoints](#checkpoints) · [Data format](#data-format) · [Inference](#inference) · [Training](#training) · [Citation](#citation)

## News

- **2026-12**: Code, checkpoints, sample HOT3D clips (`examples/hot3d_demo/`), and HOT3D preprocessing / geometric action compiler code ([`docs/PREPROCESS_HOT3D.md`](docs/PREPROCESS_HOT3D.md)) are released.

## Installation

We train and run inference on a single NVIDIA H200 (141 GB), with multi-GPU training supported via `accelerate` (`NUM_GPUS` in `scripts/train.sh`). Requires **Python 3.10+** and a CUDA build of **PyTorch 2.5+** (`torch.nn.attention.flex_attention`).

```bash
git clone https://github.com/alaradirik/HOIWorld.git
cd HOIWorld
conda create -n hoiworld python=3.10 -y
conda activate hoiworld
conda install ffmpeg -y
pip install -e .
```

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

```bash
hf download alibaba-pai/Wan2.2-Fun-A14B-Control --local-dir <your_target_data_folder>/Wan2.2-Fun-A14B-Control
```

Then download the HOIWorld weights, one LoRA per expert:

```bash
hf download adirik/HOIWorld --local-dir checkpoints/HOIWorld
```

Each `step-40000.safetensors` file holds the rank-32 LoRA weights on the self-attention, cross-attention and feed-forward layers of all 40 DiT blocks, together with the per-layer, per-head attention-bias gates. The VAE and text encoder are not modified.

## Data format

The geometric action compiler converts a reference image, camera trajectory, and hand and/or 6-DoF object trajectories into a peeled control video and an action mask. Both **training and inference** expect a [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)-style split directory with a `metadata.csv` (relative paths are resolved against that directory) and the per-clip action masks that drive action-biased attention:

```
<data_split>/
├── metadata.csv
├── clips/
│   ├── depth_001.mp4      # peeled control video (49 frames, 832×480)
│   ├── target_001.mp4     # ground-truth RGB clip
│   ├── ref_001.png        # first frame
│   └── mask_001.npz       # action mask (uint8 `fg_mask`, shape [T, H, W])
└── chunk_meta/            # optional; used by inference.py to name outputs by source stem and parse input mode 
    └── 001.json
```

Each row in `metadata.csv` specifies one 49-frame, 832×480 clip:

| Column | Content |
|---|---|
| `video` | Target RGB clip (`.mp4`); ground truth for training and side-by-side inference comparisons. |
| `control_video` | Peeled control video (`.mp4`): grayscale scene depth with the peeled action layer in color. |
| `reference_image` | First frame of the clip (`.png` / `.jpg`). |
| `prompt` | Text description of the interaction. |
| `mode` | Control mode: `scene_hands` (hand control), `scene_objects` (object control), or `hands_objects` (joint control without a scene). |
| `foreground_mask` | Action mask (`.npz`) with a `uint8` array `fg_mask` of shape `[T, H, W]`: `1` on visible pixels of the controlled meshes, `0` elsewhere. |

[`examples/hot3d_demo/`](examples/hot3d_demo/) contains a ready-to-run split with three clips-one per control mode—to test inference out of the box. To build a split from raw HOT3D Aria sequences, see [**HOT3D preprocessing**](docs/PREPROCESS_HOT3D.md).

## Inference

To try HOIWorld on the example demo clips (all three control modes):

```bash
WAN_ROOT=/path/to/Wan2.2-Fun-A14B-Control \
DATA_ROOT=examples/hot3d_demo \
MODE=all \
bash scripts/inference.sh
```

Set `MODE` to `scene_hands`, `scene_objects`, `hands_objects` if your dataset has a single mode, or `all` otherwise, and point `DATA_ROOT` to any dataset split matching the format above (override `CKPT_ROOT` or `OUTPUT_DIR` if needed). For each clip, the script writes the control, ground-truth and predicted videos, the reference frame, and a `*_comparison.mp4` with control, ground truth and prediction side by side. By default the script samples with 50 denoising steps and a classifier-free guidance scale of 5.0; see `python scripts/inference.py --help` for all options.

## Training

Start by preparing a training split in the expected format following [**HOT3D preprocessing**](docs/PREPROCESS_HOT3D.md) (excluding the held-out test sequences in [`preprocess/hot3d/hot3d_test_sequences.txt`](preprocess/hot3d/hot3d_test_sequences.txt)). Then train the two experts one after the other—the high-noise expert on timesteps [900, 1000] and the low-noise expert on [0, 900):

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
├── inference.sh           # inference with the released checkpoints
└── preprocess_hot3d.sh    # Pi3 → peeled compiler → dataset export (batch)
preprocess/
├── hot3d/                 # geometric action compiler + Pi3 infer + export
└── core/                  # chunking, metric scale, paper task sampling
third_party/
├── Pi3/                   # git submodule (Pi3X)
└── hot3d/                 # git submodule (HOT3D toolkit)
docs/
└── PREPROCESS_HOT3D.md    # data licenses, env, pipeline
diffsynth/
├── models/wan_video_dit_biased_attn.py   # action-biased attention and action-mask pooling
└── ...                                   # Wan model, pipeline and trainer from DiffSynth-Studio
examples/
└── hot3d_demo/                           # 3 sample preprocessed HOT3D clips (one per control mode)
```

## Acknowledgements

This code builds on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), trimmed to the Wan video components HOIWorld needs, and fine-tunes [Wan2.2-Fun-A14B-Control](https://github.com/aigc-apps/VideoX-Fun) from Alibaba PAI, built on [Wan2.2](https://github.com/Wan-Video/Wan2.2). We train on the [HOT3D](https://facebookresearch.github.io/hot3d/) dataset.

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
