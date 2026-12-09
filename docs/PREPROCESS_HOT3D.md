# HOT3D Preprocessing

Converts raw [HOT3D](https://facebookresearch.github.io/hot3d/) Aria sequences into a HOIWorld dataset (`clips/`, `metadata.csv`) matching [`examples/hot3d_demo/`](../examples/hot3d_demo/).

## 1. Setup

Download HOT3D Aria sequences and the **Assets** folder (containing `instance.json`) from the [Project Aria HOT3D page](https://www.projectaria.com/datasets/hot3D/), then initialize submodules and install the preprocessing dependencies:

```bash
git submodule update --init --recursive
pip install -e ".[preprocess]"
pip install -e third_party/Pi3
```

This pulls [`third_party/Pi3`](https://github.com/yyfz/Pi3) (Pi3X scene lifting) and [`third_party/hot3d`](https://github.com/facebookresearch/hot3d) (HOT3D loaders). Verify headless GPU rendering with Open3D (EGL):

```bash
python -c "import open3d as o3d; o3d.visualization.rendering.OffscreenRenderer(64, 64)"
```

## 2. Run the Pipeline

Run the steps below from the repository root for a sequence (e.g., `P0009`):

**Step 1 — Scene lifting (`pi3_infer_chunks.py`):** splits the Aria RGB stream into overlapping 92-frame chunks, lifts each chunk's first frame with Pi3X, and strips hand points with SAM3 (`--remove-hands`).

```bash
python preprocess/hot3d/pi3_infer_chunks.py \
  --vrs /path/to/P0009/recording.vrs \
  --camera-models /path/to/P0009/camera_models.json \
  --output-dir /path/to/P0009/chunks \
  --remove-hands
```

**Step 2 — Geometric action compiler (`compile.py`):** aligns the Pi3 scene to metric HOT3D hand/object geometry, renders peeled control videos (`*_depth.mp4`), undistorted RGB targets (`*_gt.mp4`), first-frame PNGs, and action masks (`*_fg_mask.npz`).

```bash
python preprocess/hot3d/compile.py \
  --chunks-dir /path/to/P0009/chunks \
  --sequence-folder /path/to/P0009 \
  --vrs /path/to/P0009/recording.vrs \
  --object-library /path/to/hot3d/assets \
  --task paper
```

- `--task paper` (default) deterministically assigns one mode per chunk using `--task-seed`: **45%** `scene_hands`, **45%** `scene_objects`, **10%** `hands_objects` (no scene). Pass a specific mode to render all chunks in that mode, or `cycle` to alternate by chunk index.

**Step 3 — Caption GT clips:** caption the generated `*_gt.mp4` clips with a VLM and save a JSON or JSONL file mapping each clip filename to its text prompt:

```json
[{"file": "P0009_0000_gt.mp4", "description": "Egocentric view of a person..."}]
```

**Step 4 — Export dataset (`export_dataset.py`):** transcodes clips to 49 frames at 16 fps, rotates 90° CW, resizes to 832×480, and writes `clips/`, `chunk_meta/`, and `metadata.csv`.

```bash
python preprocess/hot3d/export_dataset.py \
  --chunks-dir /path/to/P0009/chunks \
  --results-json /path/to/results.json \
  --output-root /path/to/P0009/dataset
```

For multiple sequences under one root (`<data_folder>/<seq>/chunks/`), pass `--data-folder` instead of `--chunks-dir`.

## 3. Batch Processing & Splits

If you already have captions, [`scripts/preprocess_hot3d.sh`](../scripts/preprocess_hot3d.sh) runs Steps 1, 2, and 4 across all sequences in a dataset directory:

```bash
HOT3D_DATASET=/path/to/hot3d/dataset \
HOT3D_ASSETS=/path/to/hot3d/dataset/assets \
OUTPUTS=/path/to/outputs \
RESULTS_JSON=/path/to/results.json \
bash scripts/preprocess_hot3d.sh
```

To match the paper's train/test split, hold out the 12 evaluation sequences listed in [`preprocess/hot3d/hot3d_test_sequences.txt`](../preprocess/hot3d/hot3d_test_sequences.txt).
