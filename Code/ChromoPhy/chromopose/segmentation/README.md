# ChromoPose 3D Segmentation

3D instance segmentation for crowded, curved chromosomes in live-cell microscopy volumes.

## Setup

Install dependencies from `Code/ChromoPhy/chromopose/requirements.txt` and download the [ChromoPose checkpoint](../../../../docs/downloads.md#chromoworld-weights).

## Inference on 3D / 4D TIFFs

Run directly on any calibrated 3D (`ZYX`) or 4D (`TZYX`) DAPI volume — input volumes are resized internally and masks are restored to native resolution:

```bash
python Code/ChromoPhy/chromopose/segmentation/infer.py \
  --in_path /path/to/input.tif \
  --out_path /path/to/masks \
  --ckpt Checkpoint/ChromoPhy/ChromoPose/last.pth \
  --gpu_id 0
```

## Training & Evaluation (Chimps Benchmark)

1. **Prepare targets** from paired [Chimps data](../../../../docs/downloads.md#chimps--external-paired-imagemask-benchmark):

```bash
python Code/ChromoPhy/chromopose/segmentation/preprocess.py \
  --chimp-root Dataset/4D/Chimps \
  --out-root Dataset/4D/ChromoPoseTargets
```

2. **Train**:

```bash
python Code/ChromoPhy/chromopose/segmentation/train.py \
  --index-path Dataset/4D/ChromoPoseTargets/index.jsonl \
  --data-root Dataset/4D/ChromoPoseTargets
```

3. **Evaluate on held-out test split**:

```bash
python Code/ChromoPhy/chromopose/segmentation/evaluate.py \
  --index-path Dataset/4D/ChromoPoseTargets/index.jsonl \
  --data-root Dataset/4D/ChromoPoseTargets \
  --checkpoint Checkpoint/ChromoPhy/ChromoPose/last.pth \
  --output-dir results/chromopose_eval
```

<details>
<summary>Package layout & inference defaults</summary>

| File | Responsibility |
| :--- | :--- |
| `model.py` | 3D U-Net architecture & checkpoint helpers |
| `dataloader.py` | TIFF loading, normalization & augmentations |
| `preprocess.py` | Flow/distance target generation from paired masks |
| `train.py` | Training loop, losses & validation |
| `evaluate.py` | Held-out benchmark metrics & visual panels |
| `infer.py` | Deployment 3D/4D TIFF inference (two-phase flow decoder) |
| `visualize.py` | Volume and mask plotting helpers |

- Default inference settings (`Checkpoint/ChromoPhy/ChromoPose/training_run/args.json`): `64×256×256`, `flow_scale=5`, foreground threshold `0.5`, 200 flow iterations, step `0.75`.

</details>
