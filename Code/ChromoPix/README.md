# ChromoPix

State-invariant 24-class chromosome segmentation and identification for fixed-cell **G-banding** and **FISH** images.

## Setup

Install dependencies and place the [ChromoPix and DINOv3 ViT-B/16 weights](../../docs/downloads.md) under `Checkpoint/`:

```bash
pip install -r Code/ChromoPix/requirements.txt
```

## Inference

Run 24-class prediction on fixed-cell images (outputs normalized polygon `.txt` files under `Code/Analyze/results/predictions/ChromoPix`):

```bash
python Code/ChromoPix/chromopix/infer.py --gpu_id 0
```

## Training & Evaluation

```bash
# Train on Dataset/2D (pass GPU IDs to the launcher)
bash Code/ChromoPix/chromopix/train.sh 0

# Run inference + held-out evaluation
python Code/ChromoPix/chromopix/evaluate.py --gpu-ids 0

# Or evaluate an existing prediction folder
python Code/ChromoPix/chromopix/evaluate.py \
  --prediction-dir Code/Analyze/results/predictions/ChromoPix
```

<details>
<summary>Evaluation protocol & defaults</summary>

- **Weights:** `Checkpoint/ChromoPix/chromopix.pth` + `Checkpoint/Outsource/DINOv3/dinov3_vitb16.pth`.
- **Resolution:** Inference runs at `512×512` and maps predicted polygons back to the original image grid.
- **Class filter:** `--class-filter present-in-gt` (default) evaluates classes annotated in each image (useful for sparse FISH labels); use `--class-filter all` to score all 24 predicted classes.
- **Outputs:** Training/evaluation reports are written to `Code/ChromoPix/outputs/`.

</details>
