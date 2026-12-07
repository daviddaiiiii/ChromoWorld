# Figures 2–3: ChromoPix Evaluation & Robustness

Run 24-class segmentation, compute benchmark metrics, and generate perturbation tests on [`Dataset/2D`](../../../Dataset/README.md#2d-chromosome-images-and-polygon-annotations).

## Predict & Score

```bash
# 1. Predict 24-class polygons on Dataset/2D
python Code/Analyze/fig2-3/get-polygon_PNG2TXT.py --gpu_id 0

# 2. Compute overall & per-class metrics
python Code/Analyze/fig2-3/get-metrics_TXT2CSV.py
```

Outputs are written under `Code/Analyze/results/` (classes `0–21` = Chr 1–22, `22` = X, `23` = Y).

## Visualization & Perturbation Tests

- **Per-image overlays:** `Code/Analyze/fig2-3/get-visualize_TXT2PNG.py`
- **Robustness perturbations** (rotation, crowding, PSF blur): run `Code/Analyze/fig2-3/test-robustness_TXT2PNG.py` to generate synchronized image/label perturbations, then rerun inference and scoring on the generated pairs.
- **Reference panels:** See [`demo_outputs/Banding_5x3.png`](demo_outputs/Banding_5x3.png) and [`demo_outputs/FISH_5x3.png`](demo_outputs/FISH_5x3.png) (`Input / GT / 24-class Prediction`).

For model training and standalone evaluation options, see [`Code/ChromoPix/README.md`](../../ChromoPix/README.md).
