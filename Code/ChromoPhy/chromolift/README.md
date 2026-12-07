# ChromoLift

Conditional flow matching (`50`-step Euler ODE) that lifts compact 2D chromosome shape descriptors into 3D live-cell descriptor space.

## Setup

Download [`chromolift.pth`](../../../docs/downloads.md#chromoworld-weights) to `Checkpoint/ChromoPhy/ChromoLift/lifter_final.pth` and install dependencies:

```bash
pip install -r Code/ChromoPhy/chromolift/requirements.txt
```

> [!NOTE]
> `requirements.txt` pins `scikit-learn==1.7.1` to match the serialized `StandardScaler` objects inside the released checkpoint.

## Inference & Evaluation

```bash
# Lift 2D descriptor arrays [N, 7] into 3D space
python Code/ChromoPhy/chromolift/infer.py \
  --input /path/to/paired_input.npz \
  --output results/lifted_features.npz

# Score lifted predictions against paired 3D targets
python Code/ChromoPhy/chromolift/evaluate.py \
  --input /path/to/heldout_pairs.npz \
  --output results/lift_metrics.json
```

## Training

```bash
python Code/ChromoPhy/chromolift/train.py \
  --phy_3d /path/to/instance_3d_optimal.jsonl \
  --phy_3d_mip /path/to/instance_3d_naive.jsonl \
  --phy_2d /path/to/instance_2d.jsonl \
  --img_3d_mip /path/to/3D_features \
  --img_2d /path/to/2D_features \
  --output_dir results/chromolift_training
```

<details>
<summary>Input array schema</summary>

- **`features` (`[N, 7]`):** `norm_size`, `eccentricity`, `solidity`, `circularity`, `bulkiness`, `tortuosity`, `inertia_ratio`.
- **`condition` (`[N, 1536]`, optional):** Paired image embedding for conditioned lifting.
- **Note:** Bundled UMAP files under `Artifacts/fig5/` store 5D plotting coordinates and are separate from the 7D model inputs.

</details>
