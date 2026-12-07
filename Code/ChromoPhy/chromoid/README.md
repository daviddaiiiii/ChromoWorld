# ChromoID

Live-cell chromosome identity retrieval via distance-weighted kNN (`k=5`) in the ChromoLift 3D morphology space.

## Setup

ChromoID reuses the 3D scaler from [`chromolift.pth`](../../../docs/downloads.md#chromoworld-weights) and requires no separate neural checkpoint:

```bash
pip install -r Code/ChromoPhy/chromoid/requirements.txt
```

> [!NOTE]
> `requirements.txt` pins `scikit-learn==1.7.1` for scaler compatibility with `Checkpoint/ChromoPhy/ChromoLift/lifter_final.pth`.

## Usage

### 1. Build a lifted 7D reference gallery

```bash
python Code/ChromoPhy/chromoid/train.py \
  --input-jsonl /path/to/instance_2d_filtered.jsonl \
  --image-feature-dir /path/to/2D_features \
  --output Artifacts/ChromoID/gallery_7d_cache.npz
```

*(Pass `--no-image-condition` to build an unconditioned geometry-only gallery.)*

### 2. Retrieve identities for live-cell 3D instances

```bash
python Code/ChromoPhy/chromoid/infer.py \
  --input /path/to/volume_7d.npz \
  --output results/chromosome_ids.npz
```

### 3. Evaluate on held-out labeled instances

```bash
python Code/ChromoPhy/chromoid/evaluate.py \
  --input /path/to/heldout_volume_7d.npz \
  --output results/id_metrics.json
```

<details>
<summary>Gallery & input schema</summary>

- **Gallery (`Artifacts/ChromoID/gallery_7d_cache.npz`):** Contains `lifted_combined_x [N, 7]` and `lifted_combined_y [N]` (override path with `--gallery`).
- **Query input:** `features [N, 7]` in the same 7-descriptor order as [ChromoLift](../chromolift/README.md); evaluation additionally expects `class_id [N]` in `0..23`.

</details>
