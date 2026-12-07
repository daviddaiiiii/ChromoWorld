# ChromoPhy

Live-cell 3D/4D chromosome analysis toolkit combining **ChromoPose**, **ChromoLift**, and **ChromoID**.

## Components

| Module | What it does | Guide |
| :--- | :--- | :--- |
| [**ChromoPose**](chromopose/segmentation/README.md) | 3D curved-flow instance segmentation, registration, postprocessing & 4D tracking | [3D segmentation](chromopose/segmentation/README.md) · [4D pipeline](../Analyze/fig5/README.md#4d-chromopose-pipeline) |
| [**ChromoLift**](chromolift/README.md) | Conditional flow matching that lifts 2D shape descriptors into 3D space | [ChromoLift guide](chromolift/README.md) |
| [**ChromoID**](chromoid/README.md) | Distance-weighted kNN retrieval against a lifted 3D reference gallery | [ChromoID guide](chromoid/README.md) |

## Quick Start (3D/4D Segmentation)

Install dependencies and download the [ChromoPose checkpoint](../../docs/downloads.md#chromoworld-weights):

```bash
pip install -r Code/ChromoPhy/chromopose/requirements.txt

# Segment a single 3D/4D calibrated DAPI TIFF
python Code/ChromoPhy/chromopose/segmentation/infer.py \
  --in_path /path/to/movie-DAPI.tif \
  --out_path results/masks \
  --gpu_id 0
```

For the full end-to-end 4D workflow (preprocess → affine registration → segmentation → postprocess → tracking), see the [4D ChromoPose pipeline](../Analyze/fig5/README.md#4d-chromopose-pipeline).  
To trim oversized fields of view before processing, use [`chromopose/auto_crop.py`](../Analyze/fig5/README.md#standalone-automatic-crop).
