# Figure 5: Live-Cell 3D / 4D Pipeline

End-to-end 3D/4D chromosome segmentation, temporal tracking, descriptor extraction, GIF visualization, and 3D/lifted UMAP plotting.

```bash
pip install -r Code/Analyze/requirements.txt
pip install -r Code/ChromoPhy/chromopose/requirements.txt
```

## 4D ChromoPose pipeline

Download [`chromopose.pth`](../../../docs/downloads.md#chromoworld-weights) and run the full 6-stage pipeline (**preprocess → affine registration → 3D segmentation → postprocess → 4D tracking**) on a calibrated DAPI TIFF or folder of movies:

```bash
python Code/Analyze/fig5/get-4dmask_TIFF2TIFF.py \
  --input /path/to/movie-DAPI.tif \
  --output-dir results/4d \
  --gpu-ids 0
```

- Add `--auto-crop` to trim oversized fields of view automatically.
- Add `--stop-after affine` to inspect registration before segmentation.

## 3D masks and descriptors

Run the Cellpose-SAM 3D baseline ([weights](../../../docs/downloads.md#cpsam--cellpose-sam-baseline)) on [`Dataset/3D`](../../../Dataset/README.md#3d-matched-dapitag-volumes) and extract 3D physical descriptors (replace `--voxel-size-zyx` with your TIFF's actual Z/Y/X spacing in µm):

```bash
python Code/Analyze/fig5/get-3dmask_TIFF2TIFF.py \
  --input Dataset/3D/dapi --output-dir results/3d/mask --gpu-id 0

python Code/Analyze/fig5/get-3ddescriptor_TIFF2JSON.py \
  --volume Dataset/3D/dapi --mask results/3d/mask \
  --output-jsonl results/3d/features.jsonl \
  --voxel-size-zyx 0.5 0.1 0.1
```

## Standalone automatic crop

Trim a 4D movie (and optionally matching mask/Tag stacks) with a single shared all-time XYZ bounding box:

```bash
python Code/ChromoPhy/chromopose/auto_crop.py \
  --input /path/to/movie-DAPI.tif \
  --output-dir results/crop
```

*(Optional flags: `--mode registered`, `--apply-to /path/to/movie-mask.tif`, `--channel <idx>`.)*

## Repair existing tracks

Refine temporal links using raw image motion on grid-aligned images, masks, and initial tracks:

```bash
python Code/ChromoPhy/chromopose/track.py \
  --repair-existing \
  --input /path/to/mask/chrp3d_post \
  --initial-tracks /path/to/mask/chrp3d_post_tracked \
  --raw /path/to/image/raw_pre/tiff \
  --output results/track-repair
```

## 3D / 4D GIF Visualization

Render fixed front/back 6-second rotation GIFs from calibrated `ZYX` / `TZYX` TIFFs:

```bash
python Code/Analyze/fig5/get-visualize-image_TIFF2GIF.py \
  --input-root /path/to/4D/image --output-root results/image \
  --folders raw_pre raw_pre_affine

python Code/Analyze/fig5/get-visualize-mask_TIFF2GIF.py \
  --input-root /path/to/4D/mask --output-root results/mask \
  --folders chrp3d_post_tracked chrp3d_affine_post_tracked
```

## Redraw Saved 3D & Lifted UMAPs (CPU)

```bash
for space in 3D MIP LiftedMIP Lifted2D; do
  python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
    --embedding-npz "Artifacts/fig5/${space}_umap_embed.npz" \
    --space "$space"
done
```
