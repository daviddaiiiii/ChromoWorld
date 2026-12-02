# Figure 5

Run commands from the repository root. Install
[`Code/Analyze/requirements.txt`](../requirements.txt) for figure analysis and
[`Code/ChromoPhy/chromopose/requirements.txt`](../../ChromoPhy/chromopose/requirements.txt)
for segmentation and movie processing.

## 3D masks and descriptors

Put the [Cellpose-SAM weights](../../../docs/downloads.md#cpsam--cellpose-sam-baseline)
in place and point `--input` at the DAPI TIFFs from the
[3D archive](../../../Dataset/README.md#3d-matched-dapitag-volumes).

```bash
python Code/Analyze/fig5/get-3dmask_TIFF2TIFF.py \
  --input Dataset/3D/dapi --output-dir results/3d/mask --gpu-id 0
python Code/Analyze/fig5/get-3ddescriptor_TIFF2JSON.py \
  --volume Dataset/3D/dapi --mask results/3d/mask \
  --output-jsonl results/3d/features.jsonl --voxel-size-zyx 0.5 0.1 0.1
```

Use the actual Z/Y/X spacing in µm for your TIFFs. Replace the example spacing
above. The descriptor exporter pairs intensity volumes with instance masks.

## 4D ChromoPose pipeline

Put the [ChromoPose checkpoint](../../../docs/downloads.md#chromoworld-weights)
in place and run on a calibrated DAPI TIFF or a flat directory of DAPI movies.
The [4D archive](../../../Dataset/README.md#4d-live-cell-movies-predicted-masks-and-tracks)
includes raw and processed examples.

```bash
python Code/Analyze/fig5/get-4dmask_TIFF2TIFF.py \
  --input /data/movie-DAPI.tif --output-dir results/4d --gpu-ids 0
```

The pipeline preprocesses the DAPI movie, registers it, segments instances,
postprocesses the masks, and tracks them. The segmentation and tracks share the
registered image grid. Use `--auto-crop` for large fields of view or
`--stop-after affine` to check registration before running segmentation.

## Standalone automatic crop

```bash
python Code/ChromoPhy/chromopose/auto_crop.py \
  --input /data/movie-DAPI.tif --output-dir results/crop
```

The crop uses one XYZ box across all time points. Use `--mode registered` to
trim a registered canvas and `--apply-to /data/movie-mask.tif` to apply the
same box to an already aligned mask or Tag stack. For multichannel images,
use `--channel` to select the DAPI channel for crop detection.

## Repair existing tracks

```bash
python Code/ChromoPhy/chromopose/track.py \
  --repair-existing --input /data/mask/chrp3d_post \
  --initial-tracks /data/mask/chrp3d_post_tracked \
  --raw /data/image/raw_pre/tiff --output results/track-repair
```

Use images, masks, and tracks on the same grid. For registered movies, use
the corresponding registered files for all three inputs. Repair uses local
image motion to refine temporal links and preserves the observed foreground.

## Fixed front/back TIFF-to-GIF visualization

```bash
python Code/Analyze/fig5/get-visualize-image_TIFF2GIF.py \
  --input-root /data/4D/image --output-root results/image \
  --folders raw_pre raw_pre_affine
python Code/Analyze/fig5/get-visualize-mask_TIFF2GIF.py \
  --input-root /data/4D/mask --output-root results/mask \
  --folders chrp3d_post_tracked chrp3d_affine_post_tracked
```

The renderers accept calibrated ZYX and TZYX TIFFs. Outputs are six-second
GIFs with fixed front and back views. Use `--projection mip` for image
maximum-intensity projections.

## Redraw saved 3D/MIP/lifted UMAPs

```bash
for space in 3D MIP LiftedMIP Lifted2D; do
  python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
    --embedding-npz "Artifacts/fig5/${space}_umap_embed.npz" --space "$space"
done
```

These plots use [saved coordinates](../../../Artifacts/README.md).
See [ChromoPhy](../../ChromoPhy/README.md) for descriptor lifting and retrieval.
