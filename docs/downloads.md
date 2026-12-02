# Model weights

Run project commands from the repository root. Use a CUDA-compatible PyTorch
build for GPU inference and install the requirements for the model you use.

## ChromoWorld weights

[Drive folder](https://drive.google.com/drive/folders/1B4LLQiesGVCVG3aq-7846YpRV52jHJg3).
Use a Google account with access to download the checkpoints.

| Download | Local path | Usage |
| --- | --- | --- |
| [chromopix.pth](https://drive.google.com/file/d/1LApL64GfdYvF2Bwt-9lQ79HCJSaLrCy6/view) | `Checkpoint/ChromoPix/chromopix.pth` | [ChromoPix](../Code/ChromoPix/README.md) |
| [chromopose.pth](https://drive.google.com/file/d/1jWKZ6M9lUZIjxc5bAWG1_7lMc4nFysio/view) | `Checkpoint/ChromoPhy/ChromoPose/last.pth` | [ChromoPose](../Code/ChromoPhy/chromopose/segmentation/README.md) |
| [chromolift.pth](https://drive.google.com/file/d/1yDoa_QtB-FenOwULfTfg01frWOg9FMQ-/view) | `Checkpoint/ChromoPhy/ChromoLift/lifter_final.pth` | [ChromoLift](../Code/ChromoPhy/chromolift/README.md) |

[ChromoID](../Code/ChromoPhy/chromoid/README.md) builds its own labeled reference gallery.

## DINOv3 — ChromoPix backbone

Use the [Meta download form](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/)
to obtain the native **ViT-B/16 LVD-1689M** PyTorch checkpoint
(`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`). Save it as
`Checkpoint/Outsource/DINOv3/dinov3_vitb16.pth`. ChromoPix loads it alongside
its own checkpoint. [DINOv3 documentation](https://github.com/facebookresearch/dinov3)

## CPSAM — Cellpose-SAM baseline

Download the [original cpsam checkpoint](https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam)
to `Checkpoint/Outsource/CPSAM/cpsam`. Follow the [Cellpose setup guide](https://github.com/MouseLand/cellpose)
and use the [3D TIFF example](../Code/Analyze/fig5/README.md#3d-masks-and-descriptors).

## FAST-CHIMP — external baseline pipeline

Follow the [FAST-CHIMP setup and workflow](https://github.com/rstamatov/FAST-CHIMP)
in a separate environment with Fiji. Use the authors’ weights in their original
paths, with the sampling and frame intervals specified upstream.

| Model | Authors’ files | Entry point in FAST-CHIMP |
| --- | --- | --- |
| [CARE](https://github.com/CSBDeep/CSBDeep) | [Weights](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/denoising%20models/my_model/weights_best.h5) · [Config](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/denoising%20models/my_model/config.json) | `CARE_denoising.py` |
| [EmbedSeg](https://github.com/juglab/EmbedSeg) | [Weights](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/segmentation%20models/full_model/best_iou_model.pth) | `EMBEDSEG_predict.py` |
| [VoxelMorph](https://github.com/voxelmorph/voxelmorph) | [TensorFlow weights](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/registration%20models/model_0.02_adjusted.h5) | `propagate.py` after upstream registration |

## Chimps — external paired image/mask benchmark

Download paired images and masks from the [authors’ Figshare record](https://doi.org/10.6084/m9.figshare.25035905).
Put each aligned TZYX pair in `Dataset/4D/Chimps/{train,test}/<cell>/` as
`raw.tif` and `mask.tif`. Then prepare ChromoPose training targets:

```bash
python Code/ChromoPhy/chromopose/segmentation/preprocess.py \
  --chimp-root Dataset/4D/Chimps --out-root Dataset/4D/ChromoPoseTargets
```

[ChromoPose training guide](../Code/ChromoPhy/chromopose/segmentation/README.md)
