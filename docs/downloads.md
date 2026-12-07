# Model Weights & External Assets

Run all commands from the repository root with a CUDA-enabled PyTorch environment for GPU inference.

## ChromoWorld weights

Download checkpoints from the [Google Drive folder](https://drive.google.com/drive/folders/1B4LLQiesGVCVG3aq-7846YpRV52jHJg3) (requires a signed-in Google account):

| Model | Download | Target Path | Guide |
| :--- | :--- | :--- | :--- |
| **ChromoPix** | [chromopix.pth](https://drive.google.com/file/d/1LApL64GfdYvF2Bwt-9lQ79HCJSaLrCy6/view) | `Checkpoint/ChromoPix/chromopix.pth` | [ChromoPix](../Code/ChromoPix/README.md) |
| **ChromoPose** | [chromopose.pth](https://drive.google.com/file/d/1jWKZ6M9lUZIjxc5bAWG1_7lMc4nFysio/view) | `Checkpoint/ChromoPhy/ChromoPose/last.pth` | [ChromoPose](../Code/ChromoPhy/chromopose/segmentation/README.md) |
| **ChromoLift** | [chromolift.pth](https://drive.google.com/file/d/1yDoa_QtB-FenOwULfTfg01frWOg9FMQ-/view) | `Checkpoint/ChromoPhy/ChromoLift/lifter_final.pth` | [ChromoLift](../Code/ChromoPhy/chromolift/README.md) |

> **ChromoID** has no separate neural checkpoint — it retrieves identities directly from a lifted reference gallery ([setup guide](../Code/ChromoPhy/chromoid/README.md)).

---

## DINOv3 — ChromoPix backbone

Request the **ViT-B/16 LVD-1689M** checkpoint (`dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`) via the [Meta download portal](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) and save it to:

```text
Checkpoint/Outsource/DINOv3/dinov3_vitb16.pth
```

Upstream docs: [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3).

## CPSAM — Cellpose-SAM baseline

Download the [Cellpose-SAM checkpoint](https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam) to `Checkpoint/Outsource/CPSAM/cpsam`.  
Setup: [MouseLand/cellpose](https://github.com/MouseLand/cellpose) · Usage: [3D masks & descriptors](../Code/Analyze/fig5/README.md#3d-masks-and-descriptors).

## FAST-CHIMP — external baseline pipeline

Follow [rstamatov/FAST-CHIMP](https://github.com/rstamatov/FAST-CHIMP) in a dedicated environment with Fiji, using the upstream weights:

| Stage | Upstream Repo | Weight Files | Entry Point |
| :--- | :--- | :--- | :--- |
| Denoising | [CSBDeep](https://github.com/CSBDeep/CSBDeep) | [weights_best.h5](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/denoising%20models/my_model/weights_best.h5) · [config.json](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/denoising%20models/my_model/config.json) | `CARE_denoising.py` |
| Segmentation | [EmbedSeg](https://github.com/juglab/EmbedSeg) | [best_iou_model.pth](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/segmentation%20models/full_model/best_iou_model.pth) | `EMBEDSEG_predict.py` |
| Registration | [VoxelMorph](https://github.com/voxelmorph/voxelmorph) | [model_0.02_adjusted.h5](https://raw.githubusercontent.com/rstamatov/FAST-CHIMP/main/registration%20models/model_0.02_adjusted.h5) | `propagate.py` |

## Chimps — external paired image/mask benchmark

Download paired TZYX images and masks from the [Figshare dataset](https://doi.org/10.6084/m9.figshare.25035905), place each pair under `Dataset/4D/Chimps/{train,test}/<cell>/{raw.tif,mask.tif}`, and generate training targets:

```bash
python Code/ChromoPhy/chromopose/segmentation/preprocess.py \
  --chimp-root Dataset/4D/Chimps \
  --out-root Dataset/4D/ChromoPoseTargets
```

See the [ChromoPose guide](../Code/ChromoPhy/chromopose/segmentation/README.md) for training and evaluation.
