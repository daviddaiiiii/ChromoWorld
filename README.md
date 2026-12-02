# ChromoWorld

ChromoWorld identifies chromosomes in fixed-cell images and uses their shapes to
infer the identities of chromosomes tracked through live-cell division.

[Project website](https://chromoworld.github.io/) · [Quick start](#quick-start) · [Data and weights](#data-and-weights) · [Figure workflows](Code/Analyze/README.md)

| [Fixed-cell atlas](https://chromoworld.github.io/virtual-fish/) | [Morphology maps](https://chromoworld.github.io/identity-flow/) | [Live-cell movies](https://chromoworld.github.io/live-4d/) |
| --- | --- | --- |
| [![G-banding and FISH](site/public/assets/atlas-preview.webp)](https://chromoworld.github.io/virtual-fish/) | [![Cross-state morphology maps](site/public/assets/shape-preview.webp)](https://chromoworld.github.io/identity-flow/) | [![Tracked chromosomes during mitosis](site/public/assets/tracked-preview.webp)](https://chromoworld.github.io/live-4d/) |

## Quick start

Redraw the G-banding and FISH morphology map on a CPU. The saved embedding comes with the repository.

```bash
git clone https://github.com/daviddaiiiii/ChromoWorld.git
cd ChromoWorld
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
  --embedding-npz Artifacts/fig4/Combine_umap_embed.npz --output-dir results/umap
```

## Models

ChromoPhy combines ChromoPose, ChromoLift and ChromoID for live-cell analysis.

| Component | What it does | Usage |
| --- | --- | --- |
| **ChromoPix** | Segments and identifies chromosomes in G-banding and FISH images | [2D inference and training](Code/ChromoPix/README.md) |
| **ChromoPose** | Segments chromosome instances in live-cell volumes | [3D inference](Code/ChromoPhy/chromopose/segmentation/README.md) · [4D tracking](Code/Analyze/fig5/README.md#4d-chromopose-pipeline) |
| **ChromoLift** | Predicts 3D morphology descriptors from 2D measurements | [Inference and training](Code/ChromoPhy/chromolift/README.md) |
| **ChromoID** | Ranks candidate identities using a labeled 3D reference gallery | [Gallery and retrieval](Code/ChromoPhy/chromoid/README.md) |

## Data and weights

| Dataset | Contents | Download |
| --- | --- | --- |
| **2D** | 13,680 fixed-cell images with polygon annotations | [ZIP · 3.61 GB](https://drive.google.com/file/d/1uiI7PR-H7DH77jsTPzEdkelMbMvmqB6x/view) |
| **3D** | 1,333 matched DAPI and Tag volumes | [TAR.GZ · 37.56 GB](https://drive.google.com/file/d/1EoJxi3dP494kBQNJnXOkgXqhCznqACgo/view) |
| **4D** | 55 live-cell movies with predicted masks and tracks | [ZIP · 12.17 GB](https://drive.google.com/file/d/1183tSn6ZAoZal6WO3oM08LSb6Q3TvG3o/view) |

[Dataset layout and checksums](Dataset/README.md) · [Model weights and setup](docs/downloads.md) · [Saved UMAP embeddings](Artifacts/README.md)

<a id="research-story"></a>

[Research overview](docs/research.md)
