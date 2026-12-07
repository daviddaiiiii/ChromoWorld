<div align="center">

# ChromoWorld

**Cross-state chromosome identification — from fixed-cell G-banding & FISH to living 4D mitosis.**

[![Website](https://img.shields.io/badge/Project-Website-0ea5e9?style=flat-square&logo=googlechrome&logoColor=white)](https://chromoworld.github.io/)
[![Interactive Atlas](https://img.shields.io/badge/Demo-Virtual%20m--FISH-6366f1?style=flat-square)](https://chromoworld.github.io/virtual-fish/)
[![Datasets](https://img.shields.io/badge/Data-2D%20%7C%203D%20%7C%204D-10b981?style=flat-square)](Dataset/README.md)
[![Weights](https://img.shields.io/badge/Checkpoints-Google%20Drive-f59e0b?style=flat-square)](docs/downloads.md)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white)](#quick-start)

</div>

<br />

ChromoWorld bridges **fixed-cell cytogenetics** and **live-cell 4D microscopy**. It learns state-invariant chromosome representations from G-banding and sparse FISH (`ChromoPix`), discovers a conserved cross-state morphology alphabet, and transfers chromosome identity into living dividing cells via 3D instance segmentation (`ChromoPose`), 2D-to-3D flow matching (`ChromoLift`), and within-cell identity retrieval (`ChromoID`).

<div align="center">

| [Fixed-Cell Virtual m-FISH](https://chromoworld.github.io/virtual-fish/) | [Cross-State Morphology Maps](https://chromoworld.github.io/identity-flow/) | [Live-Cell 4D Tracking](https://chromoworld.github.io/live-4d/) |
| :---: | :---: | :---: |
| [![G-banding and FISH](site/public/assets/atlas-preview.webp)](https://chromoworld.github.io/virtual-fish/) | [![Cross-state morphology maps](site/public/assets/shape-preview.webp)](https://chromoworld.github.io/identity-flow/) | [![Tracked chromosomes during mitosis](site/public/assets/tracked-preview.webp)](https://chromoworld.github.io/live-4d/) |

</div>

---

## Architecture at a Glance

| Module | Domain | Role | Guide |
| :--- | :---: | :--- | :--- |
| **ChromoPix** | Fixed 2D | State-invariant 24-class segmentation & virtual m-FISH from G-banding and sparse FISH | [Usage & training](Code/ChromoPix/README.md) |
| **ChromoPose** | Live 3D / 4D | Curved-flow 3D instance segmentation & temporal tracking across mitotic movies | [3D segmentation](Code/ChromoPhy/chromopose/segmentation/README.md) · [4D pipeline](Code/Analyze/fig5/README.md#4d-chromopose-pipeline) |
| **ChromoLift** | 2D → 3D | Conditional flow matching that lifts 2D shape descriptors into 3D live-cell space | [Usage & training](Code/ChromoPhy/chromolift/README.md) |
| **ChromoID** | Live 3D | Prototype retrieval & identity assignment against the lifted 3D reference atlas | [Usage & gallery](Code/ChromoPhy/chromoid/README.md) |

> **Looking for the scientific story?** See the visual [Research Overview](docs/research.md) or explore interactive demos on the [project website](https://chromoworld.github.io/).

---

## Quick Start

```bash
git clone https://github.com/daviddaiiiii/ChromoWorld.git
cd ChromoWorld
python3 -m venv .venv && source .venv/bin/activate
```

### 1. Try immediately on CPU (no downloads required)

Redraw the 711,541-instance fixed-cell morphology manifold directly from the bundled UMAP embedding:

```bash
pip install numpy matplotlib
python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
  --embedding-npz Artifacts/fig4/Combine_umap_embed.npz \
  --output-dir results/umap
```

### 2. Run 2D fixed-cell identification (`ChromoPix`)

Download [`chromopix.pth` and DINOv3 ViT-B/16](docs/downloads.md), then run:

```bash
pip install -r Code/ChromoPix/requirements.txt
python Code/ChromoPix/chromopix/infer.py --gpu_id 0
```

### 3. Segment & track 4D live-cell movies (`ChromoPose`)

Download [`chromopose.pth`](docs/downloads.md), then run the full end-to-end 4D workflow (preprocess → register → segment → postprocess → track):

```bash
pip install -r Code/ChromoPhy/chromopose/requirements.txt
python Code/Analyze/fig5/get-4dmask_TIFF2TIFF.py \
  --input /path/to/movie-DAPI.tif \
  --output-dir results/4d \
  --gpu-ids 0
```

---

## Datasets & Model Weights

### Datasets

| Dataset | Contents | Size | Download |
| :--- | :--- | :---: | :--- |
| **2D Fixed Cells** | 13,680 G-banding & FISH images with polygon labels | 3.61 GB | [2D.zip](https://drive.google.com/file/d/1uiI7PR-H7DH77jsTPzEdkelMbMvmqB6x/view) |
| **3D Live Volumes** | 1,333 matched DAPI and fluorescence Tag volumes | 37.56 GB | [3D.tar.gz](https://drive.google.com/file/d/1EoJxi3dP494kBQNJnXOkgXqhCznqACgo/view) |
| **4D Live Movies** | 55 mitotic movies with masks & temporal tracks | 12.17 GB | [4D.zip](https://drive.google.com/file/d/1183tSn6ZAoZal6WO3oM08LSb6Q3TvG3o/view) |

See [Dataset/README.md](Dataset/README.md) for extraction layout and checksums, and [Artifacts/README.md](Artifacts/README.md) for the bundled UMAP embeddings.

### Pretrained Checkpoints

| Model | Checkpoint | Local Path |
| :--- | :--- | :--- |
| **ChromoPix** | [chromopix.pth](https://drive.google.com/file/d/1LApL64GfdYvF2Bwt-9lQ79HCJSaLrCy6/view) | `Checkpoint/ChromoPix/chromopix.pth` |
| **ChromoPose** | [chromopose.pth](https://drive.google.com/file/d/1jWKZ6M9lUZIjxc5bAWG1_7lMc4nFysio/view) | `Checkpoint/ChromoPhy/ChromoPose/last.pth` |
| **ChromoLift** | [chromolift.pth](https://drive.google.com/file/d/1yDoa_QtB-FenOwULfTfg01frWOg9FMQ-/view) | `Checkpoint/ChromoPhy/ChromoLift/lifter_final.pth` |

All weights and external backbones (DINOv3, Cellpose-SAM, FAST-CHIMP) are documented in [docs/downloads.md](docs/downloads.md).

---

## Repository Structure

```text
ChromoWorld/
├── Code/
│   ├── ChromoPix/        # 2D state-invariant segmentation & virtual m-FISH
│   ├── ChromoPhy/        # Live-cell 3D/4D toolkit (ChromoPose, ChromoLift, ChromoID)
│   └── Analyze/          # Paper figure workflows (Fig. 2–5) & evaluation scripts
├── Artifacts/            # Bundled 2D/3D/lifted UMAP embeddings (NPZ)
├── Checkpoint/           # Target directory for downloaded model weights
├── Dataset/              # Target directory for 2D / 3D / 4D datasets
├── docs/                 # Research overview & download guides
└── site/                 # Source for https://chromoworld.github.io/
```

---

## Documentation & Reproducibility

- **Models**: [ChromoPix](Code/ChromoPix/README.md) · [ChromoPhy](Code/ChromoPhy/README.md) · [ChromoPose](Code/ChromoPhy/chromopose/segmentation/README.md) · [ChromoLift](Code/ChromoPhy/chromolift/README.md) · [ChromoID](Code/ChromoPhy/chromoid/README.md)
- **Figure Workflows**: [Overview](Code/Analyze/README.md) · [Figures 2–3](Code/Analyze/fig2-3/README.md) · [Figure 4](Code/Analyze/fig4/README.md) · [Figure 5](Code/Analyze/fig5/README.md)
- **Research Story**: [Visual Research Overview](docs/research.md)

<a id="research-story"></a>

## Acknowledgements

ChromoWorld builds upon open-source tools from the vision and bioimaging communities, including [DINOv3](https://github.com/facebookresearch/dinov3), [Cellpose](https://github.com/MouseLand/cellpose), and [FAST-CHIMP](https://github.com/rstamatov/FAST-CHIMP).
