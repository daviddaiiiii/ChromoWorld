# Datasets

All three archives can be downloaded directly without a Google account. Extract them from the repository root.

| Dataset | Contents | Size | Download |
| :--- | :--- | :---: | :--- |
| **2D** | 13,680 G-banding & FISH images + polygon labels | 3.61 GB | [2D.zip](https://drive.google.com/file/d/1uiI7PR-H7DH77jsTPzEdkelMbMvmqB6x/view) |
| **3D** | 1,333 matched DAPI & fluorescence Tag volumes | 37.56 GB | [3D.tar.gz](https://drive.google.com/file/d/1EoJxi3dP494kBQNJnXOkgXqhCznqACgo/view) |
| **4D** | 55 live-cell mitotic movies, predicted masks & tracks | 12.17 GB | [4D.zip](https://drive.google.com/file/d/1183tSn6ZAoZal6WO3oM08LSb6Q3TvG3o/view) |

---

## 2D: chromosome images and polygon annotations

```bash
unzip /path/to/2D.zip -d Dataset
```

```text
Dataset/2D/
├── train/
│   ├── image/              # 10,735 PNGs
│   └── label/{Banding,FISH}/
└── test/
    ├── image/              # 2,945 PNGs
    └── label/{Banding,FISH}/
```

Images and `.txt` polygon labels pair by basename (each row: `class_id x1 y1 x2 y2 ...`, normalized).  
**Next:** [ChromoPix guide](../Code/ChromoPix/README.md)

---

## 3D: matched DAPI/Tag volumes

```bash
mkdir -p Dataset/3D
tar -xzf /path/to/3D.tar.gz -C Dataset/3D
```

```text
Dataset/3D/
├── dapi/   # 1,333 calibrated TIFF volumes
└── tag/    # 1,333 matched fluorescence volumes (paired by basename)
```

**Next:** [3D masks and descriptors](../Code/Analyze/fig5/README.md#3d-masks-and-descriptors)

---

## 4D: live-cell movies, predicted masks and tracks

```bash
unzip /path/to/4D.zip -d Dataset
```

```text
Dataset/4D/
├── image/{raw,raw_pre,raw_pre_affine}/
├── mask/{chimp,cpsam,chrp3d,chrp3d_post,chrp3d_affine_post,
│         chrp3d_post_tracked,chrp3d_affine_post_tracked}/
└── mp4/
```

The 55 movies are organized into `chr3`, `chr18`, `others`, and `patients`, including calibrated DAPI/Tag TIFFs, GIF previews, and model-predicted instance masks/tracks.

<details>
<summary>Checksums & archive notes</summary>

- **Fig. 5 live movie:** `mcf5_60x_2_0002_561` (older archive paths may reference its legacy stem `rpe1_60x_2_0002_561`).
- **SHA-256 (`4D.zip`):**
  ```text
  e37c4528a9823fca432f20743498d75ee5915dbc5d14186be0ab6bcb94d80eee  4D.zip
  ```

</details>

**Next:** [4D processing guide](../Code/Analyze/fig5/README.md#4d-chromopose-pipeline) · [External Chimps benchmark](../docs/downloads.md#chimps--external-paired-imagemask-benchmark)
