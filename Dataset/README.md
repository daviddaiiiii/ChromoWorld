# Datasets

The archives below can be downloaded without a Google account. Run extraction
commands from the repository root.

## 2D: chromosome images and polygon annotations

[Download 2D.zip · 3.61 GB](https://drive.google.com/file/d/1uiI7PR-H7DH77jsTPzEdkelMbMvmqB6x/view)

```bash
unzip /path/to/2D.zip -d Dataset
```

```text
Dataset/2D/
├── train/
│   ├── image/              10,735 PNGs
│   └── label/{Banding,FISH}/
└── test/
    ├── image/               2,945 PNGs
    └── label/{Banding,FISH}/
```

Match images and TXT annotations by basename across the two label folders.
Each annotation line contains a class index and normalized polygon coordinates.
See the [ChromoPix guide](../Code/ChromoPix/README.md).

## 3D: matched DAPI/Tag volumes

[Download 3D.tar.gz · 37.56 GB](https://drive.google.com/file/d/1EoJxi3dP494kBQNJnXOkgXqhCznqACgo/view)

```bash
mkdir -p Dataset/3D
tar -xzf /path/to/3D.tar.gz -C Dataset/3D
```

```text
Dataset/3D/
├── dapi/   1,333 TIFF volumes
└── tag/    1,333 matched fluorescence volumes
```

Pair by basename. Tag TIFFs contain fluorescence intensities.
See [3D masks and descriptors](../Code/Analyze/fig5/README.md#3d-masks-and-descriptors).

## 4D: live-cell movies, predicted masks and tracks

[Download 4D.zip · 12.17 GB](https://drive.google.com/file/d/1183tSn6ZAoZal6WO3oM08LSb6Q3TvG3o/view)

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

The 55 movies are grouped under `chr3`, `chr18`, `others`, and `patients`.
Image folders contain DAPI TIFFs, available Tag TIFFs, and GIF previews. Mask
folders contain instance TIFFs and previews. Use the TIFF axes and voxel
calibration for quantitative analysis. Track IDs link instances over time
within a movie. The masks and tracks are model outputs.

The Fig. 5 live movie (`fig5` in the website) is `mcf5_60x_2_0002_561`.
Earlier archive paths use the legacy stem `rpe1_60x_2_0002_561` for the same movie.

SHA-256 for `4D.zip`

```text
efa75b0764b4b111d447f00b7a786cac09c96a7500d9f418d3b65e3a384570eb  4D.zip
```

[4D processing guide](../Code/Analyze/fig5/README.md#4d-chromopose-pipeline) ·
[External Chimps training data](../docs/downloads.md#chimps--external-paired-imagemask-benchmark)
