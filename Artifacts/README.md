# Bundled UMAP Artifacts

Seven precomputed UMAP embeddings (~39.7 MB total) are bundled in this directory so you can reproduce the paper's morphology manifolds on a CPU in seconds.

| Figure | File | Instances |
| :---: | :--- | ---: |
| Fig. 4 | `fig4/Banding_umap_embed.npz` | 483,738 |
| Fig. 4 | `fig4/FISH_umap_embed.npz` | 227,803 |
| Fig. 4 | `fig4/Combine_umap_embed.npz` | 711,541 |
| Fig. 5 | `fig5/3D_umap_embed.npz` | 97,305 |
| Fig. 5 | `fig5/MIP_umap_embed.npz` | 97,305 |
| Fig. 5 | `fig5/LiftedMIP_umap_embed.npz` | 113,423 |
| Fig. 5 | `fig5/Lifted2D_umap_embed.npz` | 711,541 |

## Quick Render

```bash
python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
  --embedding-npz Artifacts/fig4/Combine_umap_embed.npz

python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
  --embedding-npz Artifacts/fig5/Lifted2D_umap_embed.npz
```

Pass `--max-points 0` to plot every point (defaults to stratified sampling of 100,000 points for speed).

<details>
<summary>Provenance & format notes</summary>

- `fig4/fixed_umap_meta.json` and `fig5/live_umap_meta.json` store the UMAP fitting metadata; keep them alongside the `.npz` files.
- These `.npz` files contain saved 2D UMAP coordinates, class labels, and 5D plotting features. They are for visualization only and do not replace the 7D gallery required by [ChromoID](../Code/ChromoPhy/chromoid/README.md).
- Checksums are tracked in [`SHA256SUMS`](SHA256SUMS).

</details>
