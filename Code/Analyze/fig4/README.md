# Figure 4: Fixed-Cell Morphology & UMAPs

Extract 2D physical shape descriptors from G-banding and FISH predictions, run QC filtering, and redraw the published morphology manifolds.

## Redraw Saved UMAPs (CPU, ~10s)

```bash
for space in Banding FISH Combine; do
  python Code/Analyze/fig4/visualize-umap_NPZ2PNG.py \
    --embedding-npz "Artifacts/fig4/${space}_umap_embed.npz" \
    --space "$space"
done
```

Useful flags: `--split gt|pred`, `--highlight-classes 1,5,13,X,Y`, `--max-points 0` (plot all points instead of the default 100k stratified sample), `--output-dir <dir>`.

## Extract & Filter 2D Descriptors

```bash
# Extract morphology & optional texture features from polygon predictions
python Code/Analyze/fig4/get-2ddescriptors_TXT2JSON.py \
  --image-dir Dataset/2D/test/image \
  --label-dir Code/Analyze/results/predictions/ChromoPix \
  --label-role pred --with-texture \
  --output-jsonl Code/Analyze/results/Fig4/raw_features.jsonl

# Filter outliers & normalize features within each cell
python Code/Analyze/fig4/qc-sample_JSON2JSON.py \
  --input-jsonl Code/Analyze/results/Fig4/raw_features.jsonl \
  --output-jsonl Code/Analyze/results/Fig4/features_qc.jsonl \
  --min-instances-per-image 20 --max-instances-per-image 60
```

*(Pass `--output-csv` to also export tabular CSV summaries.)*
