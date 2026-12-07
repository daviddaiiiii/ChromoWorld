# Research Overview

[Repository Home](../README.md) · [Interactive Project Website](https://chromoworld.github.io/)

ChromoWorld resolves chromosome identity across preparation states — bridging fixed-cell cytogenetics (`G-banding` & `FISH`) and living 4D mitosis.

---

## 1. ChromoPix — State-Invariant 24-Class Identification

ChromoPix trains a teacher–student DINOv3 backbone on paired clean and texture-suppressed views, paired with a class-prompted mask decoder. It learns seamlessly from dense G-banding and sparse FISH labels to produce full 24-class virtual m-FISH predictions.

![ChromoPix: sparse FISH clues, human annotations and 24-class predictions](../docs/images/chromopix.png)

<table>
<tr><th>G-Banding (Input / GT / Prediction)</th><th>Rehydrated FISH (Input / GT / Prediction)</th></tr>
<tr>
<td><img src="../Code/Analyze/fig2-3/demo_outputs/Banding_5x3.png" width="440" alt="Five G-banding samples: input, GT, prediction"></td>
<td><img src="../Code/Analyze/fig2-3/demo_outputs/FISH_5x3.png" width="440" alt="Five FISH samples: input, GT, prediction"></td>
</tr>
</table>

> *Note:* FISH ground truth only annotates probed chromosomes (1–2 classes per image); unprobed chromosomes appear neutral gray.

**Explore:** [ChromoPix Model Guide](../Code/ChromoPix/README.md) · [Figures 2–3 Evaluation](../Code/Analyze/fig2-3/README.md)

---

## 2. Morphology Alphabet — Cross-State Shape Invariance

Across dehydrated G-banding and rehydrated FISH (711,541 instances), five physical shape descriptors — **relative size, eccentricity, solidity, circularity, and tortuosity** — organize all 24 chromosome classes into a conserved morphology manifold that survives preparation shifts.

![Chromosome morphology alphabet: Banding and FISH manifolds, physical descriptors and cross-state correspondence](../docs/images/morphology-alphabet.png)

**Explore:** [Figure 4 Morphology & UMAPs](../Code/Analyze/fig4/README.md) · [Interactive Identity Flow](https://chromoworld.github.io/identity-flow/)

---

## 3. ChromoPose — 3D Segmentation & 4D Tracking in Living Cells

ChromoPose separates crowded, curved chromosomes in live-cell 3D volumes using a two-phase distance-guided curved-flow decoder, followed by registration, postprocessing, and temporal tracking across mitosis (`raw → preprocess → affine → segment → post → track`).

![ChromoPose: image preprocessing, instance segmentation comparisons and geometric-flow decoding](../docs/images/chromopose.png)

**Explore:** [ChromoPose Guide](../Code/ChromoPhy/chromopose/segmentation/README.md) · [4D Pipeline](../Code/Analyze/fig5/README.md#4d-chromopose-pipeline) · [Keyframe Demo](../Code/Analyze/fig5/demo_outputs/chromopose/chromopose_keyframes_segmentation_8x5.png)

---

## 4. ChromoLift & ChromoID — Lifting 2D References to Live 3D

**ChromoLift** uses conditional flow matching to lift 2D fixed-cell shape descriptors into 3D live-cell descriptor space. **ChromoID** then matches live-cell 3D instances against the lifted reference atlas to rank candidate chromosome identities within each dividing cell.

![ChromoLift connects morphology spaces and ChromoID retrieves chromosome identities in the live-cell manifold](../docs/images/chromolift-chromoid.png)

**Explore:** [ChromoLift](../Code/ChromoPhy/chromolift/README.md) · [ChromoID](../Code/ChromoPhy/chromoid/README.md) · [Figure 5 Workflows](../Code/Analyze/fig5/README.md)
