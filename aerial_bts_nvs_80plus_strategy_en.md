# Deep Research Report: Practical Path to 80+ for the Aerial BTS NVS Pipeline

**Project context:** Aerial BTS Novel View Synthesis competition  
**Input audit:** `breakthrough_audit_report.md`  
**Current reported leaderboard score:** ~55  
**Target score:** 80+  
**Report date:** 2026-07-09

---

## Executive Summary

Based on the uploaded audit report, the current problem is not a conventional 2D computer vision pipeline such as classification, detection, or segmentation. It is a **large-scale aerial novel view synthesis (NVS)** problem built around **3D Gaussian Splatting / Nerfstudio Splatfacto**. The current leaderboard score is approximately **55**, while the target is **80+**.

The strongest evidence in the audit does **not** support immediately rebuilding the whole pipeline or jumping straight to a different architecture. The largest near-term opportunity is likely in a small number of high-impact pipeline choices:

1. **Masking is probably hurting generalization.**
2. **Four private scenes were submitted with masked `splitfix-30k` runs and were never tested with `nomask`.**
3. **Full-resolution or no-downscale training has not been fully exploited.**
4. **There is no systematic color or appearance correction stage.**
5. **Hard novel-view support is not yet implemented in a controlled way.**

The most evidence-based path is therefore:

> **Keep the current branch, run `nomask` on all untested scenes, validate full-resolution/no-downscale training on weak scenes, add appearance/background modeling, then evaluate anti-aliasing and hard-view support.**

The audit already shows that `nomask` can provide large heldout gains on some scenes. On the public scene, `nomask-30k` beats masked alternatives by a large margin. The A5000 experiment also failed its gate under an unfair comparison because it was still masked. This means the current pipeline may still have a meaningful amount of “easy” score left before expensive architectural changes are needed.

However, reaching **80+** is unlikely from a single change. The realistic path is a stacked improvement:

```text
55
→ 60–65 from full nomask coverage if the mask hypothesis holds
→ 65–70 from full-resolution/no-downscale and scene-adaptive training
→ 70–75 from color/appearance/background modeling
→ 75–80+ from anti-aliasing, hard-view support, and scene-wise rescue branches
```

This is conditional. The most important falsification test is:

> If `nomask` does **not** improve `hcm0249` by at least ~1 dB heldout PSNR over `splitfix-30k`, then the bottleneck is probably not primarily masking and the 80+ path becomes harder.

---

## 1. Current Pipeline Diagnosis

The audit indicates that the pipeline is already operational end to end:

```text
COLMAP / camera export
→ Splatfacto training
→ render-eval
→ phase3 finalize
→ submission package
```

The best branch is reported as:

```text
exp/public-config-sweep
```

The strongest current submission profile is:

```text
phase2-aa-nomask-30k-public-v1
```

The current strengths are:

- The pipeline runs end to end.
- Camera convention has been audited; `flip_yz` consistently wins.
- `splitfix` repaired a major evaluation/split issue.
- `aa-no-mask` already exists and does not require a new implementation.
- Private submission packaging is already automated.

The current weaknesses are more important:

- Four private scenes were submitted with masked `splitfix-30k` and were **never tested with nomask**.
- All scenes use a fixed 30k iteration budget.
- A5000/no-downscale training has not been evaluated with the correct `nomask` baseline.
- Color correction and appearance modeling have not been tested.
- No robust hard-view mining or synthetic support exists.
- Bilateral appearance experiments were unstable or harmful in earlier attempts.

This means the pipeline is not yet architecture-limited. It is more likely **configuration- and data-modeling-limited**.

---

## 2. Bottleneck Assessment

### 2.1 Most Likely Primary Bottleneck: Masking

The audit shows a strong signal that masks may be actively harming heldout performance.

Examples from the audit:

| Scene / Setting | Masked Result | Nomask Result | Interpretation |
|---|---:|---:|---|
| Public scene heldout | ~23.1 PSNR | ~27.8–27.9 PSNR | Very large gain from nomask |
| Public target | ~20.95 PSNR | ~21.35 PSNR | Nomask also improves target |
| hni0131 | 27.129 | 27.424 | Smaller but positive gain |
| hcm0249 | 23.761 | Not tested | Highest-priority test |
| hni0366 | 27.779 | Not tested | Must test |
| hni0437 | 27.171 | Not tested | Must test |
| hcm1439 | 27.265 | Not tested | Must test |

The most plausible explanation is:

> In aerial scenes, sky/background regions are not useless. They help the Gaussian field learn coherent view-dependent color, exposure, haze, and boundary behavior. Hard masks may remove too much context or create undefined regions near sky/building boundaries, which then harms novel-view generalization.

For normal object-centric reconstruction, masks often help. For aerial BTS scenes, especially with large sky/background fractions and wide novel-view shifts, hard masks can become destructive.

### 2.2 Secondary Bottleneck: Full-Resolution Detail

The audit suggests that the A5000/no-downscale run had potential but was evaluated unfairly because it still used masks. The current local pipeline uses downscaling early in training, which may reduce fine-detail densification in aerial scenes.

This matters because aerial views often contain:

- thin poles,
- antennas,
- rooftops,
- cables,
- high-frequency edges,
- repetitive building textures,
- far-field structures.

A full-resolution or no-downscale profile may produce more Gaussians and better fine structure, especially when combined with `nomask`.

### 2.3 Tertiary Bottleneck: Appearance / Color Gap

The audit reports that target LPIPS proxy is roughly twice as bad as heldout LPIPS proxy. This suggests that the model is not only losing geometry; it is also failing photometrically at truly novel views.

Likely causes:

- exposure mismatch,
- haze and sky color changes,
- white balance drift,
- camera auto-exposure,
- view-dependent background color,
- masked or under-modeled sky/background,
- aliasing at novel scales,
- no per-image appearance embedding.

This is exactly the class of problem addressed by appearance-aware methods such as NeRF-W-style modeling and Splatfacto-W-style Gaussian appearance modeling.

### 2.4 Less Likely Bottleneck: Camera Convention

The audit says camera convention is stable and `flip_yz` always wins. That does not prove there is no small pose error, but it makes a catastrophic camera bug unlikely.

Camera refinement is still worth testing later, but it should not be the first priority.

### 2.5 Less Likely Bottleneck: Iteration Count Alone

The audit shows weak gains from 30k to 50k in some public experiments. This suggests that simply increasing iterations is not the main lever. It may still help weak scenes, but only after the masking and resolution choices are fixed.

---

## 3. Is 80+ Realistic?

The answer is:

> **Yes, conditionally. There is a credible path to 80+, but not from a single change and not without strict ablation gates.**

The current score of ~55 is not necessarily a ceiling because:

- Public target PSNR is only ~21.3 dB, leaving substantial headroom.
- Internal heldout PSNR can reach ~27 dB, showing that the model can fit near-train views well.
- The gap between heldout and target suggests a generalization/appearance problem, not a total failure.
- Four private scenes still lack the strongest known configuration (`nomask`).
- A5000/no-downscale has not been tested under the correct mask setting.

A realistic staged estimate:

| Stage | Expected Score Range | Confidence | Notes |
|---|---:|---:|---|
| Current submission | ~55 | Known | From audit |
| Full `nomask` sweep | 60–65 | Medium-high | Depends on four untested scenes |
| Full-res / no-downscale on weak scenes | 65–70 | Medium | Needs A5000 or strong GPU |
| Color / appearance correction | 70–75 | Medium | Needs public-scene validation |
| Anti-aliasing + hard-view support | 75–80+ | Medium-low | Higher engineering effort |
| Scene-specific rescue branches | 80+ | Conditional | Needed if some scenes remain weak |

The key point is that 80+ is plausible only if the pipeline becomes **scene-adaptive**. A single global config for all scenes is unlikely to be enough.

---

## 4. Highest-ROI Roadmap

### Priority 1 — Run `nomask` on all untested private scenes

This is the highest-ROI step.

Untested scenes:

```text
hcm0249
hni0366
hni0437
hcm1439
```

Start with the weakest submitted scene:

```bash
OUTPUT_TAG="phase2-aa-nomask-30k-v2" \
PIPELINE_NAME="phase2_real" \
PHASE2_PROFILE="aa-no-mask" \
MAX_ITERS=30000 \
SAFE_PROFILE="4060-laptop" \
bash scripts/run_round1_private.sh HCM0249
```

Gate:

```text
GO if heldout PSNR > 25.0
GO if delta over splitfix-30k is >= +1.0 dB
STOP or investigate if delta < 0.0 dB
```

If `hcm0249` passes, run:

```bash
for SCENE in HNI0366 HNI0437 HCM1439; do
  OUTPUT_TAG="phase2-aa-nomask-30k-v2" \
  PIPELINE_NAME="phase2_real" \
  PHASE2_PROFILE="aa-no-mask" \
  MAX_ITERS=30000 \
  SAFE_PROFILE="4060-laptop" \
  bash scripts/run_round1_private.sh $SCENE
done
```

### Priority 2 — Build a photometric audit notebook

Before changing color processing, measure the problem.

For public scene `hcm0031`, compare:

```text
GT target images
vs
best target renders
vs
training image distribution
vs
heldout render distribution
```

Measure:

- RGB mean and standard deviation,
- per-channel gain/bias,
- Lab color drift,
- saturation distribution,
- histogram distance,
- sky-only and foreground-only statistics,
- gamma/brightness mismatch,
- LPIPS/SSIM/PSNR before and after correction.

The first script should not modify training. It should only diagnose whether a systematic color gap exists.

### Priority 3 — Test simple post-render color transforms

Start with low-risk post-processing on public target renders:

1. global RGB affine transform,
2. per-channel gain/bias,
3. gamma correction,
4. white balance,
5. histogram matching,
6. CLAHE only if local contrast is clearly weak.

Recommended validation:

```text
Fit transform on public validation/heldout.
Apply to public target.
Check PSNR, SSIM, LPIPS.
Reject transforms that improve one metric but visibly damage sky/building boundaries.
```

Do **not** blindly apply aggressive enhancement to hidden scenes. Public overfitting is a serious risk.

### Priority 4 — Test full-resolution / no-downscale with `nomask`

The correct A5000 test is not the previous masked gate. It should be:

```text
A5000 + nomask + no-downscale + 30k
vs
local nomask + downscale + 30k
```

Suggested scene:

```text
hni0131 or hcm0249
```

Gate:

```text
GO if A5000 nomask beats local nomask by >= +0.3 dB heldout
STRONG GO if it improves target/public metrics or hard-view subset
```

### Priority 5 — Add appearance/background modeling

If color gap remains after simple post-processing, add model-level appearance correction.

Best direction:

```text
Splatfacto-W-style appearance embeddings
+ background modeling
+ optional transient handling
```

This is more principled than histogram matching because it models per-image appearance variation during training rather than forcing a fixed post-hoc correction.

### Priority 6 — Anti-aliasing and hard-view support

For difficult novel views, test:

- Mip-Splatting or Mip-Splatting-like anti-aliasing,
- full-resolution densification,
- hard-view mining,
- confidence-gated synthetic support views,
- scene-wise config selection.

This is the likely layer that pushes a 70–75 solution into 80+ territory.

---

## 5. Color and Appearance Strategy

Color processing should not be treated as “image enhancement.” It should be treated as **photometric consistency control**.

### 5.1 Recommended Color Methods

| Method | Use Case | Risk | Recommended First Parameters |
|---|---|---|---|
| RGB gain/bias | Systematic brightness or channel drift | Low | Fit on public validation |
| Gamma correction | Renders globally too dark/bright | Low | gamma 0.90–1.10 |
| Gray-world white balance | Mild color cast | Low-medium | saturation threshold 0.8–0.98 |
| Simple white balance | Channel stretch mismatch | Medium | clip 0.2–1.0% |
| Histogram matching | Large distribution mismatch | Medium-high | scene-level median reference |
| CLAHE | Low local contrast or haze | Medium-high | weak clip limit only |
| Retinex | Severe illumination inconsistency | High | only after diagnostics |
| Bilateral grid | Complex appearance variation | High | retry only with careful config |

### 5.2 Best Practical Order

Use this order:

```text
1. Diagnose color gap.
2. Test global affine RGB correction.
3. Test gamma correction.
4. Test white balance.
5. Test histogram matching.
6. Only then test CLAHE / Retinex / bilateral grid.
7. If simple transforms are unstable, move to appearance embeddings.
```

### 5.3 RGB Affine Correction

A simple but useful model:

```text
render_corrected = render * scale + bias
```

Fit `scale` and `bias` per scene or per channel using public validation data.

Advantages:

- cheap,
- easy to validate,
- low engineering cost,
- less destructive than histogram matching.

Risk:

- may overfit public target if fit directly on target GT.

### 5.4 Histogram Matching

Histogram matching can help if the render distribution is consistently shifted from GT. But it is risky because it may:

- distort sky gradients,
- damage thin structures,
- overfit public scene appearance,
- improve PSNR while worsening perceptual quality.

Use it only if:

```text
mean/std correction is not enough
and
histogram distance is clearly systematic
and
the correction improves multiple metrics
```

### 5.5 Appearance Embeddings

A stronger long-term fix is per-image appearance modeling:

```text
image_id → appearance embedding → color/background correction
```

This helps with:

- exposure changes,
- weather/haze variation,
- sky color differences,
- camera auto-white-balance,
- transient background effects.

For this project, Splatfacto-W-style modeling is more relevant than generic color augmentation because it is designed for unconstrained photo collections and Gaussian Splatting.

---

## 6. Rendering Support for Hard Novel Views

The current gap between heldout and target suggests that target views are not just heldout camera views; they are harder novel poses.

A hard-view strategy should include:

### 6.1 Hard-View Mining

For every validation or target-like camera, compute:

- angular distance to nearest train view,
- translation distance to nearest train view,
- sky/background ratio,
- LPIPS error,
- SSIM error,
- edge/structure error,
- depth uncertainty,
- opacity/density holes,
- floater score.

Then define a hard-view subset:

```text
hard_view_score =
  w1 * pose_distance
+ w2 * LPIPS
+ w3 * sky_boundary_ratio
+ w4 * low_opacity_hole_score
+ w5 * high_frequency_error
```

Evaluate every new experiment on:

```text
all heldout views
hard-view subset
easy-view subset
public target
```

This prevents optimizing easy views while failing the actual leaderboard views.

### 6.2 Synthetic View Support

A practical approach:

1. Train a clean baseline.
2. Identify hard target-like camera regions.
3. Generate small perturbations around hard poses.
4. Render synthetic views from the current best model.
5. Filter synthetic views with confidence gates.
6. Re-train or fine-tune using low-weight synthetic supervision.

Important safeguards:

```text
Synthetic loss weight < real image loss weight
Reject views with floaters or severe holes
Reject views with unstable sky/building boundaries
Never let synthetic views dominate real supervision
```

This is not guaranteed to help, but it is a practical hard-view rescue strategy.

### 6.3 Anti-Aliasing

Mip-Splatting is highly relevant because aerial scenes often suffer from scale mismatch:

- far-field texture,
- high-frequency roof patterns,
- thin towers/cables,
- large camera distance changes,
- zoom and focal-length differences.

Anti-aliasing should be tested before complicated synthetic training if public target renders show jaggies, shimmer, or far-field texture collapse.

### 6.4 Sky / Background Modeling

For aerial scenes, sky/background should not be discarded too aggressively. Recommended options:

- no hard mask,
- soft mask weighting,
- separate background model,
- sky color model,
- appearance-conditioned background,
- semantic mask only for known transient occluders, not the entire sky.

If masks are used again, use them as **loss weights**, not as binary deletion.

---

## 7. SOTA Methods Worth Applying

### 7.1 3D Gaussian Splatting

The current base is already strong. The original 3DGS method introduced anisotropic Gaussian primitives, interleaved optimization/density control, and fast visibility-aware rasterization.

Use it as the baseline. Do not abandon it prematurely.

### 7.2 Mip-Splatting

**Best for:** aliasing, scale changes, far-field aerial textures.

Why it matters:

- Standard 3DGS can alias when the camera sampling rate changes.
- Aerial NVS has many far/near scale differences.
- Public/hidden target views may differ substantially from train views.

Priority:

```text
High after nomask and full-res baseline are fixed.
```

### 7.3 Splatfacto-W

**Best for:** appearance inconsistency, unconstrained images, sky/background drift.

Why it matters:

- Audit shows appearance gap.
- Aerial scenes often have exposure, haze, and sky variation.
- Per-image appearance embeddings are more robust than fixed histogram matching.

Priority:

```text
Very high if color audit confirms photometric mismatch.
```

### 7.4 2D Gaussian Splatting

**Best for:** geometry consistency, surfaces, floaters, depth/normal regularization.

Why it matters:

- Some scenes may fail because 3D Gaussians create volumetric floaters.
- 2DGS can better align with surfaces.

Priority:

```text
Use as a rescue branch, not first-line replacement.
```

### 7.5 Hierarchical 3DGS

**Best for:** very large scenes and memory constraints.

Why it matters:

- Aerial scenes can be large and sparse.
- Chunking and level-of-detail can help.

Priority:

```text
Medium. Useful if scene scale is the real bottleneck.
```

### 7.6 MCMC-3DGS / AbsGS-like Densification Improvements

**Best for:** densification quality and robustness.

Why it matters:

- Hard aerial scenes may need better Gaussian placement.
- Weak initialization can create holes or floaters.

Priority:

```text
Medium. Try after simpler no-downscale and anti-alias experiments.
```

### 7.7 gsplat

**Best for:** faster experimentation and lower memory.

Why it matters:

- It may not directly improve score, but faster ablation cycles can improve final score.
- If it reduces memory pressure, it enables full-resolution experiments.

Priority:

```text
High as infrastructure if integration cost is reasonable.
```

---

## 8. Recommended Ablation Plan

### A0 — Reproduce Current Baseline

Goal:

```text
Verify that current metrics match the audit.
```

Must log:

- scene name,
- tag,
- profile,
- seed,
- train frames,
- validation frames,
- mask usage,
- iterations,
- downscale settings,
- PSNR,
- SSIM,
- LPIPS/proxy,
- runtime,
- GPU memory.

Gate:

```text
Stop if reproduced metrics differ materially from audit.
```

### A1 — Nomask Sweep

Goal:

```text
Validate the strongest hypothesis.
```

Scenes:

```text
hcm0249
hni0366
hni0437
hcm1439
```

Gate:

```text
Go if hcm0249 improves by >= +1.0 dB heldout.
```

### A2 — No-Downscale / Full-Resolution

Goal:

```text
Measure whether full-res densification improves weak scenes.
```

Compare:

```text
local nomask-30k
vs
A5000 nomask-no-downscale-30k
```

Gate:

```text
Go if gain >= +0.3 dB or hard-view subset improves.
```

### A3 — Color Post-Processing

Goal:

```text
Check if appearance gap can be cheaply reduced.
```

Test:

- RGB affine,
- gamma,
- white balance,
- histogram matching,
- weak CLAHE.

Gate:

```text
Keep only transforms that improve at least two metrics and do not damage visual quality.
```

### A4 — Appearance Embedding / Background Model

Goal:

```text
Solve photometric variation at model level.
```

Gate:

```text
Go if LPIPS improves on target-like/public views without PSNR collapse.
```

### A5 — Anti-Alias Branch

Goal:

```text
Improve scale-changed novel views.
```

Test:

- Mip-Splatting,
- anti-aliased rasterization settings,
- multi-scale evaluation.

Gate:

```text
Go if hard-view subset improves without easy-view regression.
```

### A6 — Hard-View Synthetic Support

Goal:

```text
Improve target-like camera regions.
```

Gate:

```text
Go only if synthetic views improve hard subset and do not amplify artifacts.
```

### A7 — Scene-Specific Rescue

Goal:

```text
Fix remaining weak scenes.
```

Options:

- 2DGS,
- MCMC-3DGS,
- hierarchical GS,
- camera refinement,
- depth/normal regularization.

Gate:

```text
Apply only to scenes where diagnostics clearly identify the failure mode.
```

### A8 — Scene-Wise Selection

Goal:

```text
Choose the best model per scene for final submission.
```

Do not use one global config if scene-wise metrics disagree.

---

## 9. Proposed Final Pipeline

```mermaid
flowchart TD
    A[Input scenes + camera poses] --> B[Split / pose / mask audit]
    B --> C[Nomask baseline]
    C --> D[Heldout + public target evaluation]
    D --> E[Hard-view mining]
    E --> F[Full-res / no-downscale on weak scenes]
    F --> G[Color audit]
    G --> H{Photometric gap?}
    H -->|Small| I[Simple RGB/gamma correction]
    H -->|Large| J[Appearance + background modeling]
    I --> K[Anti-alias branch]
    J --> K
    K --> L{Geometry failure remains?}
    L -->|Yes| M[2DGS / MCMC / depth-normal rescue]
    L -->|No| N[Scene-wise selection]
    M --> N
    N --> O[Final submission package]
```

---

## 10. Concrete Next 24-Hour Plan

### Step 1 — Run `nomask` on `hcm0249`

```bash
OUTPUT_TAG="phase2-aa-nomask-30k-v2" \
PIPELINE_NAME="phase2_real" \
PHASE2_PROFILE="aa-no-mask" \
MAX_ITERS=30000 \
SAFE_PROFILE="4060-laptop" \
bash scripts/run_round1_private.sh HCM0249
```

Expected metrics path:

```text
outputs/runs/hcm0249_private/phase2_real/phase2-aa-nomask-30k-v2/03_render_eval/validation/render_metrics.json
```

Decision:

```text
If heldout PSNR > 25.0 or delta >= +1.0 dB:
    run remaining untested scenes with nomask
else:
    investigate geometry, split, mask boundary, or color failure
```

### Step 2 — Run Color Audit on Public Scene

Compare:

```text
VAI_NVS_DATA/phase1/public_set/hcm0031/test
vs
outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-30k-public-v1/03_render_eval/renders/target
```

Measure:

- RGB mean/std,
- Lab mean/std,
- gamma mismatch,
- histogram distance,
- sky-only statistics if mask/segmentation is available.

### Step 3 — Prepare A5000 Nomask Profile

Do not rent or run large A5000 sweeps until A1 confirms the true `nomask` baseline.

Correct gate:

```text
A5000 nomask-no-downscale-30k
vs
local nomask-30k
```

not:

```text
A5000 masked
vs
local masked
```

### Step 4 — Update Manifest Only After Improvement

Do not modify `final/` until the new runs clearly beat current submissions.

---

## 11. Practical Engineering Notes

### 11.1 Branching

Create a safe branch:

```bash
git checkout -b breakthrough-nomask-full
```

Do not overwrite prior outputs:

```text
Use OUTPUT_TAG="phase2-aa-nomask-30k-v2"
```

### 11.2 Logging

Every run should write a compact experiment card:

```yaml
scene: hcm0249
tag: phase2-aa-nomask-30k-v2
profile: aa-no-mask
use_masks: false
max_iters: 30000
safe_profile: 4060-laptop
num_downscales: ...
resolution_schedule: ...
commit: ...
seed: ...
heldout_psnr: ...
heldout_ssim: ...
heldout_lpips_proxy: ...
target_psnr_public_if_available: ...
runtime_minutes: ...
gpu: ...
```

### 11.3 Model Selection

The final submission should be selected per scene, not per global config:

```text
scene → best validated tag → final render path
```

This is especially important because:

- some scenes may benefit from nomask,
- some may need full-res,
- some may need appearance correction,
- some may need geometry rescue.

---

## 12. Risk Register

| Risk | Severity | Mitigation |
|---|---:|---|
| Public overfitting from color post-process | High | Validate across heldout and multiple scenes |
| Synthetic views amplify artifacts | High | Use strict confidence gates and low loss weights |
| A5000 cost without gain | Medium | Run one-scene gate first |
| Mask removal improves heldout but hurts hidden | Medium | Compare hard-view and public target, not heldout only |
| Appearance model overfits train views | Medium | Track target-like validation and LPIPS |
| 2DGS integration consumes time | Medium-high | Use only as rescue branch |
| Metrics are poorly correlated with leaderboard | High | Track public score correlation after every submission |

---

## 13. Final Recommendation

The best evidence-based path is:

```text
1. Do not revert to old branch.
2. Do not rebuild the whole pipeline yet.
3. Do not rent large A5000 time before validating local nomask.
4. Immediately run nomask on hcm0249.
5. If hcm0249 passes, run nomask on hni0366, hni0437, hcm1439.
6. In parallel, build a public-scene color audit.
7. After full nomask baseline, test A5000 no-downscale nomask on one scene.
8. Then add appearance/background modeling.
9. Then test Mip-Splatting or anti-aliasing.
10. Use scene-wise selection for the final package.
```

The strongest conclusion is:

> **The current codebase may still have a credible path to 80+, but only if the next experiments are gated by evidence. The first lever is not a new SOTA architecture; it is completing the missing `nomask` sweep and then adding appearance/anti-aliasing only after the true baseline is established.**

---

## References and Useful Sources

### Project Evidence

- `breakthrough_audit_report.md` — uploaded technical audit report.

### Core 3DGS / NVS

- 3D Gaussian Splatting for Real-Time Radiance Field Rendering  
  https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/

- Mip-Splatting: Alias-free 3D Gaussian Splatting  
  https://arxiv.org/abs/2311.16493

- Splatfacto-W: A Nerfstudio Implementation of Gaussian Splatting for Unconstrained Photo Collections  
  https://arxiv.org/abs/2407.12306

- 2D Gaussian Splatting for Geometrically Accurate Radiance Fields  
  https://arxiv.org/abs/2403.17888

- A Hierarchical 3D Gaussian Representation for Real-Time Rendering of Very Large Datasets  
  https://arxiv.org/abs/2406.12080

- 3D Gaussian Splatting as Markov Chain Monte Carlo  
  https://arxiv.org/abs/2404.09591

- gsplat: An Open-Source Library for Gaussian Splatting  
  https://arxiv.org/abs/2409.06765

- Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields  
  https://arxiv.org/abs/2304.06706

### Color / Image Processing

- OpenCV xphoto white balance and photo processing  
  https://docs.opencv.org/4.x/de/daa/group__xphoto.html

- OpenCV CLAHE  
  https://docs.opencv.org/4.x/d6/db6/classcv_1_1CLAHE.html

- scikit-image exposure tools  
  https://scikit-image.org/docs/stable/api/skimage.exposure.html

- STAR: A Structure and Texture Aware Retinex Model  
  https://arxiv.org/abs/1906.06690

### Augmentation / Robustness

- Albumentations: fast and flexible image augmentations  
  https://arxiv.org/abs/1809.06839

- Albumentations pixel transforms documentation  
  https://albumentations.ai/docs/api-reference/albumentations/augmentations/pixel/transforms/

- RandAugment  
  https://arxiv.org/abs/1909.13719

- AugMix  
  https://arxiv.org/abs/1912.02781

- Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World  
  https://arxiv.org/abs/1703.06907

- Photo-realistic Neural Domain Randomization  
  https://arxiv.org/abs/2210.12682

### Training Infrastructure

- PyTorch AdamW  
  https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html

- PyTorch Automatic Mixed Precision  
  https://docs.pytorch.org/docs/stable/amp.html
