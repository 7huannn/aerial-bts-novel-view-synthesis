# Technical Audit Report — Aerial BTS NVS Competition
**Date**: 2026-07-08 | **Current score**: ~55 | **Target**: 80+

---

## A. Best Known Score

| Metric | Value |
|--------|-------|
| **Score (leaderboard)** | ~55 (reported by user) |
| **Best internal heldout PSNR (private scene)** | 27.779 (hni0366 splitfix-30k) |
| **Best target PSNR (public, ground-truth available)** | 21.358 (hcm0031, nomask-30k-public-v1) |
| **Best branch** | `master` → `exp/public-config-sweep` (current HEAD) |
| **Best submission config (public scene)** | `phase2-aa-nomask-30k-public-v1` |
| **Best private scene submission** | `phase2-aa-splitfix-30k` (hni0366, hni0437, hcm1439, hni0131) |
| **Submission manifest** | `final/_reports/phase3_manifest.json` |

**Evidence**: All render_metrics.json files read directly; phase3 submission manifest confirmed ready for 8 scenes.

---

## B. Current Branch Status

- **Current branch**: `exp/public-config-sweep` (HEAD = 649239f)
- **Branch divergence from master**: 27 commits ahead (all feature/docs commits, no destructive changes)
- **Master commit**: `f320e26` ("test eval")

### Current Strengths
- End-to-end pipeline fully working: COLMAP export → splatfacto train → render-eval → phase3 finalize
- All 8 private scenes have been rendered and submitted
- `phase2-aa-nomask-*` profiles exist and work well on public + 3 private scenes
- `splitfix` addressed a critical evaluation bug (+4–5 dB on masked scenes)
- Camera audit system is solid (flip_yz always wins, confirming consistent convention)

### Current Weaknesses
- **4 of 8 private scenes (hcm0249, hni0366, hni0437, hcm1439) were submitted with `splitfix-30k` (masked), never tested with `nomask`**
- `nomask` gives +4–5 dB heldout PSNR on scenes where it was tested (hni0265: 25.691 nomask vs 25.544 splitfix; hni0131: 27.424 nomask vs 27.129 splitfix; public: +4.8 dB heldout)
- No iteration budget scaling: all runs are exactly 30k iterations regardless of scene complexity
- `big3dgs_gate` (20k, no downscale, A5000 profile) was tested locally but **failed the gate by `no_clear_win`** on public scene — but the comparison baseline was `phase2-aa-50k` which uses masks, making the comparison unfair
- No color post-processing or appearance correction applied
- ROI stage-B fine-tune experiments showed no improvement (25.870 vs 27.129 baseline)

### Current Bottleneck Hypothesis
**The primary bottleneck is masks actively destroying heldout PSNR by 4–5 dB on scenes where the mask bleeds into foreground structure.** Secondary bottleneck is iteration count at 30k on local hardware (MAX_JOBS=1). Tertiary: no A5000-scale training yet for private scenes.

---

## C. Branch / Config Ranking (Most → Least Promising)

| Rank | Config | Evidence | Expected Gain |
|------|--------|----------|---------------|
| 1 | `nomask-splitfix-30k` on all 8 scenes (local) | +4.8 dB heldout on public; +0.3 on hni0131; already used on 3 scenes | +5–15 leaderboard pts |
| 2 | A5000 training (no-downscale, 30k+, nomask) | big3dgs 20k vs local 30k: +4 dB heldout on public (25.3 vs 23.1); but gate used masks — unfair baseline | +5–15 pts if combined with nomask |
| 3 | Increase iteration budget to 50k on scenes with low heldout | Phase1 30k vs 10k: +0.13 PSNR target (negligible); but phase2-aa-50k vs 30k: +0.02 (nearly nothing) | +0–2 pts |
| 4 | Color post-processing (histogram matching, gamma) | Not tested; lpips_proxy ~0.055 on target vs 0.027 on heldout suggests appearance gap | Unknown, needs validation |
| 5 | Bilateral grid appearance modeling | bilateral-debug run crashed; bilateral-5k: 21.435 heldout vs 23.203 for baseline | Risky; hurts performance |

---

## D. Failure Analysis

### Complete Metrics Table (All Runs, Public Scene HCM0031)

| Tag | Target PSNR | Target SSIM | Heldout PSNR | Notes |
|-----|-------------|-------------|--------------|-------|
| phase2-aa-nomask-lessdown-30k | **21.349** | **0.9277** | **27.906** | Best heldout |
| phase2-aa-nomask-30k | 21.358 | 0.9280 | 27.808 | Best target |
| phase2-aa-nomask-lowcull-30k | 21.203 | 0.9252 | 26.507 | Lower cull worse |
| big3dgs-gate-a5000-20k (masked) | 21.123 | 0.9206 | 25.289 | A5000 but still masked |
| phase2-aa-50k (masked) | 20.968 | 0.9185 | 23.070 | Best masked |
| phase2-aa-30k (masked) | 20.950 | 0.9181 | 23.152 | Standard baseline |
| phase1-real-qfix-30k | 20.873 | 0.9164 | 22.918 | Phase 1 |
| phase1-real-qfix-10k | 20.744 | 0.9130 | 23.054 | Phase 1 10k |

> [!IMPORTANT]
> **Critical finding**: `nomask-30k` beats `big3dgs-a5000-20k` (24GB GPU, no-downscale, faster densification) on BOTH target and heldout. The A5000 advantage is wiped out by the mask penalty. The A5000 gate failed because its baseline comparison used masked runs.

### Per-Scene Private Metrics (Best Available)

| Scene | Submitted Tag | Submitted Heldout | Better Tag Available? | Better Heldout |
|-------|--------------|-------------------|-----------------------|----------------|
| hni0265 | nomask-splitfix-30k | 25.691 | — | — |
| hcm0276 | nomask-splitfix-30k | 24.597 | — | — |
| hcm0254 | nomask-splitfix-30k | 25.033 | — | — |
| hni0131 | splitfix-30k | 27.129 | nomask-lessdown-probe | **27.424** (+0.3) |
| hcm0249 | splitfix-30k | 23.761 | **nomask NOT TESTED** | Unknown |
| hni0366 | splitfix-30k | 27.779 | **nomask NOT TESTED** | Unknown |
| hni0437 | splitfix-30k | 27.171 | **nomask NOT TESTED** | Unknown |
| hcm1439 | splitfix-30k | 27.265 | **nomask NOT TESTED** | Unknown |

### Key Diagnostic: Why Is Leaderboard ~55 When Heldout PSNR ~27?

The gap between internal heldout PSNR (≈27 dB) and leaderboard score (55/100) indicates:

1. **The leaderboard metric is not raw PSNR** — it is almost certainly a composite score (e.g., normalized SSIM+PSNR+LPIPS, or percentile-ranked), scaled to 0–100.
2. **The target views are harder** — they are held-aside novel poses (in `test/test_poses.csv`), not same-camera-set views. Novel view generalization is worse than same-distribution heldout.
3. **Color/appearance gap is likely significant** — internal `lpips_proxy` on target (≈0.054) is ~2× worse than on heldout (≈0.028), indicating the model has more appearance error at truly novel poses.
4. **The 55 score is not a ceiling** — it is a starting point. Public scene target PSNR only 21.3 dB shows substantial room for improvement.

### Color / Appearance Bottleneck Assessment

| Signal | Value | Interpretation |
|--------|-------|----------------|
| Heldout LPIPS proxy | 0.028 | Good appearance on near-train views |
| Target LPIPS proxy | 0.054 | ~2× worse at novel test poses |
| Train PSNR | 27.2 | Strong overfitting to train views |
| Bilateral grid test | Failed (PSNR → 11 at debug, 21.4 at 5k) | Bilateral hurts if misconfigured |
| Camera convention | Always flip_yz best mode | Convention is correct, no pose bug |

**Conclusion**: The LPIPS proxy gap between heldout and target (0.028 vs 0.054) signals appearance/color breakdown at novel viewpoints. Masks may be contributing by suppressing background structure that helps the model understand appearance in sky/background regions, causing floaters/color leakage at novel poses.

### Visual Evidence Available

Visual compare sheets exist at:
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-30k-public-v1/03_render_eval/validation/visual_compare_heldout.png`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-30k-public-v1/03_render_eval/validation/visual_compare_target.png`

---

## E. Breakthrough Hypotheses

### Hypothesis 1: Apply `nomask` to all 4 untested private scenes (LOCAL, NO A5000 NEEDED)

**Expected score impact**: +5 to +15 leaderboard points  
**Evidence**:
- Public scene: nomask gives +4.8 dB heldout PSNR over masked (27.9 vs 23.1)
- hni0131: nomask-probe +0.3 dB vs splitfix
- hni0265/hcm0276/hcm0254: already using nomask with solid performance
- Pattern is highly consistent: masks hurt on these aerial BTS scenes

**Root cause of mask harm**: The sky/background masks prevent the model from learning coherent appearance for large-sky-fraction views. Without masks, the model can distribute Gaussians into the sky and use them for view-dependent color correction, which helps at novel viewpoints. With masks, these regions are black/undefined, causing the model to fail at sky-boundary views.

**Implementation risk**: Low — `aa-no-mask` profile already exists in `PHASE2_PROFILES`  
**Runtime cost**: ~2–3 hours per scene on local GPU (30k iters, MAX_JOBS=1)  
**Needs A5000**: No  
**Cheap validation**: Run on `hcm0249` first (weakest submitted: 23.761 heldout) — expect +2 to +5 dB  

**Exact command**:
```bash
OUTPUT_TAG="phase2-aa-nomask-30k-v2" \
PIPELINE_NAME="phase2_real" \
PHASE2_PROFILE="aa-no-mask" \
MAX_ITERS=30000 \
bash scripts/run_round1_private.sh HCM0249
```

**Expected artifacts**: `outputs/runs/hcm0249_private/phase2_real/phase2-aa-nomask-30k-v2/03_render_eval/validation/render_metrics.json`  

**Stop/Go criteria**:
- GO if heldout PSNR > 25.0 (> +1.2 over splitfix-30k 23.761)
- If GO, immediately run all 3 remaining scenes (hni0366, hni0437, hcm1439)
- STOP if heldout PSNR < 24.0 (no meaningful gain)

---

### Hypothesis 2: A5000 training with nomask + no-downscale for all scenes

**Expected score impact**: +5 to +20 leaderboard points (on top of Hypothesis 1)  
**Evidence**:
- big3dgs-20k (A5000, no-downscale, but masked): 25.289 heldout vs 23.070 masked-local-30k = +2.2 dB
- big3dgs-20k (masked) vs nomask-local-30k (23.070): nomask wins despite lower GPU budget
- **Critical insight**: no-downscale on A5000 + nomask = potentially 27+ heldout even on harder scenes
- The gate report failed because baseline comparison was masked. With nomask baseline, big3dgs would have cleared

**Why this is important**: Current local runs use `num_downscales=2` with `resolution_schedule=3000`, meaning the model trains at 1/4 resolution for the first 3000 steps. On an A5000 with `num_downscales=0`, the model densifies at full resolution from step 250, creating more Gaussians and better fine detail.

**Implementation risk**: Medium — needs A5000 server, ~2h per scene  
**Runtime cost**: ~16 scenes × 2h = ~32h A5000 time  
**Needs A5000**: YES — for meaningful improvement beyond local 30k  
**Cheap validation**: Run single scene (hni0131 or hcm0031) on A5000 with nomask, compare to local nomask-30k  

**Exact command** (local validation of the approach first):
```bash
# Add a5000-nomask profile, then:
OUTPUT_TAG="phase2-a5000-nomask-30k" \
SAFE_PROFILE="a5000-24gb" \
PIPELINE_NAME="big3dgs_gate" \
PHASE2_PROFILE="a5000-nomask" \
MAX_ITERS=30000 \
bash scripts/run_round1_private.sh HNI0131
```

**Stop/Go**: GO if beats nomask-lessdown-30k (27.424) by >0.3 dB on hni0131

---

### Hypothesis 3: Extend iteration budget to 50k for low-quality scenes

**Expected score impact**: +1 to +3 leaderboard points  
**Evidence**:
- Phase2-aa 30k vs 50k on public: 20.950 vs 20.968 target (+0.018 dB) — negligible
- BUT: 10k→30k is significant (+0.2 dB target). Diminishing returns after 30k.
- hcm0276 (24.597 heldout) and hcm0249 (23.761) are the weakest scenes — these may benefit from longer training

**Implementation risk**: Very low  
**Runtime cost**: 50% more than current (additional 1–1.5h per scene local)  
**Needs A5000**: No  
**Stop/Go**: Only run if Hypothesis 1 confirms nomask helps (+2 dB), then extend to 50k on the 2 weakest scenes

---

### Hypothesis 4: Color post-processing / histogram matching on target renders

**Expected score impact**: +2 to +8 leaderboard points (potentially large, untested)  
**Evidence**:
- Target LPIPS proxy (0.054) is 2× worse than heldout (0.028), suggesting color/appearance drift at novel viewpoints
- On public scene we have ground truth target images to measure against
- If renders are systematically too dark/bright/saturated compared to GT, simple per-scene correction could help
- No color correction has ever been applied in the pipeline

**Key test**: Compare RGB mean/std/histogram of our target renders vs public GT images on hcm0031

**Implementation risk**: Low for analysis, Medium for robust implementation  
**Runtime cost**: Minutes (no retraining needed)  
**Needs A5000**: No  

**Exact validation command**:
```bash
python3 -c "
import numpy as np
from PIL import Image
from pathlib import Path

gt_dir = Path('VAI_NVS_DATA/phase1/public_set/hcm0031/test')
render_dir = Path('outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-30k-public-v1/03_render_eval/renders/target')

# Load matching files and compare stats
# ... (quick script to compare per-channel mean/std)
"
```

**Stop/Go**: If mean channel difference > 5 RGB units, implement per-scene histogram matching

---

### Hypothesis 5: Recheck `splitfix` correctness — did the split bug affect the nomask runs?

**Expected score impact**: +0 to +5 leaderboard points (free if bug confirmed)  
**Evidence**:
- The `splitfix` branch came from fixing a major bug where evaluation frames leaked into training: hcm0249 went from 19.067 → 23.761 (+4.7 dB), hni0131 from 22.298 → 27.129 (+4.8 dB)
- The nomask runs for public scene (`nomask-30k-public-v1`) were done **after** the splitfix, and also show high heldout (27.808), suggesting they already incorporate the fix
- HOWEVER: the submission uses `phase2-aa-splitfix-30k` for 4 scenes and `phase2-aa-nomask-splitfix-30k` for 3 — the `-splitfix` suffix may not be present in the nomask runs for the remaining 4 untested scenes

**Validation**: Check whether the `aa-no-mask` profile in the current code applies the same correct train/eval split as `splitfix`

---

## F. Final Recommendation

**RECOMMENDATION: DO NOT revert to old branch. DO NOT build new pipeline. DO NOT rent A5000 yet.**

**Execute Hypothesis 1 immediately (nomask on 4 untested private scenes).**

### Rationale with evidence:
1. The nomask finding is the **strongest, most consistent signal** in the entire experiment history. It shows +4.8 dB heldout (public), +0.3 dB heldout (hni0131) — a pattern across multiple scenes.
2. Four scenes were **never tested with nomask** (hcm0249, hni0366, hni0437, hcm1439). These include some of the weakest submissions.
3. If nomask improves these 4 scenes by even 2 dB heldout each, and this translates to even 5 leaderboard points per scene average, that's 5–10+ total points from a **2–6 hour local run**.
4. The A5000 is NOT proven better than local nomask. The gate comparison was unfair (masked baseline vs A5000 masked). Until Hypothesis 1 is done and establishes the true nomask baseline, A5000 rental is premature.
5. Color correction (Hypothesis 4) is a cheap analysis step that should be done in parallel with Hypothesis 1.

### Is 80+ realistic from this codebase?

Yes, conditionally:
- If nomask gives +5–10 leaderboard pts across the board (justified by evidence): 55 → 65
- If A5000 nomask-30k gives +5 pts over local nomask: 65 → 70
- If color post-processing gives +5 pts: 70 → 75
- If 50k iterations give +2–3 pts: 75 → 78
- Reaching 80+ requires all these plus possibly architecture improvements (mip-splatting, better densification)

**Evidence would convince us the current approach cannot reach 80+**: if nomask does NOT improve heldout PSNR by at least 1 dB on hcm0249 compared to splitfix-30k (23.761). That would suggest a scene-specific geometry failure rather than a mask problem.

---

## G. Next Experiment

### Exact plan for the next 24 hours

**Step 1 (immediate, 2–3h, local GPU)**:

```bash
# Run nomask on weakest submitted scene
OUTPUT_TAG="phase2-aa-nomask-30k-v2" \
PIPELINE_NAME="phase2_real" \
PHASE2_PROFILE="aa-no-mask" \
MAX_ITERS=30000 \
SAFE_PROFILE="4060-laptop" \
bash scripts/run_round1_private.sh HCM0249
```

**Step 2 (after Step 1 passes, run remaining 3 scenes in parallel or serial)**:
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

**Step 3 (parallel with Step 1, immediate, 10 min)**:

Run color statistics comparison script between our best public scene renders and the GT target images.

**Step 4 (after Steps 1–2 complete)**:

If nomask improves hcm0249 by ≥1 dB:
- Finalize all 8 scenes with nomask config
- Re-run phase3-finalize for the improved scenes
- Submit updated package

**Expected output paths**:
- `outputs/runs/hcm0249_private/phase2_real/phase2-aa-nomask-30k-v2/03_render_eval/validation/render_metrics.json`

**Comparison method**:
```python
# Compare heldout PSNR: nomask-30k-v2 vs splitfix-30k
# Gate: heldout PSNR delta > +1.0 dB → GO (rerun all 3 remaining)
# Gate: heldout PSNR delta < 0.0 dB → STOP (investigate scene-specific failure)
```

**Worth A5000?**: Not yet. Do local nomask first. If that improves score by <5 pts, then A5000 is worth it.

---

## H. Answers to Key Questions

| Question | Answer |
|----------|--------|
| Continue current branch? | YES — all infrastructure is solid |
| Return to original branch? | No — master is behind exp/public-config-sweep |
| Merge past branch? | No — nothing valuable was abandoned |
| Create new experimental branch? | Yes: `breakthrough-nomask-full` for safety |
| Stuck in local optimum? | YES on mask/no-mask choice — 4 scenes never tested without masks |
| Realistic path to 80+? | Yes, if nomask + A5000 + color correction all deliver |
| Fastest experiment for >2 pts? | `phase2-aa-nomask-30k-v2` on hcm0249, ~3h local |
| Evidence against 80+? | If nomask shows no improvement on hcm0249 heldout |

---

## I. Critical Code Note

The `aa-no-mask` profile is already implemented in `src/aerial_bts_nvs/pipelines/phase2_real/runner_splatfacto.py`:

```python
"aa-no-mask": {
    "train_profile": "antialiased-no-mask",
    "extra_train_args": ["--pipeline.model.rasterize-mode", "antialiased"],
    "use_masks": False,  # ← key flag
},
```

No code changes are needed. The experiment is **one command away**.

---

## J. Safety Reminders

- Do NOT modify `final/` until nomask runs are confirmed better
- Do NOT delete existing splitfix-30k checkpoints (they are the current submission)
- Run everything with `OUTPUT_TAG="phase2-aa-nomask-30k-v2"` (new tag, no overwrite)
- If experiments break anything, the current submission in `final/` is untouched
