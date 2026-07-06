# Hybrid Target Selector Implementation Plan

**Goal:** Implement `Phase A` of the approved hybrid target selector so the project can compare `base` against lightweight per-target fallbacks using a server-closer local proxy, then build a final submission automatically from the learned decision table.

**Architecture:** Keep `phase2_real` training intact. Extend evaluation and finalization around existing run artifacts. Reuse current ROI tooling where possible. Add fallback candidate generation, heldout-hard comparison, decision-table selection, and final packaging without changing the baseline training loop.

**Tech Stack:** Python 3.11, existing `aerial_bts_nvs` modules, NumPy, PIL, existing JSON reports, `pytest`

## Global Constraints

- Keep `phase2_real` train path unchanged in `Phase A`.
- Keep current `base` render as safe fallback for every target.
- Do not add a new model family.
- Do not add diffusion or super-resolution.
- Do not add ROI-weighted fine-tune yet.
- Do not add learned selector logic.
- Do not require any manual per-target intervention.
- All selection decisions must come from heldout-hard evidence.
- Final output must stay compatible with current submission format.

---

## File Plan

- Update: `src/aerial_bts_nvs/common/metrics.py`
  - Add or expose helpers needed for full-frame comparison without masks.
- Update: `src/aerial_bts_nvs/pipelines/phase1_real/render_eval_splatfacto.py`
  - Emit masked and full-frame heldout metrics side by side.
- Update: `scripts/eval_roi_and_provenance.py`
  - Add full-frame-aware reporting and heldout-hard compare support.
- Update: `src/aerial_bts_nvs/pipelines/phase3_final/finalize_submission.py`
  - Allow target output override from selected hybrid candidates.
- Update: `src/aerial_bts_nvs/cli.py`
  - Expose one command path for hybrid compare and one for hybrid finalize if needed.
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/__init__.py`
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/pose_features.py`
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/candidates.py`
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/decision_table.py`
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/runner.py`
- Create: `scripts/run_hybrid_selector.py`
- Create: `tests/test_hybrid_pose_features.py`
- Create: `tests/test_hybrid_candidates.py`
- Create: `tests/test_hybrid_decision_table.py`
- Create: `tests/test_hybrid_finalize.py`

---

## Task 1: Add Full-Frame Heldout Metrics Beside Masked Metrics

**Files:**
- Update: `src/aerial_bts_nvs/pipelines/phase1_real/render_eval_splatfacto.py`
- Update: `src/aerial_bts_nvs/common/metrics.py`

**Purpose:**
- Stop using masked heldout as the only main signal.
- Preserve current masked metric for debugging.
- Emit server-closer full-frame heldout metrics for all future comparisons.

- [ ] Add explicit full-frame compare path using an all-white mask.
- [ ] Keep current masked metric path unchanged for backward comparison.
- [ ] Change `render_metrics.json` shape to include:
  - `heldout_masked`
  - `heldout_full_frame`
  - current `train`
  - current `target`
- [ ] Keep markdown summary readable and include both heldout variants.
- [ ] Ensure old consumers can be updated without ambiguity.

**Verification:**
- Run one existing scene eval and confirm masked and full-frame values both appear.
- Confirm hard scenes show the expected drop from masked to full-frame.

---

## Task 2: Add Heldout-Hard Target Proxy Features

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/pose_features.py`
- Reuse: `outputs/processed/<scene>/manifest.json`

**Purpose:**
- Build a target-risk description from pose similarity.
- Reuse existing target pose information instead of random heldout assumptions.

**Interfaces:**
- `compute_target_pose_features(manifest: dict) -> dict`
- `classify_target(features: dict) -> str`
- `score_heldout_hardness(frame: dict, target_views: list[dict]) -> float`

- [ ] Read train frames and target views from processed manifest.
- [ ] Compute initial features:
  - nearest train translation distance
  - nearest train viewing angle difference
  - nearest train rank gap
  - coverage flag for sparse or far poses
- [ ] Define initial target classes:
  - `near_low_parallax`
  - `near_medium_risk`
  - `near_high_risk`
  - `far_or_sparse`
- [ ] Emit machine-readable JSON report for one scene.

**Verification:**
- Run on `hni0131_private`.
- Inspect whether difficult targets cluster into `near_high_risk` and `far_or_sparse` instead of looking random.

---

## Task 3: Implement Minimal Candidate Methods

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/candidates.py`

**Purpose:**
- Build the smallest fallback bank that can prove or disprove the hybrid idea quickly.

**Interfaces:**
- `render_base_candidate(...) -> Path`
- `render_nearest_candidate(...) -> Path`
- `render_blend2_candidate(...) -> Path`
- `render_warp_candidate(...) -> Path | None`

- [ ] `base`: point at current target render from `phase2_real`.
- [ ] `nearest`: find nearest train frame and copy or resize to target size.
- [ ] `blend2`: blend top two nearest train frames with pose-distance-derived weights.
- [ ] `warp`: implement a light warp only when gate allows it.
- [ ] Keep candidate outputs under a deterministic run directory such as:
  - `outputs/runs/<scene_id>/hybrid_selector/<tag>/candidates/<method>/...`

**Rules:**
- `warp` must be skipped when nearest view angle difference is greater than `10` degrees.
- `warp` must be skipped for `far_or_sparse`.
- Any failed candidate generation must not break the scene; it should simply mark that candidate unavailable.

**Verification:**
- Generate all candidates for a small heldout batch on `hni0131_private`.
- Confirm file counts, sizes, and deterministic names.

---

## Task 4: Compare Candidates on Shared Heldout-Hard and ROI

**Files:**
- Update: `scripts/eval_roi_and_provenance.py`
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/runner.py`

**Purpose:**
- Produce one compare report for `base`, `nearest`, `blend2`, and `warp` on the same heldout-hard frames.

**Interfaces:**
- `evaluate_candidate_set(...) -> dict`
- `build_decision_table(...) -> dict`
- `write_compare_reports(...) -> None`

- [ ] Reuse current ROI manifest loading and cropping logic.
- [ ] Add support for evaluating candidate render roots instead of only baseline run roots.
- [ ] Measure:
  - full-frame heldout metrics
  - ROI heldout metrics
  - per-frame metrics
  - per-target-class aggregates
- [ ] Encode promote and reject logic from approved spec:
  - full-frame clear win: `PSNR +0.10 dB` or `SSIM +0.0020`, `LPIPS-proxy` not worse by more than `0.0010`
  - ROI clear win: `ROI PSNR +0.20 dB` or `ROI SSIM +0.0030`
  - ROI-driven promote allowed only if full-frame loss stays within:
    - `PSNR drop <= 0.10 dB`
    - `SSIM drop <= 0.0020`
    - `LPIPS-proxy` not worse by more than `0.0010`
- [ ] Output:
  - compare JSON
  - markdown summary
  - decision table JSON

**Verification:**
- Run compare on `hni0131_private`.
- Confirm at least one candidate is either clearly promoted or clearly rejected with explicit reason.

---

## Task 5: Implement Decision-Table-Driven Finalize

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/hybrid_selector/decision_table.py`
- Update: `src/aerial_bts_nvs/pipelines/phase3_final/finalize_submission.py`
- Create: `scripts/run_hybrid_selector.py`

**Purpose:**
- Turn compare results into an automatic test-time selector for real target renders.

**Interfaces:**
- `load_decision_table(path: Path) -> dict`
- `select_target_method(target_features: dict, decision_table: dict) -> str`
- `build_hybrid_target_outputs(...) -> Path`

- [ ] Read target pose features for every test target.
- [ ] Assign each target to a class using the same classification logic as heldout-hard.
- [ ] Choose candidate method by decision table, defaulting to `base`.
- [ ] Materialize selected output images into a final hybrid target render root.
- [ ] Extend finalization so it can optionally read from the hybrid target render root instead of baseline `03_render_eval/renders/target`.
- [ ] Write per-target provenance:
  - chosen method
  - target class
  - nearest pose stats

**Verification:**
- Run hybrid finalize for one scene.
- Confirm final image count and sizes still match `test_poses.csv`.
- Confirm a no-win decision table keeps all targets on `base`.

---

## Task 6: Add Tests

**Files:**
- Create: `tests/test_hybrid_pose_features.py`
- Create: `tests/test_hybrid_candidates.py`
- Create: `tests/test_hybrid_decision_table.py`
- Create: `tests/test_hybrid_finalize.py`

- [ ] Pose feature test:
  - nearest translation and angle calculations
  - class assignment boundaries
- [ ] Candidate test:
  - nearest and blend2 generate correct-size output
  - `warp` is skipped when gate fails
- [ ] Decision-table test:
  - clear full-frame win promotes
  - ROI-only win with safe full-frame loss promotes
  - unsafe regression rejects
- [ ] Finalize integration test:
  - selected hybrid root overrides base root
  - fallback absence preserves baseline output

**Verification command:**
- `PYTHONPATH=src python -m pytest tests/test_hybrid_pose_features.py tests/test_hybrid_candidates.py tests/test_hybrid_decision_table.py tests/test_hybrid_finalize.py -v`

---

## Task 7: Run Order

- [ ] Run `Task 1` and prove masked vs full-frame divergence on `hni0131_private`.
- [ ] Run `Task 2` on `hni0131_private` and `hni0265_private`.
- [ ] Run `Task 3` minimal candidates only for `hni0131_private`.
- [ ] Run `Task 4` compare on `hni0131_private`.
- [ ] If no candidate shows signal, stop and do not broaden scope.
- [ ] If one candidate shows signal, repeat on `hni0265_private`.
- [ ] Only then expand to `hcm0254_private` and `hcm0276_private`.

---

## Success and Stop Conditions

**Success for `Phase A`:**

- At least one fallback method beats `base` on `hni0131_private` with approved thresholds.
- Selector produces a valid decision table from heldout-hard evidence.
- Hybrid finalization builds a valid scene output automatically.

**Stop early if:**

- `nearest`, `blend2`, and `warp` all fail against `base` on `hni0131_private` and `hni0265_private`.
- Decision table mostly collapses to `base`.
- Wins are not stable enough to define safe target classes.

If stop condition is hit, next direction is ROI-focused fine-stage retraining on worst scenes, not more fallback complexity.
