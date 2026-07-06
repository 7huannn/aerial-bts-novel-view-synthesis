# ROI Two-Stage 30k Implementation Plan

**Goal:** Implement a real Stage B tower-focused fine-stage that loads from the current best `30k` checkpoint, trains on cropped tower data for `hni0131_private` and `hni0265_private`, and compares against frozen controls using full-frame plus ROI heldout.

**Architecture:** Reuse current `phase2_real` and `render_eval_splatfacto` flow. Add a small crop-export + fine-stage layer instead of building a new pipeline family. Keep final evaluation on the original processed manifest.

**Tech Stack:** Python 3.11, existing `aerial_bts_nvs` pipeline modules, NumPy, PIL, current Nerfstudio CLI, `pytest`

## Constraints

- Do not revive hybrid fallback work in this branch.
- Keep control runs frozen:
  - `hni0131_private -> phase2-aa-splitfix-30k`
  - `hni0265_private -> phase2-aa-nomask-splitfix-30k`
- Stage B must load from an existing checkpoint, not restart from scratch.
- Stage B compare must use full-frame heldout as primary signal.
- ROI compare is secondary and only valid if full-frame stays safe.
- Keep code generic enough for later reuse, but optimize first for the two target scenes.

---

## File Plan

- Update: `optimize/roi_manifest.json`
  - add `hni0265_private`
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/__init__.py`
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/export_stageb_dataset.py`
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/selection.py`
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/runner.py`
- Update: `src/aerial_bts_nvs/cli.py`
  - expose one command for Stage B fine-stage
- Update: `scripts/eval_roi_and_provenance.py`
  - no logic change unless needed for better compare wiring
- Create: `scripts/run_roi_stageb_compare.py`
- Create: `tests/test_roi_stageb_selection.py`
- Create: `tests/test_roi_stageb_export.py`
- Create: `tests/test_roi_stageb_runner.py`

---

## Task 1: Add Missing ROI Coverage

**Files:**
- Update: `optimize/roi_manifest.json`

- [ ] Add `hni0265_private` default ROI using the same rectangle already used in smoke compare.
- [ ] Keep current scene entries untouched.

**Verification:**
- Load manifest with current ROI tooling.
- Confirm `resolve_roi(...)` works for `hni0131_private` and `hni0265_private`.

---

## Task 2: Select Stage B Train Frames

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/selection.py`

**Purpose:**
- Build a compact train subset that is target-focused instead of full-scene random coverage.

- [ ] Reuse pose distance logic from the current manifest / target-view geometry helpers.
- [ ] Score train frames against:
  - target views
  - hard heldout frames
- [ ] Select a bounded subset with viewpoint diversity.
- [ ] Emit a JSON report with:
  - selected frame ids
  - count
  - ranking scores

**Verification:**
- Run selection for `hni0131_private` and `hni0265_private`.
- Confirm selected counts are materially below full train count and not degenerate to a tiny near-duplicate cluster.

---

## Task 3: Export Cropped Stage B Dataset

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/export_stageb_dataset.py`

**Purpose:**
- Create a crop-based COLMAP dataset compatible with Nerfstudio training.

- [ ] Read processed manifest and ROI manifest.
- [ ] For selected train frames:
  - crop image to ROI
  - crop mask when mask mode is enabled
  - adjust intrinsics:
    - `width = roi_w`
    - `height = roi_h`
    - `cx = cx - roi_x`
    - `cy = cy - roi_y`
    - keep `fx`, `fy`
- [ ] Rebuild sparse export using only points visible inside the crop.
- [ ] Require at least two visible cropped observations per exported 3D point.
- [ ] Write `export_info.json` similar to current full export path.

**Verification:**
- Export one Stage B dataset for each target scene.
- Inspect image sizes and sparse text outputs.
- Confirm cropped dataset is deterministic.

---

## Task 4: Add Fine-Stage Runner

**Files:**
- Create: `src/aerial_bts_nvs/pipelines/roi_finetune/runner.py`
- Update: `src/aerial_bts_nvs/cli.py`

**Purpose:**
- Train a new run from the existing base checkpoint using the cropped Stage B dataset.

- [ ] Resolve base run root and final checkpoint automatically from:
  - scene id
  - base output tag
- [ ] Build `ns-train splatfacto` command with:
  - `--load-checkpoint <base ckpt>`
  - new Stage B export root
  - scene-specific output tag
- [ ] Respect base profile mask mode:
  - `hni0131_private`: masked
  - `hni0265_private`: no-mask
- [ ] Reuse current render/eval path after training finishes.
- [ ] Render/eval on original full-frame manifest, not on crop frames.

**Verification:**
- Generate the train command for both scenes.
- Dry-run or smoke-run command assembly without starting long training in tests.

---

## Task 5: Compare Fine-Stage Against Control

**Files:**
- Create: `scripts/run_roi_stageb_compare.py`

**Purpose:**
- Standardize one compare entrypoint so both scenes are evaluated the same way.

- [ ] Run existing ROI/full-frame compare between:
  - control output tag
  - Stage B output tag
- [ ] Emit compare JSON and markdown under scene run roots.
- [ ] Surface a promote/reject summary line per scene.

**Verification:**
- Smoke compare on any completed Stage B render.
- Confirm output reports show:
  - heldout full-frame delta
  - heldout ROI delta
  - recommended tag

---

## Task 6: Tests

**Files:**
- Create: `tests/test_roi_stageb_selection.py`
- Create: `tests/test_roi_stageb_export.py`
- Create: `tests/test_roi_stageb_runner.py`

- [ ] Selection test:
  - target-focused ranking returns bounded deterministic subset
- [ ] Export test:
  - crop intrinsics are updated correctly
  - cropped sparse tracks stay in bounds
- [ ] Runner test:
  - checkpoint path resolution and command assembly are correct

**Verification:**
- Run the new tests with `pytest`.
- Re-run the existing ROI/provenance tests to catch regressions.

---

## Execution Order

1. Add ROI manifest coverage for `hni0265_private`.
2. Implement selection helper.
3. Implement crop export.
4. Implement Stage B runner and CLI.
5. Add tests.
6. Smoke-test selection/export locally.
7. Start real `30k` Stage B runs for:
   - `hni0131_private`
   - `hni0265_private`
8. Compare against frozen controls.

## Stop Conditions

- Stop and reject if both scenes lose clearly on full-frame heldout.
- Stop and reject if ROI gain exists but full-frame damage is above the safe bound.
- Promote only if at least one scene shows a real, repeatable proxy improvement over its control.
