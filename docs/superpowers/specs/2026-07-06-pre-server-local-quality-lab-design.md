# Pre-Server Local Quality Lab Design

## Goal

Build smallest useful layer before renting bigger GPU:

1. Lock provenance between run artifacts, `final/`, and reports.
2. Add ROI-aware validation around BTS tower so checkpoint selection is not full-frame only.
3. Add cheap local ablation workflow for a few quality-biased branches before any server spend.
4. Keep current training pipeline mostly unchanged.

Out of scope:

- new model family
- auto tower detector
- custom training loss
- server orchestration
- MCMC or `splatfacto-big` migration
- appearance branch like `splatfacto-w`

## Current Context

Current project already has:

- `ns-train splatfacto` on `gsplat`
- mixed Phase 2 profiles: `aa`, `aa-no-mask`, `aa-bilateral`
- splitfix via target-like heldout selection
- scene-specific finalize flow in `phase3_final/finalize_submission.py`
- current mixed policy documented in `optimize/config.md`

Current gaps:

- no single source of truth for scene -> chosen `output_tag`
- no ROI metric around tower
- mixed finalization currently requires ad hoc scripting
- provenance metadata is not standardized across submission builds

## Recommended Approach

Use a hybrid add-on design:

- keep training/export/render pipeline intact
- add small config files under `optimize/`
- add two utility scripts under `scripts/`
- reuse existing finalize helpers where possible

This is preferred over deeper integration because it gives immediate decision support with low code risk and minimal churn in existing pipeline files.

## Alternatives Considered

### Option A: Script-only everything

Pros:

- fastest to build
- no core pipeline edits

Cons:

- logic drifts across shell scripts
- harder to trust long term
- duplicate path logic likely

### Option B: Full pipeline integration

Pros:

- cleanest architecture
- future-proof if project grows

Cons:

- too much surface area for current need
- higher regression risk
- slower to validate

### Option C: Hybrid add-on layer

Pros:

- smallest diff that still creates reliable workflow
- reuses existing code paths
- enough structure to prevent provenance drift

Cons:

- still leaves some behavior outside core CLI

Recommendation: Option C.

## Design Overview

Add four pieces:

1. `optimize/policy.json`
2. `optimize/roi_manifest.json`
3. `scripts/eval_roi_and_provenance.py`
4. `scripts/finalize_mixed_submission.py`

These pieces sit above existing run artifacts and below manual leaderboard submission.

## File 1: `optimize/policy.json`

Purpose:

- single source of truth for scene selection policy

Responsibilities:

- map each scene id to chosen Phase 2 profile and chosen `output_tag`
- define exact competition build scene order
- optionally store short note for why this scene uses that policy

Example shape:

```json
{
  "pipeline_name": "phase2_real",
  "final_scene_order": [
    "hcm0249_private",
    "hcm0254_private",
    "hcm0276_private",
    "hcm1439_private",
    "hni0131_private",
    "hni0265_private",
    "hni0366_private",
    "hni0437_private"
  ],
  "scenes": {
    "hni0265_private": {
      "phase2_profile": "aa-no-mask",
      "output_tag": "phase2-aa-nomask-splitfix-30k",
      "note": "no-mask wins slightly"
    },
    "hni0131_private": {
      "phase2_profile": "aa",
      "output_tag": "phase2-aa-splitfix-30k",
      "note": "splitfix only"
    }
  }
}
```

Rules:

- every competition scene must be explicitly listed
- `final_scene_order` is required for competition build
- no `default_output_tag` fallback behavior for competition build
- `scene_id` keys must match processed scene ids
- `output_tag` must point to existing run artifacts
- script consumers must fail loudly if scene missing or tag missing
- scene set in `final_scene_order` and `scenes` must match exactly

## File 2: `optimize/roi_manifest.json`

Purpose:

- define BTS tower ROI for heldout evaluation and visual compare

Responsibilities:

- store scene-level fallback ROI
- store manual ROI rectangles by scene and frame
- support at least heldout frames
- optionally support target images for later audit

Example shape:

```json
{
  "hni0131_private": {
    "default_roi": [540, 180, 220, 620],
    "heldout": {
      "DJI_20241227154754_0197_V": [550, 170, 220, 640]
    },
    "target": {
      "DJI_20241227154830_0224_V.JPG": [560, 160, 230, 650]
    }
  }
}
```

Rules:

- rectangle format: `[x, y, w, h]`
- coordinates are in final rendered image space
- `default_roi` is optional but recommended
- per-frame override order:
  1. exact split/frame override
  2. `default_roi`
- missing ROI is allowed per frame, but script should report coverage count

Reason for manual manifest:

- cheapest reliable path now
- avoids building weak detector
- enough for checkpoint ranking

## Script 1: `scripts/eval_roi_and_provenance.py`

Purpose:

- generate comparable scene-level report for one chosen run
- support pairwise compare for same scene across two `output_tag` values

Inputs:

- `--project-root`
- `--scene-id`
- `--pipeline-name`
- `--output-tag`
- optional `--compare-output-tag`
- `--policy-path`
- `--roi-manifest-path`

Outputs:

- scene provenance JSON
- ROI metrics JSON
- compact markdown summary
- compare markdown/json when `--compare-output-tag` is set

Provenance payload should include:

- `scene_id`
- `submission_scene_name`
- `pipeline_name`
- `output_tag`
- `phase2_profile` from policy if available
- `run_root`
- `render_root`
- `config_path`
- `target_render_root`
- generation timestamp
- `git_commit`
- `git_dirty`
- `checkpoint_step` if discoverable
- `num_target_images`
- `image_size`
- deterministic hashes of first, middle, last target images
- optional `scene_manifest_sha256`

ROI metric payload should include:

- frame count with ROI
- heldout full-frame metrics from existing validation
- heldout ROI PSNR/SSIM/LPIPS-proxy aggregated over ROI frames
- per-frame ROI metrics

Compare mode payload should include:

- base `output_tag`
- compare `output_tag`
- full-frame delta
- ROI delta
- `recommended_tag`
- short `reason`

Implementation notes:

- reuse existing manifest and render outputs
- do not rerender
- crop same ROI from GT and render, then call existing metric functions if practical
- if no ROI exists for scene, script must fail with clear message
- compare mode is same-scene only
- recommendation rule should prefer ROI improvement first, then reject large full-frame regression

## Script 2: `scripts/finalize_mixed_submission.py`

Purpose:

- rebuild `final/` from mixed `output_tag` policy without manual copy

Inputs:

- `--project-root`
- `--final-dir`
- `--policy-path`
- optional `--dry-run`
- optional `--scene-id`

Behavior:

- read `policy.json`
- for each scene, call existing finalize helper with scene-specific `output_tag`
- copy target renders into `final/<SCENE_NAME>/`
- regenerate `final/_reports/phase3_manifest.json`
- include top-level `scene_output_tags` map in aggregate report
- if `--dry-run`:
  - validate policy completeness
  - validate run roots
  - validate target render counts against `test_poses.csv`
  - validate destination output paths
  - do not copy or mutate `final/`

Non-goals:

- no zip packaging here
- no training trigger here

Reason to reuse existing finalize logic:

- avoids duplicate CSV size/count validation
- preserves current report shape

## Local Experiment Workflow

### Step 1: Lock current mixed submission

- store current chosen scene policy in `policy.json`
- use mixed finalize script for all future `final/` rebuilds

### Step 2: Add ROI annotations

- start with hardest scenes first:
  - `hni0131_private`
  - `hcm0249_private`
- annotate heldout tower region manually

### Step 3: Measure current baseline

- run ROI/provenance script on all selected current runs
- compare full-frame vs ROI rankings

### Step 4: Cheap local ablations

Run only on the two hardest scenes first.

Branch set:

1. `background-color random`
2. `cull-alpha-thresh 0.005` plus `use-scale-regularization True`
3. densification schedule branch:
   - `num-downscales 1`
   - `resolution-schedule 2000`
   - `stop-screen-size-at 8000`
   - `stop-split-at 20000`

Promotion rule:

- ROI improves clearly
- full-frame does not regress materially
- visual check on tower/cables also improves

### Step 5: Decide if server worth renting

Rent bigger GPU only if at least one local branch shows meaningful ROI win and clean provenance.

## Error Handling

Scripts must fail early on:

- missing scene in policy
- missing scene in `final_scene_order`
- missing run root
- missing render metrics
- missing ROI annotation
- missing target images during provenance hash step
- invalid ROI rectangle bounds
- mismatch between ordered scene list and scene map

Scripts should print short actionable error text, not traceback-only failure.

## Testing Plan

Minimal tests:

1. policy load and mixed finalize mapping test
2. ROI crop metric computation test
3. provenance payload test for hash fields
4. dry-run real scene on current artifacts

Manual verification:

- rebuild `final/`
- verify all 8 scene reports are `ready`
- verify aggregate manifest contains scene-specific tags
- verify `--dry-run` passes before live finalize

## Acceptance Criteria

Project is ready for next phase when:

1. one command rebuilds mixed `final/` from policy
2. one command `--dry-run` validates mixed submission without copying
3. every finalized scene carries explicit provenance metadata
4. ROI metrics exist for annotated heldout frames
5. two hard scenes can be compared across cheap local branches using both ROI and full-frame metrics
6. compare report emits `recommended_tag` and reason
7. server decision can be based on evidence, not visual impression only

## Risks

Main risk:

- manual ROI annotations may be noisy

Mitigation:

- keep rectangles broad around tower, not pixel-tight
- use same ROI across compared runs for same frame

Secondary risk:

- too many experiment knobs too early

Mitigation:

- only three local branches
- only two difficult scenes first

## Decision Summary

Before renting server, build small local quality lab:

- policy-driven mixed finalize
- manual ROI manifest
- provenance and ROI evaluation script
- cheap local ablation workflow on two hardest scenes

This is enough to answer whether current bottleneck is still fixable locally and whether bigger GPU would unlock a genuinely stronger branch.
