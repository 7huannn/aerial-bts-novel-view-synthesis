# Hybrid Target Selector Design

## Goal

Build highest-upside fully automatic submission path that can beat current `phase2_real` baseline without changing competition rules.

Primary objective:

1. Stop trusting masked local heldout metric as submission proxy.
2. Add hybrid per-target fallback selection on top of current Splatfacto renders.
3. Promote fallback behavior only when full-frame and ROI evidence support it.
4. Reach a faster breakthrough path than more `30k` retrains with tiny gains.

Out of scope for first implementation phase:

- new model family
- diffusion or super-resolution stage
- custom training loss
- ROI-weighted fine-tune
- learned selector model
- manual target editing

## Current Context

Current project already has:

- `phase2_real` Splatfacto pipeline with per-scene `output_tag`
- `splitfix` target-like heldout rewrite in scaffold inventory
- scene finalization and submission packaging flow
- ROI/provenance lab scaffolding for a small subset of scenes

Observed problems from current artifacts:

- leaderboard private score is stuck near `55.91240`
- current local heldout metric uses train masks and is not aligned with server full-frame scoring
- masked heldout can overestimate hard scenes by about `0.4` to `1.3` dB
- `no-mask` wins are real but too small to create a leaderboard jump
- current bad cases are concentrated in subsets of target views, not whole scenes

Implication:

Single-model tuning alone is unlikely to produce a breakthrough. The project needs a post-render selection layer that can rescue high-risk targets automatically.

## Alternatives Considered

### Option A: Keep Single Model and Tune Harder

Pros:

- smallest conceptual change
- easiest reproducibility story

Cons:

- current gains are too small
- still depends on weak local proxy
- likely ceiling below target ambition

### Option B: Hybrid Selector on Top of Current Base

Pros:

- biggest upside per unit of engineering
- targets exactly the subset of views where current model fails
- keeps current base renderer as safe fallback
- fully automatic and competition-safe

Cons:

- adds decision logic and more artifacts to validate
- requires new compare workflow

### Option C: New Backbone or Heavy Appearance Model

Pros:

- highest theoretical upside

Cons:

- too much risk for current timeline
- larger reproducibility and compute burden
- easier to lose weeks before reliable signal

Recommendation: Option B.

## Recommended Approach

Keep current `phase2_real` outputs as `base` candidate. Add a hybrid target selector layer after render time:

`target analyzer -> candidate generator -> proxy evaluator -> decision table -> selector -> finalizer`

This design keeps training mostly stable while allowing per-target rescue behavior where the base model is weak.

## Architecture

### Base Renderer

- use current best `phase2_real` scene policy as baseline
- keep per-scene `output_tag` support
- do not replace current finalization path

### Candidate Generator

For every target view class under evaluation, generate these candidate methods:

1. `base`
   - current Splatfacto render
2. `nearest`
   - copy nearest train image, resize to target size
3. `blend2`
   - weighted blend of two nearest train images
4. `warp`
   - light geometric warp from nearest train image, only when geometry confidence is high enough

Candidate generator must stay simple first. If one method is weak, selector should reject it rather than making the method smarter immediately.

### Selector

- choose output per target, not per scene
- apply only rule-based decisions learned from heldout-hard evaluation
- default to `base` when no fallback method clearly wins

### Finalizer

- emit standard competition folder structure
- preserve existing filename, scene name, and size validation
- record which method was chosen for each target in reports

## Proxy Evaluation Design

Hybrid selection must not trust current masked heldout metric as main signal.

Each scene gets a new proxy evaluation stack built from train frames:

1. `full-frame heldout`
   - main metric closest to server scoring
2. `target-hard heldout`
   - heldout subset chosen to resemble difficult test poses
3. `tower ROI`
   - crop around BTS tower to measure thin structures, cables, panels, and poles

All candidate methods must be compared on the same heldout-hard set:

- `base`
- `nearest`
- `blend2`
- `warp`

Selection logic:

- promote candidate if it wins full-frame clearly
- also allow promote when it wins ROI clearly and full-frame drop stays under a safe threshold
- reject candidate if it only wins small crops but harms full-frame too much
- reject candidate if wins are isolated and not stable for a target class
- reject `warp` when geometry confidence is low
- reject fallback for targets far from train coverage or with high parallax and occlusion risk

Initial `Phase A` thresholds:

- full-frame clear win: `PSNR +0.10 dB` or `SSIM +0.0020`, with `LPIPS-proxy` not worse by more than `0.0010`
- ROI clear win: `ROI PSNR +0.20 dB` or `ROI SSIM +0.0030`
- safe full-frame loss ceiling for ROI-driven promote: `PSNR drop <= 0.10 dB`, `SSIM drop <= 0.0020`, and `LPIPS-proxy` not worse by more than `0.0010`
- unsafe regression: anything worse than the safe full-frame loss ceiling

## Target Classes and Decision Table

Proxy output is not just aggregate metrics. It must emit a decision table.

Decision table responsibilities:

- define target classes based on pose similarity and risk
- state which classes must keep `base`
- state which classes may use `nearest`
- state which classes may use `blend2`
- state which classes may use `warp`
- store gate thresholds for each class

Minimum initial target features:

- nearest train translation distance
- nearest train viewing angle difference
- nearest train rank gap between top candidates
- hard-risk flag from ROI or coverage heuristics

Initial class examples:

- `near_low_parallax`
- `near_medium_risk`
- `near_high_risk`
- `far_or_sparse`

Test-time rule:

Selector only applies the learned decision table. It must not inspect private leaderboard output or require manual per-target adjustment.

Initial `warp` gate for `Phase A`:

- nearest train view angle difference must be `<= 10` degrees
- target must belong to a `near_*` class
- `warp` is disallowed for any target already classified as `far_or_sparse`

## Phase A Scope

First implementation phase must stay narrow and produce signal fast.

Included in `Phase A`:

1. add full-frame heldout metric beside current masked metric
2. add heldout-hard scoring from target pose similarity
3. implement minimal `nearest`, `blend2`, and `warp` candidate methods
4. implement one compare runner that outputs metrics and decision table
5. implement final scene selection path that can choose between `base` and fallback methods

Not included in `Phase A`:

- retraining current backbone
- ROI-weighted fine-tune
- advanced blending with many views
- any learned quality classifier
- any manual scene-specific target list

## Scene Order

Work only on highest-upside scenes first:

1. `hni0131_private`
2. `hni0265_private`
3. `hcm0254_private`
4. `hcm0276_private`

Only expand beyond these if one fallback method shows clear value on the first two scenes.

## File and Script Plan

Expected first-phase additions:

- one script or module to compute full-frame plus heldout-hard comparisons
- one script or module to generate fallback candidates
- one script or module to build decision tables
- one extension to finalization flow so chosen target outputs can replace base outputs cleanly

Expected first-phase updates:

- validation metric path so masked and full-frame heldout metrics can coexist
- ROI manifest usage so the same ROI is used for every compared candidate
- report format so selection provenance is visible

The implementation should prefer standalone utilities over large edits to training code.

## Testing

Required tests:

1. unit test for heldout-hard scoring
2. unit test for target class assignment
3. unit test for gate and decision table logic
4. integration test for candidate generation and per-target selection
5. regression test proving `base` remains unchanged when no fallback wins
6. packaging test proving final output still matches submission format

Manual checks:

- visual compare sheet for `base` vs fallback on heldout-hard ROI
- scene report listing which targets switched away from `base`

## Success Criteria

`Phase A` succeeds when all are true:

1. at least one fallback method beats `base` on `hni0131_private` with either clear full-frame gain or clear ROI gain without unsafe full-frame loss
2. selector runs end to end without manual intervention
3. final mixed submission can be built with provenance showing chosen method per target

`Phase A` fails fast when all are true:

1. fallback methods do not beat `base` on first two focus scenes
2. gains are too isolated or unstable to define safe target classes
3. decision table collapses into mostly `base`

If `Phase A` fails, effort should move to ROI-focused fine stage on the worst scenes instead of deepening fallback complexity.

## Risks

- nearest-view fallback may improve tower detail but hurt geometry elsewhere
- `warp` can create artifacts when pose similarity looks close numerically but occlusion differs
- manual ROI coverage may still miss some failure modes
- more candidate outputs increase artifact management complexity

Risk controls:

- keep `base` as always-available fallback
- require shared heldout-hard set across all methods
- keep first rules conservative
- log chosen method per target for every submission build

## Recommendation

Build `Phase A` now on a new experimental branch. Do not spend more GPU on ordinary `phase2_real` sweeps until hybrid proxy evaluation is in place.
