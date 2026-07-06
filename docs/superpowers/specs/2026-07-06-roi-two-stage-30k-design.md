# ROI Two-Stage 30k Design

## Goal

Build the next highest-upside path after the lightweight hybrid fallback failed on heldout-hard.

Primary objective:

1. Stop spending time on fallback methods that already lost badly to `base`.
2. Push real quality gains on thin BTS structure by adding a true fine-stage.
3. Keep selection grounded in full-frame heldout plus tower ROI, not masked local metrics.
4. Focus only on the two worst high-upside private scenes first:
   - `hni0131_private`
   - `hni0265_private`

Success target for this phase:

- create a branch that can produce a materially stronger local proxy than current `phase2-aa-splitfix-30k` / `phase2-aa-nomask-splitfix-30k`
- if that proxy does not move clearly, stop early and pivot again instead of burning more submissions

## Why This Direction

Current evidence:

- private leaderboard is stuck around mid-50s
- masked heldout was inflating confidence and is no longer trusted
- simple `nearest`, `blend2`, and `warp` fallbacks lost clearly on shared heldout-hard for both `hni0131_private` and `hni0265_private`
- the likely remaining failure mode is still real model weakness on tower, cable, antenna, and occlusion detail

Implication:

The next non-cosmetic move is not more selector logic. It is a real train-time intervention that concentrates gradient on the tower region without throwing away the current full-frame base.

## Recommended Approach

Use a two-stage pipeline:

1. Stage A:
   - reuse current best full-frame `30k` base run as control and as checkpoint source
2. Stage B:
   - fine-stage from that checkpoint on a crop-based tower dataset
   - keep evaluation on original full-frame manifest

This is the shortest path that adds real supervision pressure on thin structures while preserving base geometry and background from the existing full-frame run.

## Base Controls

- `hni0131_private` base control: `phase2-aa-splitfix-30k`
- `hni0265_private` base control: `phase2-aa-nomask-splitfix-30k`

These controls stay frozen for compare. New runs must be judged against them, not against masked metrics and not by visual crop alone.

## Stage B Fine-Stage Design

### Input Checkpoint

Stage B starts from the final checkpoint of the chosen base run:

- `.../nerfstudio_models/step-000029999.ckpt`

`ns-train splatfacto --help` confirms the repo environment supports:

- `--load-checkpoint`
- `--load-dir`
- `--load-step`

So there is no need to hack a resume path.

### Training Data

Stage B does not use the original full-frame train export directly.

It uses a new derived dataset:

- only selected train frames
- cropped around tower ROI
- adjusted intrinsics for the crop
- filtered sparse tracks consistent with the crop

This keeps the world geometry consistent while concentrating supervision on tower pixels.

### Frame Selection

Do not use all train frames in Stage B.

Select a target-focused subset from train frames using pose similarity to:

- all target views
- the hardest heldout frames

Initial rule:

- rank train frames by nearest-pose score to target views
- keep a compact subset with enough viewpoint coverage
- cap the subset instead of dumping all `185-216` train frames back in

Stage B should emphasize relevant poses, not recreate Stage A.

### Crop Policy

Use scene ROI from `optimize/roi_manifest.json`.

For each selected train frame:

- crop image to tower ROI
- crop mask to same ROI if masks are used
- shift `cx`, `cy` by crop offset
- keep `fx`, `fy`
- keep pose unchanged

The crop dataset is only for Stage B training. Final render/eval still uses full target cameras at original size.

## Evaluation Policy

All promotion decisions must use the new proxy stack:

1. full-frame heldout
2. tower ROI heldout
3. per-frame inspection reports

Promotion rule:

- promote if full-frame wins clearly
- or promote if ROI wins clearly and full-frame loss stays within the safe bound

Reject if:

- ROI looks better but full-frame drops hard
- gains are unstable across heldout frames
- improvement exists only on one or two crops

## Scope

Included:

- add ROI manifest coverage for `hni0265_private`
- build crop export path for Stage B
- add fine-stage runner that loads checkpoint from Stage A
- render/eval fine-stage outputs on full-frame heldout and target
- compare against current control with existing ROI quality lab

Not included:

- new fallback selector work
- new model family
- learned ROI detector
- manual per-target edits
- public leaderboard-driven scene-specific tuning

## Output Tags

Use explicit tags so control and fine-stage are easy to compare.

Initial naming:

- `hni0131_private`:
  - control: `phase2-aa-splitfix-30k`
  - fine-stage candidate: `phase2-aa-roi-stageb-30k`
- `hni0265_private`:
  - control: `phase2-aa-nomask-splitfix-30k`
  - fine-stage candidate: `phase2-aa-nomask-roi-stageb-30k`

## Decision Gate

This phase is only worth continuing if at least one of `hni0131_private` or `hni0265_private` shows:

- clear full-frame heldout gain
or
- clear ROI gain with safe full-frame regression

If both scenes fail that gate, the branch should be considered a dead end and not rolled into final submission logic.
