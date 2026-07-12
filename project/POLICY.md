# Operating and anti-loop policy

This policy applies to Codex. “Experiment” means any training run, quality render intended to compare methods, model/data/evaluator/calibration change, checkpoint refinement, selection strategy, or strategy implementation whose purpose is to affect quality or score.

## Non-negotiable rules

1. Repository truth beats chat history. Codex loads and reads the complete harness before every task.
2. Search the experiment registry and decision log before proposing or implementing an experiment.
3. One hypothesis gets one stable experiment ID and one registry row. Update that row through its lifecycle; do not create result documents.
4. A failed, saturated, invalid, succeeded, or mechanics-only experiment cannot be executed again.
5. Renaming a profile, changing a seed/checkpoint, training longer, or sweeping a nearby hyperparameter is the same direction unless the causal hypothesis changes materially.
6. No run may start unless `python scripts/project_harness.py gate EXP-ID` prints `ALLOWED`.
7. No private/server/full-dataset escalation before a preregistered public/local pilot passes.
8. Local PSNR alone cannot promote a candidate. Full-frame, perceptual/structural, BTS/ROI, native-scale, provenance, runtime, and storage evidence are required in proportion to the claim.
9. Never use external scene data, infer hidden test ground truth, or manually edit individual submission images.
10. Generated reports do not become project conclusions until the canonical registry/status/decision log is updated.
11. A task is not complete until Codex has updated every affected canonical context file and run the harness check.

## Experiment lifecycle

Allowed statuses in `EXPERIMENTS.tsv`:

- `proposed`: written but not authorized; gate blocks.
- `approved`: explicit human approval and complete gates exist; gate allows.
- `running`: execution began; gate allows resume of the exact registered run.
- `succeeded`: passed its predefined gate; rerun blocks.
- `failed`: valid run failed quality gate; rerun blocks.
- `saturated`: gains are too small to justify continuation; rerun blocks.
- `invalid`: evidence cannot support a quality conclusion; rerun blocks unless a new experiment fixes the specific validity defect.
- `mechanics_only`: smoke proves execution only; no quality claim and no automatic escalation.
- `cancelled`: abandoned before valid evidence; blocks identical reruns until a new reason is approved.

Before approval, a new row must contain:

- a unique `EXP-NNN` ID;
- one falsifiable hypothesis;
- a precise change from the closest prior experiment;
- exact scene/split/baseline scope;
- numeric success and kill gates;
- a novelty statement explaining why closed evidence does not already answer it;
- an explicit approval reference formatted `human:<decision or message reference>`;
- intended evidence paths.

## Reopening a closed direction

Reopening requires all of the following:

1. `reopen_of` references the closed experiment IDs.
2. `reopen_evidence` identifies new contradictory evidence or a representation/supervision change that invalidates the old causal conclusion.
3. The change is more than budget, seed, checkpoint, loss weight, crop size, downscale, culling, or a renamed profile.
4. A single bounded pilot and hard stop are preregistered.
5. A human explicitly approves the reopen after seeing the prior verdict.

If any field is missing, the proposal is blocked. “Might help,” “worth trying,” and literature performance on another dataset are not reopening evidence.

## Standard promotion gate

Unless a stricter experiment-specific gate is registered, a challenger must:

- use the same scene, frame IDs, image geometry, metric implementation, and render-set hashes as its baseline;
- improve the primary full-frame metric rather than only a crop;
- show no material regression in SSIM/perceptual metric;
- show a meaningful BTS/ROI improvement on predefined ROIs;
- survive native-resolution visual review for wires, antenna edges, floaters, ghosting, sky, and background;
- stay within declared VRAM/runtime/storage limits;
- record failures as well as wins.

Metrics from `production_all_images` are in-sample diagnostics and can never satisfy a model-selection gate.

## Work classification

- Read-only investigation, tests, documentation maintenance, bug fixes that preserve quality semantics, and adapter implementation may proceed without an experiment ID.
- Running the adapter on a smoke fixture is allowed only when it cannot generate a quality claim and does not train.
- Training, comparative rendering, evaluation changes, model-selection changes, data/split/calibration changes, submission generation, or server execution require the relevant approval described here and in `RUNBOOK.md`.

## Required closeout

For every executed experiment, update its existing TSV row before handoff:

- `result` with concise factual outcome;
- `metrics` with comparable numbers and units;
- `verdict` with the causal learning;
- final `status`;
- `evidence` with paths that resolve or an explicit retained-log/cleanup reference.

Then update `STATUS.md` if current state or priority changed, and append `DECISIONS.md` if the result opens, closes, or promotes a direction. A run without writeback is incomplete and must not be followed by another run.
