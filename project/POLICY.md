# Operating and anti-loop policy

<!-- LONG_TASK_POLICY: human-execution-over-15-minutes -->
<!-- PUBLIC_EVIDENCE_POLICY: required-before-experiment -->
<!-- GOAL_DRIVEN_POLICY: reproducible-score-80-plus -->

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
12. Codex must not execute a command or workflow estimated to take more than 15 minutes. It must hand the complete execution package to the user.
13. Codex must never assume a handed-off outcome or update result/progress state without user-provided execution evidence.

## Permanent 80+ objective and autonomous research duty

The primary optimization objective is a stable, reproducible competition evaluation score of at least `80`, with reconstruction quality preserved and no material regression in any available score component or protected failure case. This objective remains active until verified by reproducible official evaluation evidence; a local PSNR, proxy, single-scene gain, or unverified leaderboard value cannot complete it.

The project is goal-driven, not experiment-driven. On optimization and research tasks, Codex acts as an autonomous research engineer: it loads the harness, identifies and ranks the current evidence-backed bottleneck, independently searches current primary literature and official implementations targeted at that cause, generates falsifiable hypotheses, selects the smallest high-impact test, and advances the next safe in-scope step without waiting for the user to supply ideas. Every action must either improve the probability of reaching `80+`, reduce uncertainty about a ranked bottleneck, or eliminate part of the search space. Work that does none of these is out of scope.

Until the objective is verified, repeat this loop:

1. analyze retained public and official evaluation evidence;
2. identify and rank the dominant unresolved bottleneck by likely weighted-score impact;
3. research targeted current methods and their official implementations;
4. form a causal, falsifiable hypothesis and compare it with all experiment and decision history;
5. design the smallest meaningful experiment with hard success and kill gates;
6. validate matched quantitative, native-scale, provenance, runtime, and storage evidence;
7. update the same experiment row and every affected canonical conclusion;
8. revise the bottleneck model and continue.

The loop pauses only when the objective is verified, a required action exceeds the 15-minute execution boundary and awaits user evidence, required authority or data is missing, or no evidence-supported experiment exists. In the last case, Codex continues safe read-only diagnosis and targeted research rather than inventing or running a weak experiment. Autonomy never overrides competition rules, experiment approval, user scope, or the prohibition on inferred results.

## Public-result-first optimization

Before proposing a modeling or quality experiment, Codex must analyze all retained public-test and leaderboard evidence that is comparable to the intended baseline. Start with aggregate and per-frame full-frame metrics, then examine perceptual/structural metrics, BTS/ROI metrics, sharpness, pose or coverage relationships, native-resolution artifacts, frame wins/losses, and provenance. Rank recurring failure modes by likely score impact and affected-frame frequency. If leaderboard exports, official normalization, or per-frame evidence are unavailable, record that limitation and do not invent conclusions about them.

Every proposal must explicitly document the complete reasoning contract in its existing registry fields:

1. **Baseline:** Put the quantitative public observation, affected frames/regions, frequency or score impact, and evidence path or hash in `baseline`.
2. **Hypothesis:** State the specific causal and falsifiable failure mode in `hypothesis`, not a method-only claim such as “method X may improve quality.”
3. **Supporting evidence:** Put the relevant public evidence paths or hashes, closest experiment IDs/findings, primary paper or implementation sources, and intended output paths in `evidence`; literature alone is insufficient. Use `reopen_evidence` as well when reopening a closed direction.
4. **Novelty:** Use `novelty` to contrast the proposed mechanism with the measured causes and verdicts of every closest completed or closed experiment.
5. **Expected impact:** Use `change` to name the score components, failure clusters, frames, or BTS regions that should improve if the hypothesis is correct, how this reduces the measured gap toward `80+`, and why its expected impact exceeds the closest rejected approaches.
6. **Success criteria:** Use `success_gate` and `kill_gate` for numeric, same-frame outcomes that confirm or contradict the hypothesis while protecting the other available score components.

The success and kill gates must measure the named failure mode on the same public frames as well as the full competition components available locally. An experiment cannot be approved merely because a paper is newer, a method is popular, or a nearby knob has not yet been swept. Public evidence narrows the search space; it does not authorize target-ground-truth leakage, post-hoc ROI selection, or hidden-test inference.

Every proposal must explicitly state why it has a higher probability of advancing the `80+` objective than each closest rejected approach. If the expected improvement is merely incremental and does not address a ranked dominant failure, do not propose it.

## 70–80 candidacy gate

The project must not register, approve, rent compute for, or implement a new quality method when its evidence supports only a small local improvement or a paper-level benchmark claim. Before a new proposal, the evidence package must include: (a) a direct or tightly matched result on the same aerial/BTS failure class, (b) a quantitative mechanism-to-metric argument showing a plausible route above `70` and preferably `75–80`, (c) a reproducible evaluation mapping or an explicit reason the official-score mapping is unavailable, and (d) a bounded cost and hardware plan. If these conditions are absent, continue read-only diagnosis and literature research; do not invent a low-confidence experiment to fill the queue. A method that merely clears the local `+.20 dB` gate is not sufficient evidence for the 70–80 objective.

The official contest brief defines `PSNR_norm = clamp(PSNR/PSNR_max, 0, 1)` and scene score as `0.4*(1-LPIPS) + 0.3*SSIM + 0.3*PSNR_norm`. The verified EXP-026/027 official result proves `PSNR_max=50`; leaderboard score is `100 * mean(scene_score)` over every required scene, and missing or extra scenes invalidate scoring. Every future proposal must use this exact weighting and normalization and provide scene-disjoint or cross-scene evidence. Exact organizer LPIPS/SSIM implementation details remain unpublished, so local score estimates must identify their metric implementation. A single-scene PSNR gain cannot establish a 70–80 path.

Paid-compute rule: no cloud/server rental, external GPU reservation, or other paid execution is allowed unless the candidate first passes this evidence gate, or the user explicitly approves it as a speculative research experiment with a numeric maximum spend, scope, and kill criteria recorded in the experiment row and decision log. Silence, general autonomous-research approval, or a paper's benchmark result does not constitute paid-compute approval.

## Human-in-the-loop execution boundary

Before execution, Codex estimates expected wall-clock time. A command or connected workflow estimated at more than 15 minutes is user-executed, even when it is technically safe and already approved.

The handoff must include:

- the purpose of the work;
- the expected runtime and the basis for the estimate;
- complete copy-paste CLI commands or a repository script;
- all required arguments, environment variables, input paths, and prerequisites;
- CPU, RAM, GPU, VRAM, disk, and network requirements that materially apply;
- expected output paths and the artifacts/logs/metrics the user must return;
- safe resume, overwrite, and failure behavior when relevant.

Codex may prepare or repair the command/script when that preparation itself stays within the limit, but it must stop before the long execution. Handing off a command is not evidence that it started or completed.

Until the user returns actual logs and artifacts, Codex must not:

- run the long command automatically;
- set an experiment to `running`, `succeeded`, `failed`, `saturated`, or `invalid` merely because it was handed off;
- invent metrics, artifact paths, completion times, or qualitative outcomes;
- update status, progress, decisions, or recommendations as though execution occurred.

After results arrive, Codex verifies that the command, configuration, baseline, frame set, hashes, and outputs match the registered work. Only verified evidence may drive metric comparison, experiment closeout, decision changes, progress updates, cleanup, or next-step recommendations.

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

For user-executed long work, remain `approved` after command handoff. Change to `running` only from user-provided evidence that execution actually began, or directly to the verified final status when completed evidence is returned.

Before approval, a new row must contain:

- a unique `EXP-NNN` ID;
- one falsifiable hypothesis;
- a precise change from the closest prior experiment;
- exact scene/split/baseline scope;
- numeric success and kill gates;
- a novelty statement explaining why closed evidence does not already answer it;
- an explicit approval reference formatted `human:<decision or message reference>`;
- intended evidence paths.

The proposal fields must collectively contain all six public-result-first answers above. The harness requires the corresponding executable fields for `approved` and `running` rows.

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
