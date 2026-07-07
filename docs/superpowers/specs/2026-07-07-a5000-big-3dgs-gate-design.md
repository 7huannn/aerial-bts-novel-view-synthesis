# A5000 Big 3DGS Gate Design

## Goal

Design a local-first experiment gate for a new big-3DGS branch before spending money on A5000 rental time.

Primary priorities:

1. Prove the new experiment branch works locally on the RTX 4060 Laptop 8 GB.
2. Rent A5000 only after the local smoke gate passes.
3. Use A5000 to test the true maximum practical big-3DGS configuration that fits in 24 GB VRAM.
4. Run public proof on `hcm0031_public` before any private scene training.
5. Keep final submission mixed: promote only scenes whose candidate beats the locked baseline.

The local RTX 4060 smoke test is not expected to prove leaderboard quality. It proves that branch construction, Nerfstudio flags, render/eval plumbing, metrics, and artifact logging work before server rental.

## Current Evidence

Current repo evidence shows:

- private leaderboard score is stuck near `55.91240`
- `splitfix` / `nomask-splitfix` are real local improvements over plain `phase2-aa-30k`
- public `hcm0031_public` target PSNR barely moves from `phase2-aa-30k` to `phase2-aa-50k`
- `aa-bilateral` is weaker at short runs and unstable on 8 GB VRAM
- simple `nearest`, `blend2`, and `warp` fallback methods lost badly to base
- ROI Stage B did not beat the baseline and caused a full-frame drop on `hni0131_private`

Implication:

More local 4060 tuning of the current branch is unlikely to create a large jump. But A5000 should not be used to debug basic branch defects. The right sequence is a tiny local smoke test first, then an A5000 smoke test, then a full public proof only if both smoke gates pass.

## Alternatives Considered

### Option A: Rent A5000 Immediately

Pros:

- fastest path to trying the real 24 GB configuration
- avoids spending local time on a reduced profile

Cons:

- server time may be wasted on command, render, eval, or artifact bugs
- unsupported Nerfstudio flags would fail after rental starts
- basic reproducibility issues would be debugged on paid hardware

Decision: reject.

### Option B: Local 4060 Smoke Then A5000 Smoke

Pros:

- cheapest way to validate branch mechanics
- catches invalid flags and broken render/eval paths before rental
- keeps the A5000 run focused on capacity, not basic plumbing
- still allows the A5000 config to differ from the reduced local config

Cons:

- local smoke cannot prove final A5000 memory behavior
- local profile may need reduced capacity to fit 8 GB VRAM

Decision: recommended.

### Option C: Stay Entirely Local

Pros:

- no rental cost
- uses the current reproducible environment

Cons:

- cannot test the true 24 GB big-3DGS configuration
- current local pipeline appears near a quality plateau

Decision: reject for the next score-improvement branch.

### Option D: Try A Different Backbone Immediately

Pros:

- higher theoretical upside if big 3DGS does not move quality

Cons:

- higher setup risk
- harder to compare fairly against current run artifacts
- still needs the same smoke gate discipline

Decision: defer until the A5000-size big-3DGS config is unsupported, unstable, or fails cleanly.

## Recommended Flow

Run four gates in order.

### Gate 1: Local RTX 4060 Smoke

Run a tiny smoke test on `hcm0031_public` using the maximum practical reduced big-3DGS profile that can still launch on the RTX 4060 Laptop 8 GB.

Configuration:

- scene: `hcm0031_public`
- iterations: `1000` to `2000`
- hardware: local RTX 4060 Laptop 8 GB
- output tag: explicit local smoke tag such as `phase2-local-big-smoke-2k`
- profile: reduced but still new high-capacity profile, not just the old `phase2-aa-30k` command

This gate answers:

1. Can the new big-3DGS experiment branch launch at all?
2. Are the Nerfstudio / Splatfacto flags valid in the current environment?
3. Can a reduced high-capacity profile run for `1000` to `2000` iterations on RTX 4060 without crashing?
4. Can it produce valid train, heldout, and target renders?
5. Do renders match manifest image count, names, and dimensions?
6. Are command logs, configs, checkpoints, metrics, and run artifacts saved clearly enough to reproduce the run?
7. Does compare/report machinery work against locked `phase2-aa-30k` / `phase2-aa-50k` baselines?

If this gate fails because of code, command construction, render, eval, or artifact issues, fix those locally. Do not rent A5000 yet.

### Gate 2: A5000 Smoke

After local smoke passes, rent A5000 and run a tiny smoke test on `hcm0031_public` using the true maximum practical big-3DGS configuration for 24 GB VRAM.

Configuration:

- scene: `hcm0031_public`
- iterations: `1000` to `2000`
- hardware: A5000 24 GB
- output tag: explicit A5000 smoke tag such as `phase2-a5000-big-smoke-2k`
- profile: true A5000-size configuration, not the reduced 4060 profile

This gate checks:

- the 24 GB config does not OOM
- the 24 GB config uses supported flags
- train, render, eval, and compare all complete
- artifacts are reproducible from saved commands

If the A5000 max-practical config fails because it is unsupported, unstable, or does not fit in 24 GB VRAM, record the failure clearly and do not rerun the old pipeline as a substitute.

### Gate 3: A5000 Public Proof

Only after A5000 smoke passes, run a full public proof on `hcm0031_public`.

Compare against current public baselines:

- `phase2-aa-30k`
- `phase2-aa-50k`

Promotion threshold:

A public candidate passes only when:

- target LPIPS-proxy does not worsen by more than `0.0010`
- target PSNR improves by at least `+0.20 dB` or target SSIM improves by at least `+0.0030`

If the full public proof misses this gate, stop before private training.

### Gate 4: Private Focus Scenes

Only after the public target metric gate passes, train private focus scenes.

Initial private order:

1. `hcm0249_private`
2. `hcm0276_private`
3. `hni0265_private`

Compare each candidate against that scene's locked final tag from the current final manifest.

Private promotion threshold per scene:

A private candidate passes only when:

- heldout full-frame LPIPS-proxy does not worsen by more than `0.0010`
- heldout full-frame PSNR improves by at least `+0.20 dB` or heldout full-frame SSIM improves by at least `+0.0030`

ROI metrics can support a decision, but they cannot override a clear full-frame regression.

## Architecture

Keep existing import, scaffold, COLMAP export, render-eval, and finalization code as the stable base.

Add an experiment layer that can run the same branch in two hardware profiles:

- local smoke profile: maximum practical reduced big-3DGS config for RTX 4060 8 GB
- A5000 profile: maximum practical big-3DGS config for A5000 24 GB

The experiment layer records:

- resolved train command
- hardware profile
- Nerfstudio method and flags
- config path
- checkpoint path
- render output roots
- validation metrics
- compare reports against locked baselines

Every candidate must use a new output tag. The runner must not overwrite existing `phase2-aa-*` artifacts.

## Components

### Profile Discovery

Before hard-coding the big profile, inspect the installed Nerfstudio environment.

Record:

- CUDA and GPU name
- `torch` CUDA availability
- `gsplat` probe result
- `ns-train --help`
- available Splatfacto or 3DGS options relevant to capacity

Candidate knobs may include:

- larger Splatfacto preset if present
- more Gaussians or less aggressive culling if exposed
- higher resolution if memory allows
- disabled local 4060 safety limits only on A5000
- built-in alternative 3DGS method if easy to launch

### Local Smoke Runner

Purpose:

- prove branch mechanics locally
- validate command construction
- validate render/eval/compare paths
- validate artifact logging

The local smoke runner should prefer robustness over quality. It may reduce capacity to fit 8 GB, but it must still exercise the new branch and not merely duplicate the old baseline command.

### A5000 Smoke Runner

Purpose:

- verify the true 24 GB profile launches and renders before full training
- catch OOM or unsupported flag issues early

This runner uses the same experiment branch and artifact layout as the local smoke runner, but with the A5000 hardware profile.

### Public Proof Runner

Purpose:

- run the first quality-bearing proof on public target ground truth
- compare against `phase2-aa-30k` and `phase2-aa-50k`
- decide whether any private training is justified

### Mixed Finalization

Final output remains scene-level mixed selection.

Rules:

- every scene defaults to the locked final tag from the current final manifest
- only passing A5000 scenes switch to the A5000 candidate tag
- final validation must check image count, names, dimensions, and per-scene provenance

## Data Flow

1. Discover local environment and available flags.
2. Build local reduced big-3DGS profile.
3. Run `hcm0031_public` local smoke for `1000` to `2000` iterations.
4. Render train, heldout, and target locally.
5. Validate output count, names, dimensions, metrics, command logs, configs, checkpoints, and reports.
6. Fix local branch issues until the local smoke gate passes.
7. Rent A5000 only after local smoke passes.
8. Discover A5000 environment and available flags.
9. Build true A5000-size big-3DGS profile.
10. Run A5000 smoke on `hcm0031_public` for `1000` to `2000` iterations.
11. Validate A5000 smoke artifacts and renders.
12. Run full A5000 public proof only after A5000 smoke passes.
13. Continue to private focus scenes only after public target metrics pass the promotion gate.
14. Build mixed final policy from promoted private scenes only.
15. Finalize and package through existing submission checks.

## Error Handling

Fail early when:

- required source data or processed manifests are missing
- `ns-train`, CUDA, or `gsplat` probe fails
- requested profile flags are unsupported
- train crashes or OOMs
- render output count, names, or dimensions do not match the manifest
- validation metrics are missing
- command logs, configs, checkpoints, or run metadata are not saved
- a candidate run tries to reuse an existing output tag without explicit resume intent

Metric compare should mark a candidate as `reject` rather than failing when:

- target metrics exist but miss promotion thresholds
- LPIPS-proxy worsens beyond the gate
- ROI improves while full-frame regresses

## Stop Rules

Stop before renting A5000 if:

- the local 4060 smoke test cannot launch
- local smoke cannot complete `1000` to `2000` iterations
- local smoke cannot render valid train, heldout, and target outputs
- local render outputs do not match manifest count, names, or dimensions
- compare reports or artifact logging are broken

Stop on A5000 if:

- the 24 GB big config OOMs
- the 24 GB big config crashes
- the 24 GB big config uses unsupported flags
- A5000 smoke cannot produce valid renders
- A5000 smoke artifacts are not reproducible from saved commands

Do not run full A5000 public training before the A5000 smoke test passes.

Do not run private scenes before the full public proof passes.

Stop after public proof if:

- public target metrics do not beat the current public best by the threshold

Stop after private focus scenes if:

- no private focus scene passes the promotion gate
- gains appear only in masked or ROI metrics while full-frame metrics regress

## Fallback Logic

If local 4060 smoke fails because of code, command, render, eval, or artifact issues:

- fix the branch locally
- keep using tiny `hcm0031_public` smoke runs
- do not rent A5000 for debugging basic pipeline problems

If local smoke passes but the A5000 max-practical profile fails because it is unsupported, unstable, or does not fit in 24 GB VRAM:

- record the failure with command, stderr, config, and hardware metadata
- avoid rerunning the old pipeline as a substitute
- investigate another available method or backbone
- require that next branch to pass its own tiny smoke test first

Possible next branches after A5000 big-3DGS failure:

- another built-in Nerfstudio method
- another 3DGS variant exposed by the environment
- a new backbone family
- a better server-aligned quality proxy if public target behavior disagrees with local heldout

## Testing And Validation

Required validation:

1. Unit test command/profile construction without launching training.
2. Unit test local smoke gate checks.
3. Unit test A5000 smoke gate checks.
4. Unit test public and private promotion gates.
5. Regression test that mixed finalization keeps locked tags for rejected scenes.
6. Tiny local smoke run on `hcm0031_public` before any rental.
7. Tiny A5000 smoke run on `hcm0031_public` before full public training.
8. Full public compare report before any private A5000 training.

Manual review remains useful for tower details, but it is not a promotion gate by itself.

## Scope

Included:

- local RTX 4060 smoke gate
- A5000 smoke gate
- public-first full proof
- private focus-scene run only after public success
- profile discovery and documented train commands
- metric compare against locked controls
- mixed final policy update for passing scenes

Not included:

- manual editing of target images
- leaderboard-driven per-target hacks
- reviving nearest/blend/warp fallback logic
- using private ground truth or external scene data
- renting server time before local smoke passes
- using A5000 to debug basic branch plumbing

## Initial Scene Order

Run order:

1. `hcm0031_public` local smoke on RTX 4060
2. `hcm0031_public` A5000 smoke
3. `hcm0031_public` A5000 full public proof
4. `hcm0249_private`
5. `hcm0276_private`
6. `hni0265_private`

Only continue to other private scenes if one of the first three private scenes passes the gate.

## Expected Outcome

This design does not assume A5000 will reach `80+`. It creates the fastest honest test for whether larger 3DGS capacity can move the score beyond the current mid-50 plateau without spending server money on local-debuggable failures.

If the local gate fails, the immediate task is to fix branch mechanics locally. If the A5000 smoke gate fails, the next useful move is not rerunning the old pipeline; it is choosing a different method or backbone that can pass the same tiny smoke discipline.
