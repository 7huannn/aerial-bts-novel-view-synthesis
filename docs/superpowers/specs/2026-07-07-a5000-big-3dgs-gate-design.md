# A5000 Big 3DGS Gate Design

## Goal

Use one rented A5000 24 GB GPU cycle to test whether the project can earn a real score gain beyond the current mixed `phase2_real` submission.

Primary objectives:

1. Do not spend A5000 time rerunning branches that already failed locally.
2. Measure first on `hcm0031_public`, because it has target ground truth.
3. Try a higher-capacity 3DGS branch that was not practical on the local RTX 4060 Laptop 8 GB.
4. Expand to private scenes only after a public target metric gain appears.
5. Keep the final submission path mixed: promote only scenes whose candidate beats the locked baseline.

Success target for the first rental cycle:

- public target metrics improve clearly over current `phase2-aa-30k` / `phase2-aa-50k`
- at least one weak private scene improves on full-frame heldout without worsening LPIPS-proxy
- the result is reproducible through saved command logs and run artifacts

## Current Evidence

Current repo evidence shows:

- private leaderboard score is stuck near `55.91240`
- `splitfix` / `nomask-splitfix` are real local improvements over plain `phase2-aa-30k`
- public `hcm0031_public` target PSNR barely moves from `phase2-aa-30k` to `phase2-aa-50k`
- `aa-bilateral` is weaker at short runs and unstable on 8 GB VRAM
- simple `nearest`, `blend2`, and `warp` fallback methods lost badly to base
- ROI Stage B did not beat the baseline and caused a full-frame drop on `hni0131_private`

Implication:

The remaining plausible upside is not more local 4060 tuning. The next experiment should use A5000 capacity to test a model or training configuration that the current machine could not run safely, with an early public-scene kill gate.

## Alternatives Considered

### Option A: Re-run Current Phase 2 on A5000

Pros:

- lowest code risk
- confirms environment portability

Cons:

- unlikely to move score because the same branch already plateaus
- wastes rental time on known behavior

Decision: reject except for a very short environment smoke test.

### Option B: Conservative A5000 Sweep

Pros:

- modest risk
- stays close to current `phase2_real` runner
- useful if the rental window is short

Cons:

- likely small gains only
- public `30k -> 50k` already suggests iteration-only gains are weak

Decision: keep as fallback if the bigger branch cannot launch.

### Option C: Big 3DGS Gate

Pros:

- tests a genuinely new capacity regime
- still uses known COLMAP export and render-eval machinery
- has a clear public target gate before touching private scenes

Cons:

- requires checking which high-capacity options exist in the installed Nerfstudio environment
- may need small runner extensions for a new profile
- A5000 24 GB is stronger than local 8 GB but still not unlimited

Decision: recommended.

### Option D: New Backbone Family

Pros:

- highest theoretical upside

Cons:

- setup risk is high
- may consume the first rental cycle before producing comparable renders
- harder to compare fairly against current run artifacts

Decision: defer until Option C fails cleanly or the environment already exposes a ready-to-run method.

## Recommended Approach

Run an A5000-only gate with two phases.

Phase 0 is an environment and capability probe:

- verify CUDA, `torch`, `gsplat`, `nerfstudio`, and `ns-train`
- record `ns-train --help` and available methods/options
- confirm current `splatfacto` command can start on a tiny smoke run
- identify a high-capacity profile available in the environment, such as a bigger Splatfacto preset, larger Gaussian budget, higher resolution, or another built-in 3DGS variant

Phase 1 runs public proof:

- run `hcm0031_public` with the candidate A5000 profile
- render train, heldout, and target
- compare against current public baselines:
  - `phase2-aa-30k`
  - `phase2-aa-50k`
- continue only if target metrics improve clearly

Phase 2 runs private focus scenes:

- run only the weakest or highest-upside private scenes first:
  - `hcm0249_private`
  - `hcm0276_private`
  - `hni0265_private`
- compare against each scene's current final tag
- add the candidate to the mixed final policy only for scenes that pass the promotion gate

## Architecture

Keep existing import, scaffold, COLMAP export, render-eval, and finalize code as the stable base.

Add only an A5000 experiment layer:

- profile discovery: records the exact train command and supported flags
- candidate run tag: stores A5000 outputs under explicit tags such as `phase2-a5000-big-30k`
- compare reports: public target compare plus private full-frame heldout compare
- promotion policy: maps scene ids to either the locked final tag or the A5000 candidate tag

The runner should not overwrite existing `phase2-aa-*` artifacts. Every A5000 branch must use a new output tag.

## Components

### A5000 Profile

Defines the train command differences from current `phase2_real`.

The first implementation should discover available options before hard-coding assumptions. Candidate knobs may include:

- larger Splatfacto preset if present
- more Gaussians or less aggressive culling if exposed
- higher resolution or disabled local safety limits
- longer training only after public target improves
- built-in alternative 3DGS method if available and easy to launch

### Public Gate

Uses `hcm0031_public` because target ground truth exists locally.

Promotion threshold:

- target PSNR improves by at least `+0.20 dB`, or
- target SSIM improves by at least `+0.0030`, and
- target LPIPS-proxy does not worsen by more than `0.0010`

If the candidate misses this gate, stop the A5000 branch.

### Private Gate

Uses current final scene tags as controls.

Promotion threshold per scene:

- heldout full-frame PSNR improves by at least `+0.20 dB`, or
- heldout full-frame SSIM improves by at least `+0.0030`, and
- heldout LPIPS-proxy does not worsen by more than `0.0010`

ROI metrics can support a decision, but they cannot override a clear full-frame regression.

### Mixed Finalization

Final output remains scene-level mixed selection.

Rules:

- every scene defaults to the locked final tag from the current final manifest
- only passing A5000 scenes switch to the A5000 tag
- final validation must check image count, names, dimensions, and per-scene provenance

## Data Flow

1. Use existing processed manifests and COLMAP exports.
2. Run A5000 profile discovery and save the resulting command metadata.
3. Train candidate on `hcm0031_public`.
4. Render and evaluate public target.
5. If the public gate passes, train selected private focus scenes.
6. Render and evaluate private heldout and target.
7. Compare candidate metrics against locked controls.
8. Build a mixed policy from promoted scenes only.
9. Finalize and package through existing submission checks.

## Error Handling

The A5000 run should fail early and loudly when:

- required source data or processed manifests are missing
- `ns-train` or CUDA probe fails
- the requested high-capacity profile flag is not supported
- public target ground truth is unavailable
- render output count or image size does not match the manifest
- a candidate run tries to reuse an existing output tag without explicit resume intent

Metric compare should mark a candidate as `reject` rather than failing when:

- target metrics exist but miss promotion thresholds
- LPIPS-proxy worsens beyond the gate
- ROI improves while full-frame regresses

## Testing And Validation

Required validation:

1. Unit test command/profile construction without launching training.
2. Unit test public and private promotion gates.
3. Regression test that mixed finalization keeps locked tags for rejected scenes.
4. Smoke run on `hcm0031_public` with a tiny iteration count before full rental run.
5. Full public compare report before any private A5000 training.

Manual review remains useful for tower details, but it is not a promotion gate by itself.

## Scope

Included:

- A5000 profile discovery and documented train commands
- public-first candidate run
- private focus-scene run only after public success
- metric compare against locked controls
- mixed final policy update for passing scenes

Not included:

- manual editing of target images
- leaderboard-driven per-target hacks
- reviving nearest/blend/warp fallback logic
- using private ground truth or external scene data
- committing to an expensive multi-day rental before the public gate passes

## Initial Scene Order

Run order:

1. `hcm0031_public`
2. `hcm0249_private`
3. `hcm0276_private`
4. `hni0265_private`

Only continue to other private scenes if one of the first three private scenes passes the gate.

## Stop Rules

Stop immediately if:

- public target metrics do not beat the current public best by the threshold
- A5000 profile cannot produce valid renders after a smoke run
- candidate artifacts are not reproducible from saved commands

Stop after private focus scenes if:

- no private focus scene passes the promotion gate
- gains appear only in masked or ROI metrics while full-frame metrics regress

## Expected Outcome

This design does not assume A5000 will reach `80+`. It creates the fastest honest test for whether larger 3DGS capacity can move the score beyond the current mid-50 plateau.

If the public gate fails, the conclusion is useful: the bottleneck is likely not local GPU capacity or iteration budget. The next branch should then investigate a different method family or a better server-aligned quality proxy before renting more compute.
