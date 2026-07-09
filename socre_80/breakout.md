# BREAKOUT

## Objective
Push score from 55 to 80+ by maximizing BTS fidelity first.
Background quality is secondary unless it damages BTS score proxy.

## Hard Thesis
The current failure mode is not lack of GPU.
It is wrong capacity allocation:
- too much capacity on easy background
- not enough densification / geometry quality on BTS
- agents are looping because they skip code+experiment audit

## Non-Negotiables
- No blind refactor.
- No rerun unless one of: data, code path, loss, metric, or renderer changed materially.
- No proposal is allowed without file/function evidence.
- No full run before a smoke run passes promotion gates.
- Every experiment must predict why score should move.

## Mandatory Audit Before Any Change
Agent must output these sections first:
1. Files read
2. Functions/classes touched
3. Existing experiments already covering similar ideas
4. Why previous attempts failed
5. Exact hypothesis for this run
6. Expected score delta
7. Kill criteria

If any section is missing, stop and do not code.

## Chosen Direction
Stay on Splatfacto/gsplat.
Do NOT migrate to a full new stack first.
Main branch:
- splatfacto-big
- absgrad / AbsGS-style densification
- lower alpha cull threshold
- disable continue-cull post densification
- scale regularization on
- BTS ROI masks
- ROI crop sampling
- ROI perceptual/depth losses
- final anti-aliased render only after BTS sharpness improves

## Training Stages

### Stage Global
Goal: stable global scene and reliable geometry.
Acceptance:
- no pose drift
- background stable
- BTS not worse than baseline in early ROI proxy

### Stage BTS-Focus
Goal: transfer capacity toward BTS.
Rules:
- at least 50% of training batches must include BTS crops
- densification threshold is stricter inside BTS ROI
- pruning/culling is more conservative inside BTS ROI
- perceptual and edge losses are weighted higher in BTS ROI

### Stage Geometry Rescue
Enable only if BTS remains blurry.
Actions:
- confidence-aware depth regularization on BTS ROI
- trim large Gaussians hurting object boundaries
- inspect cross-view inconsistency on BTS

### Stage Final
Apply antialiased rendering / Mip-style options only after BTS proxy improves.

## Promotion Gates
A smoke run is promoted only if all are true:
- ROI LPIPS improves
- ROI DISTS improves
- CLIP-on-BTS or task proxy improves
- human side-by-side confirms BTS sharper
- no significant regression on global image

If not, stop the branch.

## Kill Conditions
Stop the experiment immediately if:
- it repeats an already-tested idea
- it changes 3+ components at once
- it improves background only
- it cannot explain why BTS should sharpen
- it lacks before/after ROI diagnostics

## Required Deliverables Per Experiment
- diff summary
- config diff
- exact command
- train time estimate category: smoke or full
- side-by-side BTS crops
- ROI metrics table
- verdict: promote / kill / archive

## Forbidden Behaviors
- "let's try again" without new evidence
- "maybe tune some hypers"
- large refactor without metric hypothesis
- test full run before smoke run
- propose methods already present in repo without checking implementation
