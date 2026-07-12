# Decision log

Append-only. Supersede an earlier decision with a new entry; do not rewrite the old rationale.

## D-001 — Repository state is the context source

- Date: 2026-07-12
- Status: active
- Decision: Every session loads the project harness. Only `project/` contains authoritative conclusions; chat and generated Markdown are non-authoritative.
- Why: Fragmented plans and reports caused Codex sessions to rediscover work and act on stale conclusions.
- Consequence: A task that changes knowledge must update the canonical files before handoff. The harness validator blocks new authoritative Markdown namespaces.

## D-002 — Lock input geometry and evaluation split

- Date: 2026-07-06
- Status: active
- Decision: Keep organizer calibration, `flip_yz` camera convention, splitfix, real target-pose-driven heldout selection, and no pseudo-target leakage.
- Why: Alternate conventions collapse quality; pre-splitfix evaluation was inflated/invalid by 4–5 dB.
- Reopen only with: hash-matched reprojection and same-view evidence proving the current contract wrong, plus explicit approval.

## D-003 — Keep mixed per-scene Splatfacto production baseline

- Date: 2026-07-10
- Status: active
- Decision: The current final manifest remains the production submission source. No-mask is selected on six scenes; HCM0249/HCM1439 retain render-complete masked choices; HNI0131 uses lessdown.
- Why: It is complete and provenance-backed. A ledger-only “best” is not promotable when target renders or matched evidence are missing.
- Consequence: Challenger work must not mutate `final/` or the phase3 manifest until it passes a registered gate and receives separate approval.

## D-004 — Close Splatfacto checkpoint refinement as the 80+ route

- Date: 2026-07-10
- Status: active
- Decision: Stop Stage A, ROI Stage-B, ROI-joint tuning, ROI geometry/growth, checkpoint sweeps, and longer/local knob variants.
- Why: ROI-joint produced only ~0.26–0.29 dB ROI gain and saturated by 4k; Stage-B and geometry variants regressed full/ROI quality, often severely.
- Reopen only with: a genuinely different representation or supervision source, not inherited mature geometry or a parameter sweep.

## D-005 — Require matched provenance and native review

- Date: 2026-07-10
- Status: active
- Decision: Comparisons require matching scene, split, scope, frame/render hashes, metric implementation, and image geometry. Native-resolution review is mandatory for BTS claims.
- Why: Legacy HCM caches and stale optimizer runs created convincing but invalid deltas; target counts and optimizer activity do not prove quality.
- Consequence: Unhashed or cross-version evidence is labeled legacy and cannot promote a model.

## D-006 — Separate production training from model selection

- Date: 2026-07-11
- Status: active
- Decision: `--production-all-images` may train final models with train+heldout only after selection. Its heldout metrics are labeled `in_sample_diagnostic` and are never selection evidence.
- Why: Final training should use all legal organizer supervision, but scoring those same images would leak validation.

## D-007 — Preserve the validated Top-5 and recovery chain

- Date: 2026-07-10
- Status: active
- Decision: Retain mature baselines, ROI-joint references, evaluation/provenance ledger, submission pipeline, and checkpoint safety infrastructure. The approved cleanup removed 85 exact paths only.
- Recovery: snapshot `6206cf2`, tag `pre-top5-cleanup-20260710T125107Z`, bundle SHA-256 `83d03fff37e4a1654e452b9e8687211cad1a11430910707917c00d0cf6b51bb6`, archive SHA-256 `0c8552661987f0b6d9dc9fccfbffc368817f35def70de77c05fa4eb35dd021ec` under `/media/thuan/Workspace/backups/aerial-bts-nvs-top5-20260710T125107Z/`.
- Consequence: `outputs_server/raw` and `outputs_server/processed` remain protected because lineage is unknown.

## D-008 — Close July 12 challenger families that missed the gate

- Date: 2026-07-12
- Status: active
- Decision: RPBG sparse/Gaussian, Zip-NeRF 25k, pose/depth fusion, residual restoration, and static ROI geometry are closed.
- Why: Each was tested against the public same-view baseline and failed; exact outcomes are EXP-013 through EXP-018.
- Reopen only with: new supervision or a material representation change that addresses the measured cause, not tuning or longer runs.

## D-009 — FeatSplat-only is the sole open research direction

- Date: 2026-07-12
- Status: active
- Decision: Evaluate FeatSplat alone before considering Taming-3DGS. The smoke checkpoint proves mechanics only.
- Why: FeatSplat changes per-Gaussian appearance to latent features plus an MLP and targets low-overlap NVS. Taming is not natively integrated and would be a large speculative port.
- Gate: A new human-approved experiment must render the same 50 HCM0031 public target cameras and improve full-frame plus BTS/ROI evidence without a material perceptual regression.
- Kill: If the first quality pilot lacks signal, close FeatSplat. Do not rescue it with iteration, learning-rate, latent, resolution, densification, or Taming sweeps.

## D-010 — Heavy failed challenger artifacts were cleaned after recording outcomes

- Date: 2026-07-12
- Status: active
- Decision: Keep compact logs/scripts and canonical metrics; do not retain all heavy checkpoints/renders for failed challengers.
- Why: The causal decisions are reproducible from code and recorded numbers; retaining failed multi-GB artifacts adds storage cost without changing the decision.
- Consequence: Missing heavy output is not evidence that an experiment never ran. Check `EXPERIMENTS.tsv`, Git, retained logs, and cleanup history first.

## D-011 — Consolidate documentation and enforce it with standard library tooling

- Date: 2026-07-12
- Status: active
- Decision: Replace root strategy files, `docs/`, `plan/`, `optimize/`, `socre_80/`, and prose reports with this canonical folder. Keep only the root Codex bootstrap and human README.
- Why: Multiple conventions and duplicated plans contradicted the actual July 12 state.
- Consequence: `scripts/project_harness.py check` fails when a new authoritative Markdown namespace appears. No documentation framework or dependency is introduced.

## D-012 — Codex-only self-maintaining workflow

- Date: 2026-07-12
- Status: active
- Decision: Codex is the only supported assistant. `AGENTS.md` is the sole assistant bootstrap; alternate assistant adapters are removed, and the harness validates this single bootstrap.
- Start rule: Before every task, Codex runs `python scripts/project_harness.py start` and reads the complete canonical context instead of relying on chat memory.
- Finish rule: Before every handoff, Codex updates all affected status, progress, experiment, decision, policy, and runbook records, then runs `python scripts/project_harness.py check`.
- Anti-loop rule: Codex may not repeat a failed, saturated, invalid, completed, or mechanics-only direction without a separately documented material hypothesis, new evidence, and explicit human approval.
- Why: A single enforced lifecycle keeps accumulated knowledge current across independent Codex sessions without maintaining unused assistant-specific files.

## D-013 — Close FeatSplat and the speculative Taming port

- Date: 2026-07-12
- Status: active; supersedes D-009.
- Decision: Do not promote or tune FeatSplat, and do not port Taming-3DGS as a rescue variant.
- Why: The one approved native-resolution public pilot completed efficiently but scored `20.600378` PSNR versus the matched retained Splatfacto render set at `21.612863`, worsened SSIM and proxy, won `0/50` frames, and visibly introduced gray holes and smeared BTS/background structures.
- Consequence: Iteration, latent count, resolution, learning rate, densification, checkpoint, seed, private/server scaling, and FeatSplat-plus-Taming variants are the same closed direction unless new evidence satisfies the formal reopen policy.
- Evidence: EXP-020 and `outputs/challengers/featsplat/hcm0031_public/pilot-latent8-native-15k-eval/gate_result.json`.

## D-014 — Test spectral supervision as one isolated public pilot

- Date: 2026-07-12
- Status: active
- Decision: EXP-021 is the sole approved modeling pilot. Test a FreGS-style progressive Fourier loss during otherwise matched 30k all-images Splatfacto training on HCM0031 and the exact retained 50 public targets.
- Why: A pre-run diagnosis found comparable sharpness in the training and target ground truth, but only about `.249` mean rendered-to-ground-truth Laplacian-variance ratio. This supports FreGS's large-Gaussian over-reconstruction mechanism and contradicts input-deblur or post-render restoration as the first intervention.
- Isolation: Do not add depth, semantic, generative, dropout, restoration, ROI, capacity, or geometry-growth changes. Predefine the pose-derived BTS proxy and require full-frame, focus, BTS, structural, native-scale, and 8 GB gates.
- Stop rule: A failed gate closes this exact frequency configuration with no weight, cutoff, schedule, checkpoint, or longer-budget rescue. Passing the public gate still requires separate approval before any private or production mutation.

## D-017 — Close the registered FreGS configuration

- Date: 2026-07-12
- Status: active; closes D-014.
- Decision: Do not promote EXP-021 and do not rescue it with frequency weights, cutoff, annealing schedule, checkpoint, seed, longer budget, or private scaling.
- Why: The exact 50-target comparison gained only `+.016650 dB` PSNR, `4.95%` focus sharpness, and `+.130196 dB` BTS-proxy PSNR, missing the registered `+.20 dB`, `10%`, and `+.30 dB` gates. Native detail remained nearly unchanged.
- Trade-off: True LPIPS improved `.180120` to `.173027` and won all 50 frames, while SSIM and MAE also improved slightly. This is useful causal evidence that spectral supervision affects perception, but the magnitude is far too small for the 80+ goal and does not justify a tuning loop.
- Evidence: EXP-021, `outputs/evaluation/hcm0031_public/fregs_gate/gate_result.json`, and `outputs/evaluation/hcm0031_public/fregs_gate/lpips_result.json`.

## D-018 — Delete heavy EXP-021 artifacts after closeout

- Date: 2026-07-12
- Status: active.
- Decision: Delete the failed EXP-021 run root after preserving its compact matched metrics, cleanup record, implementation, evaluator, and canonical verdict.
- Safety evidence: No live EXP-021 process and no `final/` reference existed before deletion. The targeted dry-run counted 668 files and `2,568,771,552` bytes under `outputs/runs/hcm0031_public/phase2_real/fregs-progressive-frequency-30k-exp021`.
- Result: The run root was deleted; the production manifest and retained baseline were unchanged. Compact evidence remains under `outputs/evaluation/hcm0031_public/fregs_gate/`.
- Approval: `human:2026-07-12-user-request-delete-update-harness-and-commit-chat-only`.
