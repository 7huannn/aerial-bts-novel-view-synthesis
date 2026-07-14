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

## D-015 — User executes workflows longer than 15 minutes

- Date: 2026-07-12
- Status: active
- Decision: Codex must not execute any command or connected workflow whose estimated wall-clock runtime exceeds 15 minutes.
- Handoff: Codex provides purpose, runtime estimate, complete commands or script, arguments and inputs, hardware/prerequisites, expected outputs, and the exact logs, metrics, and artifacts the user must return.
- Evidence rule: Command handoff proves neither start nor completion. Codex must not infer an outcome or update experiment results, decisions, status, progress, or next steps until the user supplies verifiable execution evidence.
- Closeout: After results arrive, Codex validates configuration/provenance, compares against the registered baseline and gates, then updates every affected canonical file.
- Why: This avoids idle waits and unnecessary compute while keeping project truth strictly evidence-based.

## D-016 — Require public-result diagnosis before experiments

- Date: 2026-07-12
- Status: active
- Decision: No modeling or quality experiment may be proposed or approved before comparable public-test and leaderboard evidence is analyzed for aggregate, per-frame, score-component, BTS/ROI, sharpness, pose/coverage, native-artifact, and provenance patterns.
- Proposal contract: `baseline` answers what quantitative public evidence requires the change; `hypothesis` names the specific causal failure mode; `novelty` explains why the mechanism is more likely to work than completed or closed methods. Gates must measure that failure on the same public frames and protect available full-score components.
- Current learning: HCM0031 has pervasive render blur plus a more severe hard-view BTS/geometry/visibility failure. EXP-021 improved LPIPS and sharpness consistently but barely improved PSNR, so spectral blur reduction alone is insufficient. Pose support is contributory but not a complete explanation.
- Limitation: The repository has no leaderboard export or verified official PSNR normalization. Inferences about 80+ solution characteristics remain hypotheses until supported by official or matched local evidence.
- Evidence: `outputs/evaluation/hcm0031_public/fregs_gate/baseline.json`, `outputs/evaluation/hcm0031_public/fregs_gate/gate_result.json`, `outputs/evaluation/hcm0031_public/fregs_gate/lpips_result.json`, EXP-020, and EXP-021.

## D-018 — Delete heavy EXP-021 artifacts after closeout

- Date: 2026-07-12
- Status: active.
- Decision: Delete the failed EXP-021 run root after preserving its compact matched metrics, cleanup record, implementation, evaluator, and canonical verdict.
- Safety evidence: No live EXP-021 process and no `final/` reference existed before deletion. The targeted dry-run counted 668 files and `2,568,771,552` bytes under `outputs/runs/hcm0031_public/phase2_real/fregs-progressive-frequency-30k-exp021`.
- Result: The run root was deleted; the production manifest and retained baseline were unchanged. Compact evidence remains under `outputs/evaluation/hcm0031_public/fregs_gate/`.
- Approval: `human:2026-07-12-user-request-delete-update-harness-and-commit-chat-only`.

## D-019 — Make evidence-driven root-cause optimization mandatory

- Date: 2026-07-12
- Status: active; strengthens D-016.
- Decision: Public evaluation is the primary guide for optimization. Codex must rank score-limiting failure modes, form falsifiable causal hypotheses, search only for methods targeted at those causes, and reject proposals already answered by the experiment history or decision log.
- Proposal contract: Every proposal must explicitly document baseline, hypothesis, supporting evidence, novelty, expected impact, and numeric success/kill criteria using the canonical experiment fields defined in `POLICY.md`.
- Selection rule: Do not optimize experiment count or integrate components speculatively. Approve only the smallest isolated change with strong evidence that it can outperform the closest failed attempts on the named public failure and available full-score components.
- Learning rule: After evaluation, contradictory evidence closes or revises the hypothesis in the same experiment row and updates canonical status and decisions before another proposal.
- Goal: Discover the root causes preventing robust focus, BTS fidelity, and an `80+` competition score; incremental gains that do not address a ranked dominant failure do not justify escalation.
- Approval: `human:2026-07-12-user-mandates-evidence-driven-root-cause-optimization`.

## D-020 — Make a reproducible 80+ score the permanent autonomous objective

- Date: 2026-07-12
- Status: active; strengthens D-019.
- Objective: Achieve a stable, reproducible official evaluation score of at least `80` while preserving reconstruction quality and avoiding material regression. No local proxy, isolated metric, single-scene result, or unverified leaderboard value completes the objective.
- Autonomous duty: On optimization work, Codex must actively identify the next bottleneck, research current targeted primary sources and official implementations, generate and compare causal hypotheses, and advance the smallest safe evidence-producing step without waiting for user method suggestions.
- Iteration rule: Every cycle must improve verified score/quality, reduce uncertainty, or permanently eliminate search space. Weak experiments that only increase experiment count are prohibited.
- Proposal rule: Every proposal must quantify its contribution toward `80+`, expected component and failure-case improvements, comparative advantage over the closest rejected approaches, and evidence that would confirm or falsify it.
- Human boundary: Work estimated above 15 minutes remains user-executed. Command handoff is not execution evidence; canonical result state changes only after returned evidence is verified.
- Approval: `human:2026-07-12-user-mandates-autonomous-research-and-80plus-objective`.

## D-021 — Select one SAD-GS public pilot for autonomous cycle 1

- Date: 2026-07-12
- Status: active.
- Decision: EXP-022 is the sole approved modeling direction. Test official SAD-GS commit `029814fb5ed773e4a794cec5115951a64f610ab8` on the unchanged HCM0031 200-image export and exact 50 public targets using the published 3k outdoor configuration.
- Public evidence: Frozen BTS ROI PSNR correlates `r=.810403` with projected COLMAP point count. The worst `0059`–`0061` cluster has only `3,060`–`4,634` ROI points versus the `7,835.5` median, while remaining spatially occupied; native errors are blurred/ghosted tower cross-bracing, cables, antennas, and skyline floaters.
- Causal hypothesis: Standard screen-space gradient densification conflates geometric misplacement and high-frequency under-resolution. SAD-GS uses multiscale structure tensors, per-axis frequency violation, multiview consistency, and anisotropic splitting to increase structural sampling without uncontrolled growth.
- Why this candidate: Official SIGGRAPH 2026 evidence reports `.017` lower LPIPS than FastGS-Big and `2.8x` faster optimization, directly targeting the competition's `0.4`-weight perceptual component and high-frequency failure. Its 3k standard-COLMAP pipeline is a smaller and better-isolated test than Perceptual-GS's dual renderer/depth reinitialization or SIG's block-scale CityGS/BlockGS stack.
- Novelty boundary: This is not EXP-011/018 manual ROI or mature-checkpoint growth, EXP-021 spectral loss, EXP-008/009/010 global capacity/absolute-gradient tuning, or EXP-017 post-render fusion. No threshold, iteration, seed, split-ratio, private, or parallel-method rescue is approved if the first gate fails.
- Execution boundary: The environment compilation, 3k training, exact target rendering, and evaluation form one workflow estimated above 15 minutes. The adapters and exact commands are prepared, but Codex does not execute the workflow; status remains `approved` until user evidence proves start or completion.
- Evidence: EXP-022; `outputs/evaluation/hcm0031_public/point_support_analysis.json`; SAD-GS paper, project page, and official pinned repository recorded in the experiment row.
- Approval: `human:2026-07-12-user-orders-autonomous-research-cycle-execution-or-handoff`.

## D-022 — Close SAD-GS on the registered 8 GB execution gate

- Date: 2026-07-12
- Status: active; supersedes D-021's execution direction.
- Decision: Close EXP-022 without rescue. The pinned official process failed before iteration 1 while its multiscale structure-tensor initialization required more memory than the RTX 4060 Laptop GPU provides.
- Evidence: Exit code `1` after 14 seconds; zero completed iterations; Torch reported 6.30 GiB already in use, 615 MiB free, and a failed 1.46 GiB allocation on a 7.62 GiB device. No checkpoint, render, or evaluation was produced.
- Interpretation: This rejects the official SAD-GS outdoor recipe under the mandatory 8 GB constraint. It does not falsify the structure-aware densification quality hypothesis because optimization never began.
- Anti-loop boundary: Do not retry with allocator settings, reduced resolution/batch, altered structure-tensor levels, thresholds, iteration counts, split ratios, seeds, or other budget rescue.
- Next research result: EXP-023 proposes a mechanics-first SAGS gate because it directly addresses sparse COLMAP support and displacement topology without SAD-GS's multiscale image-tensor allocation. It remains unapproved because source audit shows its GPU upsampling/k-NN memory is unknown.
- Evidence paths: EXP-022; `outputs/challengers/sadgs/hcm0031_public/exp022-outdoor-3k/train.log`; `exit_code.txt`; `started_at.txt`; `finished_at.txt`; `sadgs_commit.txt`; `vram_mib.csv`; EXP-023; official SAGS commit `96f1d47298fa07490247a22f62cf8d08f01a7a4f`.

## D-023 — Cancel SAGS and require a 70–80 candidacy gate

- Date: 2026-07-12
- Status: active.
- Decision: Cancel EXP-023 before approval or execution. Do not rent compute or implement a SAGS adapter.
- Evidence: SAGS has a plausible mechanism for sparse-support and topology failures, but only benchmark results on non-BTS datasets, unverified GPU upsampling/k-NN memory, no matched aerial result, and no verified mapping from local metrics to the official score. These facts cannot justify a realistic score above 70, let alone 75–80.
- New policy: A method must show direct or tightly matched evidence, a quantitative mechanism-to-score argument, an explicit normalization limitation, and a bounded cost/hardware plan before registration or paid compute. Incremental local gains and generic SOTA claims are insufficient.
- Objective: Preserve budget and search-space discipline while preventing low-confidence experiments from displacing the 80+ goal.
- Approval: `human:2026-07-12-user-orders-close-low-confidence-experiments-and-require-70-80-path`.

## D-024 — Screen targeted geometry methods; GaussianPro is the lead but not approvable

- Date: 2026-07-12
- Status: active.
- Search scope: official primary sources and implementations for sparse-COLMAP support, thin-structure geometry, view consistency, and volumetric rasterization: GaussianPro, SCGaussian, SAGS, SAD-GS, 2DGS, and Vol3DGS.
- Result: GaussianPro is the best causal match. It uses multi-view patch matching and progressive propagation to create accurate Gaussian positions/orientations in SfM-underrepresented regions; the paper reports `+1.15 dB` over 3DGS on Waymo and gains on Mip-NeRF360. Official sources: `https://arxiv.org/abs/2402.14650` and `https://kcheng1021.github.io/gaussianpro.github.io/`.
- Rejections: SCGaussian's reported `>2 dB` ablation is for few-shot matching-prior settings, not this 200-image aerial regime; 2DGS improves surface-aligned rasterization but does not recover missing COLMAP support; Vol3DGS changes alpha integration and reports SSIM/LPIPS gains without a geometry-support mechanism; SAGS and SAD-GS are already closed.
- Decision: Do not register or rent compute for GaussianPro yet. A `+1.15 dB` cross-dataset result is meaningful local evidence but cannot substantiate a realistic 70–80 official score when the current private score, normalization, and component mapping are unverified. Continue targeted research until direct aerial/BTS or score-correlated evidence appears.
- Anti-loop boundary: Do not use GaussianPro's paper gain as an assumed project gain, run a server pilot, or create a renamed proposal under the current evidence.

## D-027 — Correct score model and research target from the contest brief

- Date: 2026-07-12
- Status: active.
- Source: user-provided contest brief, retained as request evidence.
- Confirmed evaluation: `Score = 0.4*(1-LPIPS) + 0.3*SSIM + 0.3*(PSNR/PSNR_max)`, averaged over every scene; missing or extra scenes invalidate scoring. Each round supplies entirely new scenes. Inputs are organizer-provided train RGB, poses/intrinsics, COLMAP sparse reconstruction, and test poses. Outside scene data, ground-truth inference, and manual output editing are prohibited.
- Consequence: The official `PSNR_max` is still unknown, so target-score claims must be sensitivity analyses rather than assertions. The matched public baseline's implied score×100 ranges from `65.4` to `78.4` for `PSNR_max` values `50` to `25`; the previous assumption of a fixed 24-point gap is invalid.
- Research direction: prioritize methods that improve LPIPS and preserve SSIM/PSNR across scene-disjoint aerial BTS scenes, while addressing sparse COLMAP/thin structures using only legal inputs. Do not treat LiDAR-dependent aerial methods as candidates without organizer-provided LiDAR.
- Approval: `human:2026-07-12-user-provided-contest-brief`.

## D-026 — Complete expanded aerial/initialization candidate screen without a qualifier

- Date: 2026-07-12
- Status: active.
- Screened candidates and evidence quality:
  - ARSGaussian/RSGaussian: direct aerial remote-sensing papers using LiDAR constraints, with ARSGaussian reporting `26.75 dB` PSNR on UrbanScene3D and a 79.88% geometry-RMSE reduction; the project has no LiDAR and cannot use their core signal. Sources: `https://doi.org/10.1016/j.isprsjprs.2025.10.022`, `https://arxiv.org/abs/2412.18380`. Quality-gate prior 40–60% only with LiDAR; 70–80 target prior <20%.
  - Horizon-GS: CVPR 2025 aerial/street unified reconstruction with coarse-to-fine view balancing; its problem and dataset require both aerial and street views, unlike this scene. Source: `https://openaccess.thecvf.com/content/CVPR2025/papers/Jiang_Horizon-GS_Unified_3D_Gaussian_Splatting_for_Large-Scale_Aerial-to-Ground_Scenes_CVPR_2025_paper.pdf`. Quality-gate prior 20–35%; target prior <10%.
  - CoMapGS: CVPR 2025 covisibility maps, MASt3R-enhanced point initialization, and uncertainty-aware supervision directly address underrepresented regions, but evidence is LLFF/Mip-NeRF360 sparse-view data. Sources: `https://arxiv.org/abs/2503.20998`, `https://youngkyoonjang.github.io/projects/comapgs/`. Quality-gate prior 30–45%; target prior <15%.
  - TWINGS: CVPR 2026 thin-plate-spline warp-aligned initialization reports stronger 12/24-view sparse metrics than 3DGS/CoMapGS, but no aerial/BTS validation or verified official-score mapping was found. Source: `https://openaccess.thecvf.com/content/CVPR2026/papers/Kim_TWINGS_Thin_Plate_Splines_Warp-aligned_Initialization_for_Sparse-View_Gaussian_Splatting_CVPR_2026_paper.pdf`. Quality-gate prior 35–50%; target prior <15%.
  - Initialize-to-Generalize: frequency-aware SfM, self-initialization, and visibility regularization identify initialization as decisive, but results are LLFF/Mip-NeRF360 and the implementation is recent/under review. Source: `https://arxiv.org/abs/2510.17479`. Quality-gate prior 25–40%; target prior <10%.
  - InstantSplat: dense stereo and covisibility initialization improves sparse SfM-free reconstruction, but its 2–3-image regime and pose optimization do not match the fixed 200-image COLMAP protocol. Source: `https://research.nvidia.com/labs/avg/publication/fan.cong.etal.arxiv2025/`. Quality-gate prior 20–35%; target prior <10%.
- Decision: No candidate passes the 70–80 evidence gate. The strongest legal-data lead remains GaussianPro/CoMapGS-style initialization, but their cross-domain gains do not justify registration, paid compute, or an assumed official-score improvement.
- Next action: Continue read-only monitoring for aerial/BTS benchmark results, reproducible score-correlated evidence, or a legal LiDAR/depth source. Do not create another experiment row until such evidence appears.

## D-025 — Require evidence gate or explicit capped approval for paid compute

- Date: 2026-07-12
- Status: active.
- Decision: No paid GPU/server execution is allowed unless a candidate passes the 70–80 evidence gate, or the user explicitly approves a speculative experiment with a numeric maximum spend, fixed scope, and preregistered kill criteria.
- Interpretation: Autonomous research authorization permits read-only screening but does not authorize cloud charges. A paper result, silence, or general project approval is not paid-compute consent.
- Approval: `human:2026-07-12-user-no-paid-compute-without-evidence-or-explicit-cap`.

## D-028 — Separate contest score from documentation quality

- Date: 2026-07-12
- Status: active.
- Official source: `https://competition.viettel.vn/rules` and the public contest metadata at `https://competition.viettel.vn/api/contests/var-2026`.
- Finding: The rules state that results use automatic leaderboard scoring plus manual quantitative/qualitative criteria and compliance. They do not state that a longer BTS/process document adds numeric score. In this contest, BTS means base transceiver station, not behind-the-scenes documentation.
- Decision: Optimize the rendered images and exact official score first. Maintain a concise, reproducible technical dossier to protect eligibility, manual review, source/data verification, and any tie-break or finalist presentation; do not treat documentation detail as a substitute for a score gain.
- Comparable evidence: The SIGGRAPH Asia 2025 3DGS challenge used PSNR and reconstruction time for ranking and required a technical report from the Top-5 for reproducibility verification; its report requirement was a verification gate, not a published score component. Source: `https://gaplab.cuhk.edu.cn/projects/gsRaceSIGA2025/index.html`.

## D-029 — Add the current aerial-method screen without authorizing a run

- Date: 2026-07-12
- Status: active.
- Screened sources: HiDeGS (`https://doi.org/10.1016/j.jag.2026.105336`), ProDiG (`https://arxiv.org/abs/2604.02003`), AnyCity (`https://arxiv.org/abs/2605.19949`), GaussianPro (`https://arxiv.org/abs/2402.14650`), and CoMapGS (`https://arxiv.org/abs/2503.20998`).
- Finding: HiDeGS is the closest domain match because it reports UAV-only ISPRS/WHU validation and high-frequency detail comparisons, but no reproducible official implementation or matched BTS score has been verified. ProDiG/AnyCity rely on diffusion or feed-forward aerial priors with a different regime; GaussianPro/CoMapGS directly target underrepresented support but are not aerial-BTS validated here.
- Decision: Add HiDeGS as a read-only monitoring lead, retain GaussianPro/CoMapGS as mechanism leads, and authorize no experiment, adapter, private training, or paid compute. A candidate must first provide direct/tightly matched aerial evidence, a defensible score-sensitivity argument despite unknown `PSNR_max`, and a bounded hardware plan under the 70–80 candidacy gate.
- Why: The local `r=.810403` support/ROI-PSNR relationship and hard-view native artifacts justify support recovery as the leading hypothesis, but paper-level or cross-domain gains cannot be converted into an official 80+ claim.

## D-030 — Approve one bounded HiDeGS public pilot

- Date: 2026-07-12
- Status: active.
- Decision: EXP-024 is the sole approved next quality experiment. Use the official HiDeGS checkout pinned at `2fca02144b576e41afbf7a1dd5de35554e936d66`, legal organizer-image monocular depth priors, the unchanged HCM0031 200-image export, 3k training iterations, exact 50 frozen target cameras, and the registered full/focus/BTS/hard-cluster/LPIPS gate.
- New evidence: The official repository is public and reproducible at `https://github.com/SongJiang-WHU/HiDeGS/tree/2fca02144b576e41afbf7a1dd5de35554e936d66`; its README reports direct ISPRS/WHU UAV results and its source contains multiview NCC/geometry, uncertainty-weighted depth/normal consistency, frequency-spatial regularization, and high-frequency scale control. The paper reports 78–367 images per UAV scene and gains over 3DGS, but no project score is inferred.
- Why this passes candidacy: It is direct aerial-domain evidence with a public code path and a mechanism matching the measured support/thin-structure failure. The official-score mapping remains conditional on unknown `PSNR_max`; the pilot therefore uses conservative local gates and does not claim an 80+ result.
- Safety boundary: The launcher is non-overwriting and refuses missing depth weights, source geometry, custom extensions, or a wrong commit. No outside scene data, hidden target supervision, manual retouching, private training, paid compute, or rescue sweep is authorized. Any connected workflow above 15 minutes is user-executed.
- Approval: `human:2026-07-12-user-approved-plan-and-hidegs-evidence`.
- Evidence: EXP-024; `external/HiDeGS`; `scripts/run_hidegs_quality_pilot.sh`; `scripts/render_hidegs_targets.py`; `scripts/eval_hidegs_gate.py`; `tests/test_render_hidegs_targets.py`; `tests/test_eval_hidegs_gate.py`.

## D-031 — Close EXP-024 HiDeGS after a complete quality failure

- Date: 2026-07-13
- Status: active.
- Result: The legal HCM0031 public pilot completed 3,000 iterations, produced exactly 50 target renders, and used peak VRAM `3541 MiB`. The matched gate measured full PSNR `18.601704`, SSIM `.603821`, MAE `.077360`, focus ratio `.172326`, BTS ROI PSNR `20.221064`, BTS sharpness `.212735`, and LPIPS `.297560` versus recomputed matched baseline LPIPS `.173229`; candidate LPIPS won `0/50` frames. Deltas were PSNR `-3.011159 dB`, SSIM `-.052143`, BTS ROI PSNR `-1.821979 dB`, focus multiplier `.686649`, LPIPS `+.124331`, and hard-cluster ROI PSNR `-1.719066 dB`. Every registered quality gate failed.
- Decision: Close EXP-024 and prohibit iteration, depth-model, resolution, loss-weight, checkpoint, or representation rescue under this ID or by renaming the profile. Preserve the compact logs and gate JSON as causal evidence; the failed checkpoint and renders were deleted under D-032. Do not promote HiDeGS to production.
- Why: The method completed mechanics and legal-data checks, so the result falsifies the hypothesis that HiDeGS's coupled depth/geometry/frequency regularization would recover this scene's thin-structure failure without sacrificing global quality. The regression is large enough that a nearby tuning sweep would violate the anti-loop policy.
- Evidence: `outputs/evaluation/hcm0031_public/hidegs_gate-final/gate_result.json`; compact logs under `outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k-final`; EXP-024 row in `project/EXPERIMENTS.tsv`.

## D-032 — Remove closed-challenger environments and heavy artifacts

- Date: 2026-07-13
- Status: active.
- Decision: After EXP-020, EXP-022, and EXP-024 were closed, remove their dedicated `featsplat` and `hidegs` Conda environments, recoverable external checkouts, global package/download caches, failed retry datasets, depth checkpoint/maps, model checkpoints, renders, and copied initialization point clouds. Preserve compact logs and machine-readable gate results.
- Result: Root filesystem use fell from `235 GB` to `142 GB`, reclaiming approximately `93 GB`. Only the pre-existing `base` and `py311` Conda environments remain. Challenger storage fell from approximately `120 MB` FeatSplat, `4.1 MB` SAD-GS, and `360 MB` HiDeGS to `440 KB`, `228 KB`, and `184 KB` respectively.
- Retained evidence: `outputs/challengers/featsplat/hcm0031_public/pilot-latent8-native-15k-eval/gate_result.json`; `outputs/evaluation/hcm0031_public/hidegs_gate-final/gate_result.json`; compact FeatSplat, SAD-GS, and HiDeGS logs and provenance files.
- Recovery: External repositories and pretrained weights are recoverable from the pinned commits and URLs recorded in D-022, D-030, EXP-020, EXP-022, and EXP-024. Failed checkpoints and renders are intentionally not retained because their aggregate metrics and verdicts are canonical and none is a promotion candidate.

## D-033 — Calibrate the 80 target against the official public leaderboard

- Date: 2026-07-13
- Status: active.
- Evidence: Official public endpoints `https://competition.viettel.vn/api/contests/var-2026` and `https://competition.viettel.vn/api/leaderboards/019e649f-4ea3-72db-9dca-f18b72550510`; user-provided contest brief.
- Finding: The brief defines `PSNR_norm = clamp(PSNR / PSNR_max, 0, 1)` but does not disclose `PSNR_max` or exact LPIPS/SSIM code. The observed Round-1 leaderboard has 149 entries, top score `77.0485`, second `77.0243`, and median `62.0953`; 80 is above every public result, not an ordinary baseline threshold.
- Decision: Continue targeting 80, but evaluate decisions against verified component movement and distance to the public leader. Do not claim a local 80-equivalent until `PSNR_max` and exact metric implementations are known.

## D-034 — Require strict mixed-scene packaging

- Date: 2026-07-13
- Status: active.
- Finding: The legacy generic packager uses internal scene IDs and one uniform output tag, so it cannot package the selected mixed final correctly. The mixed finalizer previously produced a directory but no verified ZIP.
- Decision: Package only through `scripts/finalize_mixed_submission.py --package-only`. It must validate exact policy scenes, test-pose filenames/counts/dimensions, RGB mode, archive members, and CRC; `_reports` must never enter the archive.
- Evidence: `outputs/submissions/phase1-current-verified.zip`, 8 scenes, 434 images, 103,867,490 bytes, SHA-256 `1d85afe8024e468d2f22be35bc7d0b7af270cb6f62cdc83181e9abff4e4184af`.

## D-035 — Retrain selected production profiles on all organizer images

- Date: 2026-07-13
- Status: completed.
- Decision: Approve EXP-026 as the sole next production run. Preserve current final as rollback; retrain the selected from-scratch Splatfacto profile per scene using all organizer images, save required JPEG targets at quality 100 with 4:4:4 chroma, finalize to `final_all_images`, and package strictly.
- Why: Current final exports omit approximately 10% of legal organizer images in every scene because heldout selection artifacts were promoted directly. Model selection must use heldout data, but the final fitted model should use all available training observations. This is higher-confidence than another model replacement and directly targets coverage/generalization.
- Boundary: In-sample diagnostics cannot prove hidden-target improvement. Do not overwrite the rollback final or claim success until the user returns complete run evidence and, ideally, an official score. Any failed scene root created by the launcher is cleaned automatically; successful production artifacts are retained.
- Approval: `human:2026-07-13-user-authorizes-autonomous-decisions-maximizing-80-plus`.

## D-036 — Bound the final archive to the official 350 MiB portal limit

- Date: 2026-07-13
- Status: active.
- Finding: The official current submission frontend defines `zip:350*1024*1024`. EXP-026's strict q100 archive is structurally valid but 602,803,544 bytes and therefore cannot be selected by the portal. The problem statement's 200–300 MB table describes Round-1 scene data, not the upload constant.
- Decision: Preserve quality-100 files as immutable masters and build the upload archive directly at optimized JPEG quality 97 with 4:4:4 sampling. Enforce 367,001,600 bytes in the strict packager; never manually ZIP `final_all_images` or submit the q100 archive.
- Why q97: Across all 434 masters, q98 projected 365,876,961 image bytes before ZIP overhead and was unsafe. Q97 produced 323,512,840 bytes with 43,488,760-byte headroom and mean/min q100-to-q97 PSNR `46.151142/45.034714` dB.
- Evidence: `outputs/submissions/phase1-all-images-q97.zip`, SHA-256 `663357cfa68cba2d0c4835760c5f462f7275ad7686d96db19c984b45d3d4c7f2`; `outputs/evaluation/submission_q97_validation.json`; official frontend `https://competition.viettel.vn/assets/SubmitPhase-Dy8A3lKY.js`.

## D-037 — Pivot from scene reconstruction to temporal missing-frame synthesis

- Date: 2026-07-13
- Status: active; EXP-028 was explicitly approved for implementation and the user-executed public pilot on 2026-07-13.
- Official calibration: The accepted q97 submission scored `57.55110` with PSNR `19.391114`, SSIM `.557959`, and LPIPS `.270559` over all 8 scenes. These values reproduce the score with `PSNR_max=50`; the prior normalization uncertainty is closed. At the research snapshot, the leader was `77.1772`, so no public team had reached 80.
- Dataset finding: DJI capture timestamps and sequence indices place `431/434` private targets between legal source captures; `351/434` have monotonic brackets of at most six seconds and `200/434` are exactly adjacent-index omissions. Public HCM0031 has the same distribution: `50/50`, `40/50`, and `21/50`. See `outputs/evaluation/target_sequence_bracketing_20260713.json`.
- Rule finding: Organizer forum answers explicitly allow all pretrained models and explicitly allow a 2D-only solution without 3D reconstruction. Sources: `https://competition.viettel.vn/forum/019f320e-5b6e-707e-8cb7-1a77469f82c7` and `https://competition.viettel.vn/forum/019f23ac-24a2-70a8-866f-561466c81c4a`.
- Research basis: Official GIMM-VFI is an arbitrary-timestep continuous-motion interpolator with distortion and LPIPS-enhanced checkpoints. Its published PSNR/LPIPS pairs (`32.91/.103` on XTest-2K and `32.56/.059` on SNU-FILM-arb Hard) can exceed score 80 under the proven contest normalization if SSIM is at least `.8125` or `.7608`. This is the first screened external result with a direct component-level 80 mapping.
- Decision: EXP-028 is approved as the sole next quality pilot. The prepared launcher pins the official commit and weights, uses immediate legal timestamp brackets and exact elapsed-time fractions, keeps frozen public ground truth evaluation-only, and evaluates two official checkpoints under two fixed deployment policies. Do not run another 3DGS/NeRF refinement first.
- Prepared execution: `scripts/run_gimm_vfi_quality_pilot.sh` creates its Conda environment, GIMM-VFI checkout, official checkpoints, caches, and raw candidate renders only inside harness scratch. Process exit removes those resources even after failure; a metric failure retains only compact provenance and `gate_result.json`, while a metric pass additionally retains the best exact-50 hybrid for native review. This is implementation evidence only, not a quality result.
- First mechanics evidence: The user-executed launcher verified the `50/50` bracket plan, CUDA evaluator, pinned checkout, temporary Python environment, and all three official weight hashes, then failed before rendering because the CuPy CUDA 11 wheel could not load `libcufft.so.10`. Exit code `1` and compact logs were retained; the harness deleted its scratch environment, checkout, weights, caches, and partial resources. The approved same-ID retry installs NVIDIA CUDA 11.7 `libcufft=10.7.2.50` only inside scratch, exports that temporary library path, and runs a CuPy GPU operation before downloading weights. This is a dependency correction, not a checkpoint/policy/model rescue.
- Second mechanics evidence: The scratch-only cuFFT correction loaded successfully, after which CuPy exposed the next absent CUDA 11 dependency, `libcurand.so.10`, during the early preflight. No weights were downloaded and no render ran in this retry; exit code `1` was retained and scratch cleanup was again verified. The one-library correction was incomplete. Replace it with the pinned NVIDIA `cuda-libraries=11.7.0` runtime bundle, which supplies CUDA runtime, NVRTC, cuBLAS, cuFFT, cuRAND, cuSolver, and cuSparse together. Keep the pre-download CuPy GPU operation and fresh `-runtime-fixed` roots. This remains a mechanics correction under EXP-028, not a quality rescue.
- Third mechanics evidence: The complete CUDA runtime passed, all three official weights verified, and the model reached its first soft-splat call. Pinned GIMM then attempted to assign `cupy.cuda.get_cuda_path()` to `CUDA_HOME`; CuPy returned `None` because the scratch runtime bundle intentionally has no `nvcc` toolkit root. The run exited `1` with zero renders, retained compact logs, and cleaned scratch. Export the existing scratch Conda prefix as `CUDA_HOME`; do not install a compiler or another CUDA package.
- End-to-end mechanics proof: With that export and an added pre-download soft-splat kernel check, a bounded Codex smoke passed both CuPy and soft-splat GPU execution, verified all weights, loaded the official distortion model, and rendered real targets `...0023_V` and `...0220_V`. It was intentionally interrupted before becoming a long quality run; harness scratch was absent afterward. This proves mechanics only and does not alter the checkpoints, policy, downsample factor, gates, or quality status.
- Boundary: Benchmark transfer is uncertain because aerial camera motion, long gaps, and repeated tower/cable patterns can break optical-flow interpolation. Require exact-public score `>=78` and every component floor before any private rollout; require `>=82` to call private 80 realistic. A score below `78`, systematic double structures, or 8 GB failure closes this rollout without a model/checkpoint/threshold loop.
- Novelty: EXP-006 used non-neural nearest/blend/warp and failed by 11–16 dB; EXP-017 blended pose/depth evidence and found zero signal. EXP-028 uses learned occlusion-aware content synthesis at arbitrary time and exploits a newly measured capture-sequence property, so it is not a renamed replay.

## D-038 — Close EXP-028 after complete GIMM-VFI quality failure

- Date: 2026-07-13
- Status: active.
- Validity: The final user run exited `0` after 9m22s, verified the pinned commit and three official weights, rendered exactly 50 distortion and 50 LPIPS-checkpoint targets, evaluated the exact public set, stayed below the `7.8 GiB` gate, and removed scratch. The adapter follows the official RGB scaling, divisor-32 padding, input ordering, coordinate sampling, timestep, model call, and `ds_factor=.5` inference path. This is a valid quality result, not another setup failure.
- Result: Matched Splatfacto baseline score/PSNR/SSIM/LPIPS was `65.717465/21.612863/.655964/.173229`. Distortion-all produced `22.393100/13.044641/.275577/.842525`; distortion-close produced `32.068578/15.303985/.362602/.699797`; LPIPS-all produced `30.588583/12.566989/.228164/.594913`; and the best, LPIPS-close, produced only `39.363311/14.910162/.326880/.484730`. Every policy won `0/50` frames and failed every registered check.
- Decision: Mark EXP-028 failed and prohibit checkpoint, timestep, downsample, bracket-span, source-pair, fallback-policy, private-scene, or alternative-VFI rescue by renaming. Do not ask the user to execute this launcher again.
- Causal learning: Temporal filename bracketing is real, but it is not sufficient evidence of the adjacent-video continuity assumed by GIMM-VFI. Seconds-apart moving-drone captures create large projective/parallax changes and repeated thin structures; learned optical-flow interpolation is dramatically worse than the retained 3D scene model. This falsifies VFI as the deployment path, not merely the selected checkpoint.
- Evidence: `outputs/exp028_softsplat_fixed_terminal.log`; `outputs/challengers/gimm-vfi/hcm0031_public/exp028-flowformer-softsplat-fixed/`; `outputs/evaluation/hcm0031_public/gimm_vfi_gate-softsplat-fixed/gate_result.json`; EXP-028.

## D-039 — Clear obsolete EXP-028 retry artifacts

- Date: 2026-07-13
- Status: completed with explicit user approval.
- Decision: Preserve only the final successful-run provenance, final terminal log, and decisive gate JSON. Delete the three superseded failed-run directories, the bounded smoke directory, and their three duplicate terminal logs; none is a model-selection dependency or submission input.
- Result: Removed 434,136 bytes. No Conda environment, CUDA package bundle, checkout, checkpoint, cache, raw render, or selected candidate remained before this cleanup because harness scratch had already removed them. Retained footprint is approximately 160 KB final provenance, 60 KB terminal log, and 8 KB gate evidence.
- Rerun state: EXP-028 remains `failed`; `project_harness.py gate EXP-028` blocks execution. Cleanup does not reopen or clear that safety block.
- Retained evidence: `outputs/exp028_softsplat_fixed_terminal.log`; `outputs/challengers/gimm-vfi/hcm0031_public/exp028-flowformer-softsplat-fixed/`; `outputs/evaluation/hcm0031_public/gimm_vfi_gate-softsplat-fixed/gate_result.json`; canonical EXP-028 result and D-038.

## D-040 — Refresh the Round-1 top-eight target and close the stale GIMM priority

- Date: 2026-07-14
- Status: active.
- Evidence: live contest metadata at `https://competition.viettel.vn/api/contests/var-2026`; live Round-1 board at `https://competition.viettel.vn/api/leaderboards/019e649f-4ea3-72db-9dca-f18b72550510`; EXP-028 and D-038.
- Finding: AeroLogos is currently rank `116/173` at `57.5511`; rank 8 is `76.6389`; the leader is `77.5355`. Round 1 closes on `2026-07-30`, so the verified current gap to top 8 is `19.0878` points.
- Decision: Remove the stale instruction to execute GIMM from `STATUS.md`. EXP-028 is closed and must not be reopened. The only permissible next quality direction is a fresh, evidence-backed method that addresses under-resolved multi-view geometry with a bounded local/public pilot; feed-forward multi-view geometry is the leading screen, not yet an approved experiment.
- Research screen: MVSplat and MVSGaussian have public code/checkpoints and multi-view cost-volume evidence on non-aerial datasets; MuGS has a public paper and a repository without usable implementation/weights; AeroDGS is aerial-specific but its code is still announced as forthcoming. None currently passes the project's 70–80 candidacy gate.

## D-041 — Approve one bounded MVSGaussian public pilot

- Date: 2026-07-14.
- Status: approved; result pending user execution.
- Approval: `human:2026-07-14-user-approves-mvsgs-pilot`.
- Decision: Register EXP-029 as the single next quality experiment. Pin MVSGaussian commit `86ee0df0058a866733b5d778c05774d79297d6f5` and its public DTU-pretrained checkpoint; use only the unchanged 200-image HCM0031 organizer manifest, exact target poses, and three nearest legal source images. Do not read target pixels, fine-tune, add views, run private scenes, or reopen GIMM.
- Rationale: the retained public diagnosis finds sparse COLMAP support strongly correlated with BTS ROI quality (`r=.810403`), while MVSGaussian is a materially different, executable feed-forward multi-view geometry family with public code, checkpoint, and outdoor evidence. Its aerial transfer remains unproven, so approval is limited to one 50-target pilot and does not waive the project's 70–80 evidence or 8 GB gates.
- Handoff: setup and execution are expected to exceed 15 minutes and are therefore user-run via `scripts/run_mvsgs_quality_pilot.sh`. Keep EXP-029 `approved` until complete terminal output, exact output inventory, gate JSON, pinned provenance, and peak VRAM are returned and verified.
- Promotion: only a public composite score `>=78`, PSNR `>=27`, SSIM `>=.80`, true LPIPS `<=.12`, all-component improvement, `>=35/50` frame wins, BTS-proxy gain `>=.30 dB`, focus multiplier `>=1.10`, and clean native review can authorize a private candidate. Otherwise close EXP-029 and retain the accepted q97 archive.
- Evidence: `project/EXPERIMENTS.tsv` EXP-029; `outputs/processed/hcm0031_public/manifest.json`; `outputs/evaluation/hcm0031_public/fregs_gate/baseline.json`; `scripts/mvsgs_contest_dataset.py`; `scripts/mvsgs_contest_evaluator.py`; `scripts/eval_mvsgs_gate.py`; `scripts/run_mvsgs_quality_pilot.sh`; https://github.com/TQTQliu/MVSGaussian/tree/86ee0df0058a866733b5d778c05774d79297d6f5; https://arxiv.org/abs/2405.12218.

## D-042 — Recover EXP-029 setup without changing the quality pilot

- Date: 2026-07-14.
- Status: active; quality execution still pending.
- Evidence: `outputs/exp029_mvsgs_terminal.log` (initial Conda failure); `outputs/exp029_mvsgs_fixed_terminal.log` (detached retry); current retry under `outputs/challengers/mvsgs/hcm0031_public/exp029-fixed3/`.
- Finding: the initial command stopped before model execution because the local Conda configuration used strict channel priority and excluded Python 3.7.13. A conda-forge-only override then showed that exact Python build is currently supplied by the configured defaults channel. The correct minimal fix is `--no-channel-priority` while retaining configured channels. The upstream requirements also request optional FFmpeg/ PyAV extras that are unnecessary for this inference path and fail to build due missing system FFmpeg development libraries.
- Decision: retain the pinned Python 3.7.13 requirement, disable strict channel priority for environment creation, and install the upstream requirements with only `imageio[ffmpeg]` and `imageio[pyav]` removed. Do not alter the checkpoint, input views, target poses, gates, or model code.
- Lifecycle: EXP-029 stays `approved`; setup logs are not quality evidence and do not authorize private rendering or promotion.

## D-043 — Close EXP-029 after decisive public quality failure

- Date: 2026-07-14.
- Status: active; EXP-029 failed and is closed.
- Evidence: `outputs/evaluation/hcm0031_public/mvsgs_gate/gate_result.json`; `outputs/challengers/mvsgs/hcm0031_public/exp029/renders`; `outputs/exp029_mvsgs_retry3.log`; `outputs/exp029_gate_final.log`.
- Mechanics: The launcher recovered the Python 3.7.13/Conda issue, built the pinned CUDA extensions with CUDA 11.6 and GCC 10.4, and rendered exactly 50 legal targets. Full-resolution final rasterization requested 9.95 GiB on a 7.62 GiB GPU; a 0.5 final-level render completed and was resized to native `1320x989` outputs.
- Result: Candidate score `18.169278`, PSNR `10.959292`, SSIM `.243135`, true LPIPS `.892509`, BTS-proxy PSNR `10.617256`, focus ratio `.008684`, and `0/50` frame wins versus baseline score `65.717465`. Native review shows warped/blurred geometry, so this is a valid quality failure rather than a setup failure.
- Decision: Close EXP-029. Do not rescue it with alternate checkpoints, extra views, fine-tuning, resolution sweeps, camera-policy changes, or private renders. Preserve the accepted q97 archive and require a genuinely different approved hypothesis for any next quality work.

## D-044 — Clean closed EXP-029 artifacts

- Date: 2026-07-14.
- Status: completed with explicit user approval.
- Recovery: closure code and canonical result records are committed at `bddc918` before deletion.
- Dry-run: `scripts/report_artifact_cleanup.py` was run in dry-run mode; its unrelated registered cleanup targets were not applied.
- Deleted: dedicated `external/MVSGaussian` checkout, Conda environments `mvsgs`, `mvsgs-build`, and `mvsgs-build10`, and disposable `outputs/challengers/mvsgs/hcm0031_public/exp029` renders/runtime files. These paths are not used by the retained q97 submission or any active experiment.
- Retained: `outputs/evaluation/hcm0031_public/mvsgs_gate/gate_result.json`, `outputs/exp029_mvsgs_terminal.log`, `outputs/exp029_mvsgs_retry3.log`, and `outputs/exp029_gate_final.log`.
- Gate state: EXP-029 remains `failed`; `project_harness.py gate EXP-029` must block reruns.
