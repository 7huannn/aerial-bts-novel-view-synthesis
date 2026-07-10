> Future agents must read this entire file before proposing experiments, modifying training architecture, launching runs, selecting checkpoints, changing evaluation logic, or generating submissions.
>
> Closed directions documented in this file must not be reopened through minor hyperparameter changes, longer budgets, checkpoint swaps, ROI-weight tuning, or renamed profiles unless genuinely new evidence or a materially new representation is introduced.

# Project Status

- Project: Aerial BTS Novel View Synthesis (`aerial-bts-novel-view-synthesis`).
- Canonical audit date: 2026-07-10, Asia/Ho_Chi_Minh.
- Audit phase: Phase A complete; Phase B has not been approved or started.
- Current branch and HEAD at audit start: `breakout-roi-geometry-v1` at `e0e6b033a723942701e1c4a9b4946a8f459862d5`.
- Working tree at audit start: clean.
- Current stopping point: mature per-scene Splatfacto production assets exist for all eight required private scenes; ROI-joint is a validated small-gain reference; ROI-geometry is implementation-valid but failed quality; the Splatfacto checkpoint-refinement path is closed as the main route to score 80+.
- Not performed: training, quality rendering, server jobs, deployment, dataset/camera changes, competition-manifest changes, submissions, deletion, branch checkout, pruning, or cleanup commits.

# Executive Summary

The project solves known-pose aerial novel-view synthesis for scenes dominated by base transceiver station (BTS) towers, antennas, and thin cables. The reported leaderboard context was approximately `55.91240` with an aspirational target of `80+`; this score is not directly comparable to local PSNR.

All eight required private scenes have an inspected step-29999 mature checkpoint. Seven selected production runs are antialiased/no-mask; HCM0249 retains the masked antialiased control because its no-mask result is weaker. HNI0131 uses `phase2-aa-nomask-lessdown-30k-probe-v1`, where `lessdown` means `num_downscales=1` and `resolution_schedule=1500`, not full resolution.

The strongest refinement evidence is ROI-joint at 2k:

- HCM0249: BTS ROI PSNR `24.076806`, a `+0.290287 dB` gain over the mature control ROI; masked heldout PSNR changed by about `-0.027860 dB`. The fresh true-full-frame evaluator reports `22.915151`, but the older control did not have matching render-set/hash provenance, so the apparent `-0.815536 dB` cross-version delta must not be treated as like-for-like.
- HNI0131: BTS ROI PSNR `25.639754`, `+0.263364 dB` over the best mature base; true full-frame PSNR changed from `27.424131` to `27.306747` (`-0.117385 dB`).
- HCM0249 4k reached ROI PSNR `24.094842`, only `+0.018036 dB` beyond 2k, with slightly worse full-frame quality and no meaningful native-scale visual improvement. This track is saturated.
- HCM0249 ROI-geometry 2k reached the 10% Gaussian cap and preserved outside-ROI geometry, but lost `-1.095995 dB` ROI versus ROI-joint 2k and about `-0.347 dB` true full-frame versus the corresponding joint/control render. Native ROI comparisons show jagged, ghosted, blob-like, and cable-like structures. It is failed-quality.

The proposed cleanup retains five practical families and proposes 85 safe deletion paths. Manifest sizes are logical/apparent sizes; hardlink-aware physical recovery is lower. No item marked unknown is safe to delete.

# Current Stopping Point

Stop all further local Splatfacto refinement work:

1. Do not run another HCM0249 refinement.
2. Keep ROI-joint 2k only as a minor-improvement/evaluator reference.
3. Do not tune ROI-geometry.
4. Do not repeat nomask, Stage A, crop Stage-B, selector fallback, no-downscale, budget-ladder, or checkpoint-sweep work.
5. Do not call a local hyperparameter change a breakout architecture.
6. Any next modeling experiment requires separate explicit human approval and must be scene-wide or representation-level, with one predefined pilot and hard success/kill gates.

Evidence: ROI files under `outputs/runs/hcm0249_private/phase2_real/<run>/quality_lab/roi_metrics.json`, `refinement_runtime_evidence.json`, native `*_compare.png` files, commits `a593700` and `e0e6b03`, and profiles/guards in `src/aerial_bts_nvs/pipelines/phase2_real/runner_splatfacto.py`.

# Competition Goal and Known Score Context

- Reported private leaderboard score: about `55.91240` (historical design documents; not independently queryable from this repository).
- Motivating target: `80+`.
- Best public target evidence remains around PSNR `21.51`, far from a demonstrated 80+ path.
- Local metrics are PSNR/SSIM/mean-absolute-error LPIPS proxy, not the competition score.
- Small local ROI gains (`~0.26–0.29 dB`) are useful diagnostics, not evidence of a score-80 path.

Evidence: `breakthrough_audit_report.md`, `aerial_bts_nvs_80plus_strategy_en.md`, `docs/superpowers/specs/2026-07-06-hybrid-target-selector-design.md`, and public metrics under `outputs/runs/hcm0031_public/`.

# Repository Map

| Path | Role | Audit disposition |
|---|---|---|
| `.git/` | Complete local Git object/ref/reflog history; about 6.7 GB | Never delete; Top-5 safety family |
| `src/` | CLI, preparation, runners, refinements, evaluators, submission | Retain; dependency-coupled |
| `tests/` | Split, guard, evaluator, checkpoint, ROI, submission, gate tests | Retain |
| `scripts/` | Run, evaluation, artifact, and submission helpers | Retain |
| `VAI_NVS_DATA/` | Raw competition images, sparse cameras/points, test poses | Never delete |
| `outputs/raw/` | Imported raw scene store | Never delete |
| `outputs/processed/` | Manifests, splits, masks, calibration-derived inputs | Never delete |
| `outputs/runs/` | 73+ GB of runs, including hardlinked exports | Retain selected/manifest-dependent families |
| `outputs_server/` | Server-origin data and partial copied results | Raw/processed unknown; preserve |
| `final/` | Current finalized images and phase3 reports | Never modify in this task |
| `optimize/` | ROI manifest, policy and server helpers | Retain |
| `reports/` | Artifact ledger and manifest dry-run reports | Retain |
| `cleanup/` | Phase A manifests | Retain |

Evidence: `du`, `find`, `stat`, symlink inventory, checkpoint inventory, and ignored/untracked scan on 2026-07-10. Hardlinks mean summed apparent sizes overstate physical disk use.

# Git Branch and Ref Inventory

No remote is configured. No remote branches, tags, stashes, detached worktrees, unreachable objects, or material reflog-only commits were found. `git fsck --no-reflogs --unreachable` returned no objects. All seven non-current local branch tips are ancestors of current HEAD.

| ref name | ref type | latest commit | relationship to current branch | merged status | unique source files | unique configs/profiles | unique tests | unique documentation | unique experiment families | important results | retained information | proposed cleanup status | evidence inspected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `breakout-roi-geometry-v1` | local/current | `e0e6b03` | current HEAD | current | geometry module; joint safety | geometry | geometry/joint/profile/evaluator | none unique | geometry/checkpoint safety | mechanics valid; quality failed | code/history/conclusions | preserve | log, tree, runtime, metrics, images |
| `breakout-roi-joint-v1` | local | `a593700` | direct ancestor | contained | joint module | joint | joint/profile/evaluator | breakout/ledger | ROI-joint | initial invalid; fixed reruns later committed | code, metrics, root cause | preserve | show, tree, diff, checkpoint/runtime |
| `breakout-subject-centric-v1` | local alias | `71c574a` | ancestor/same-tip | contained | none versus aliases | subject-centric | phase2 profiles | strategy/audit | Stage A | below control | metrics/closure | preserve | tree, refs, runs |
| `exp/breakout-local-smoke-v0` | local alias | `71c574a` | ancestor/same-tip | contained | none versus aliases | smoke | profiles/runner | later smoke report | local smoke | mechanics only | guard conclusions | preserve | refs, tree, artifacts |
| `exp/public-config-sweep` | local alias | `71c574a` | ancestor/same-tip | contained | gate/artifact tools | big3dgs/A5000 | gate/profile/submission | A5000 plans | public/big3dgs | no clear win | metrics/closure | preserve | commits/metrics |
| `exp/roi-two-stage-30k` | local | `4bfb705` | ancestor | contained | ROI Stage-B code | crop/full-frame | ROI tests | ROI plan/spec | old Stage-B | full regression | failure/bug history | preserve | exact ref docs/code, artifacts |
| `exp/hybrid-target-selector` | local | `168c0d1` | ancestor | contained | hybrid modules | nearest/blend/warp | hybrid tests | hybrid plan/spec | selector | lost ~11–16 dB | failure results | preserve | exact ref docs/code, JSON |
| `master` | local | `f320e26` | root-side ancestor | contained | base pipeline/evaluator | baseline | base/evaluator/finalizer | pre-server design | baseline/AA/splitfix | foundation | descendants | preserve | log/tree/diff/merge-base |
| current project path | worktree | `e0e6b03` | current branch | active | current tree | current profiles | current tests | current docs | all | clean at audit start | worktree | never delete | worktree porcelain |

Every discovered ref is classified. Branch deletion is not proposed.

# Worktree and Stash Inventory

- One current worktree on `breakout-roi-geometry-v1`, HEAD `e0e6b03`.
- No stashes, detached worktrees, unreachable commits, or unexplained reflog entries.

# Dataset and Required Scenes

| scene | raw path | mature split evidence | targets |
|---|---|---|---:|
| HCM0249 | `VAI_NVS_DATA/phase1/private_set1/HCM0249` | 216 train / 24 heldout | 60 |
| HCM0254 | `.../HCM0254` | 216 / 24 | 60 |
| HCM0276 | `.../HCM0276` | 216 / 24 | 60 |
| HCM1439 | `.../HCM1439` | target-like manifest | 26 |
| HNI0131 | `.../HNI0131` | 216 / 24 | 60 |
| HNI0265 | `.../HNI0265` | target-like manifest | 52 |
| HNI0366 | `.../HNI0366` | target-like manifest | 60 |
| HNI0437 | `.../HNI0437` | target-like manifest | 56 |

Raw images, heldout inputs, test poses, sparse COLMAP binaries, processed manifests, and transforms are never-delete classes.

# Camera and Calibration Assets

Each scene has `cameras.bin`, `images.bin`, `points3D.bin`, and `test/test_poses.csv`. Camera audits consistently select `flip_yz`; alternate modes collapse quality. Splitfix commit `1ef6b00` made real target poses drive target-like heldout and disabled pseudo-target leakage. Do not change calibration/conventions.

# Current Production Pipeline

`raw VAI -> processed manifests/splits/masks -> COLMAP export -> Splatfacto -> render/evaluate -> camera audit/metrics -> phase3 finalize -> final images/reports`.

Core code: `stage_01_inventory.py`, `export_colmap_train.py`, `phase2_real/runner_splatfacto.py`, `splatfacto_runner.py`, `render_eval_splatfacto.py`, `phase3_final/finalize_submission.py`, `scripts/finalize_mixed_submission.py`.

# Current Best Per-Scene Artifacts

All headers loaded with `torch.load(..., mmap=True)`: step 29999, 27 pipeline entries, six optimizers, expected Gaussian tensors.

| scene | selected run tag | checkpoint | step | method | rasterizer | mask | downscale | full PSNR/SSIM/LPIPS-proxy | ROI | provenance | retained reason | alternatives | submission readiness |
|---|---|---|---:|---|---|---|---|---|---|---|---|---|---|
| hcm0249_private | `phase2-aa-control-splitfix-30k` | `.../step-000029999.ckpt` | 29999 | Splatfacto | AA | mask | 2/3000 | 23.730687/.960971/.041698 legacy | 23.786519 | medium/hash absent | ledger best/control | nomask 23.685761; splitfix 22.950272 true/23.760813 masked | checkpoint valid; target renders missing; final uses splitfix |
| hcm0254_private | `phase2-aa-nomask-splitfix-30k` | same pattern | 29999 | Splatfacto | AA | no | 2/3000 | 25.147864/.977393/.035879 | — | high | mature best | splitfix 24.991816 | ready/current |
| hcm0276_private | `phase2-aa-nomask-splitfix-30k` | same | 29999 | Splatfacto | AA | no | 2/3000 | 24.678723/.969342/.037392 | — | high | mature best | splitfix 24.532700 | ready |
| hcm1439_private | `phase2-aa-nomask-splitfix-30k` | same | 29999 | Splatfacto | AA | no | 2/3000 | 27.240735/.976177/.030399 | — | high | ledger best | splitfix 27.207652 | renders exist; final uses splitfix |
| hni0131_private | `phase2-aa-nomask-lessdown-30k-probe-v1` | same | 29999 | Splatfacto | AA | no | 1/1500 | 27.424131/.976671/.027362 | 25.376390/.966013/.035735 | high/hash `8880fcd1...` | strongest base | nomask 27.382305 | ready/current |
| hni0265_private | `phase2-aa-nomask-splitfix-30k` | same | 29999 | Splatfacto | AA | no | 2/3000 | 25.551600/.955531/.035190 | — | high | mature best | splitfix 25.544142 | ready |
| hni0366_private | `phase2-aa-nomask-splitfix-30k` | same | 29999 | Splatfacto | AA | no | 2/3000 | 27.783817/.980114/.026520 | — | high | mature best | splitfix 27.779303 | ready |
| hni0437_private | `phase2-aa-nomask-splitfix-30k` | same | 29999 | Splatfacto | AA | no | 2/3000 | 27.310240/.978749/.028808 | — | high | mature best | splitfix 27.171104 | ready |

Full paths: retention manifest. Hashes: Artifact Ledger.

# Top-5 Retained Families

| rank | family | type | value | logical bytes | limitations |
|---:|---|---|---|---:|---|
| 1 | Mature per-scene production baselines | production | best step-29999 assets plus data/calibration/scaffold | 24,959,651,217 | HCM renders missing/legacy metric |
| 2 | Validated ROI-joint 2k reference | reference | HCM +.290 ROI; HNI +.263; runtime proof | 4,180,907,233 | small/proxy metrics |
| 3 | ROI evaluation/provenance/ledger | tooling | scope/hashes/ledger/compare | 687,482 | legacy gaps |
| 4 | Submission and render pipeline | production/tooling | final, phase3, current manifest dependencies | 7,983,931,904 | manifest not migrated |
| 5 | Checkpoint/run safety infrastructure | safety | Git/source/tests/rebuild/guards | 7,131,627,087 | no dependency lock |

Logical total before document-size correction: 44,256,804,923 bytes.

# Complete Experiment Timeline

| commit/date | family | runs | hypothesis/change | result/verdict | evidence |
|---|---|---|---|---|---|
| `1417bc4..489d12f` | Phase1 | public qfix 1/5/10/30k; HCM10k | classic baseline | target 18.340/19.947/20.744/20.873 | metrics/config |
| `4f3af27` | Phase2 AA | public 5/10/30/50k; private | antialiasing | target 20.057/20.748/20.950/20.968; saturated | metrics |
| `1ef6b00` | splitfix/nomask | private | target-like heldout/optional masks | fixed 4–5dB evaluator defect | commit/tests/ledger |
| `2dba97e..168c0d1` | hybrid | HNI compare-12 | nearest/blend/warp | ~11–16dB below base | compare JSON |
| `55134b2..4bfb705` | Stage-B | HNI crop/full-selected | focused resume | full 25.869595 vs 27.129179 | metrics/docs |
| `9850ce8..649239f` | big3dgs | public 2/8/20k | capacity/full-res | full25.288917,target21.122669; no win | gate |
| `71c574a` | Stage A | HCM3/5/10k | big-equivalent/absgrad/cull | ROI22.116→22.805→23.170 below23.787 | commands/ROI |
| `a593700` dirty | initial joint | HCM2k-a | mixed refinement | stale optimizer/no-op evidence | runtime |
| `e0e6b03` | load safety | valid HCM/HNI | model-only/rebuild/local step | hashes/active refs/updates valid | runtime/tests |
| 2026-07-10 | joint | HCM2/4k,HNI2k | joint loss | small gain; 4k saturation | ROI/provenance |
| `e0e6b03` | geometry | HCM20/2k | ROI geometry/growth | correct mechanics; severe failure | runtime/metrics/images |

# Branch-by-Branch Results

- `master`: required baseline/splitfix/evaluator/finalizer.
- hybrid branch: fallback decisively lost; closed.
- ROI Stage-B branch: crop/full-selected failed; code dependency-coupled.
- public sweep: nomask/lessdown/low-cull/bilateral/big3dgs evidence; retain selected only.
- subject-centric aliases: valid Stage A below control.
- joint: invalid first run, valid fixed 2k reference.
- geometry: correct mechanics, failed quality, current stopping branch.

# Profile-by-Profile Results

| profile | config | validity | result | reuse |
|---|---|---|---|---|
| Phase1 qfix | classic/mask/downscale2 | valid | plateau | history |
| `aa` | AA/mask/downscale2/absgrad | valid | HCM control | production |
| `aa-no-mask` | AA/no-mask/downscale2 | valid | scene-wise best | production |
| nomask-lessdown | AA/no-mask/downscale1/schedule1500 | valid | best HNI0131 | production; not no-downscale |
| bilateral | appearance grid | failed/interrupted | underperformed | closed |
| big3dgs | capacity/no-downscale | mechanics valid | no clear win | closed |
| subject-centric | classic/downscale1/absgrad/cull.005/maxratio10 | valid | below control | closed |
| old Stage-B | crop/full-selected resume | mixed | full regression | closed |
| joint | model-only/mixed ROI-full | valid after fix | small/saturated | reference |
| geometry | ROI geometry/capped growth | implementation-valid | failed | no tuning |

# Scene-by-Scene Results

| scene | selected full | alternative/refinement | conclusion |
|---|---:|---|---|
| HCM0249 | 23.730687 legacy | nomask23.685761;joint+.290ROI;geometry−1.096ROI | stop |
| HCM0254 | 25.147864 | splitfix24.991816 | nomask |
| HCM0276 | 24.678723 | splitfix24.532700 | nomask |
| HCM1439 | 27.240735 | splitfix27.207652;server40k27.153908 | nomask |
| HNI0131 | 27.424131 | joint+.263ROI/full−.117 | base+reference |
| HNI0265 | 25.551600 | hybrid failed | nomask |
| HNI0366 | 27.783817 | splitfix27.779303 | nomask |
| HNI0437 | 27.310240 | splitfix27.171104 | nomask |

# Valid Runs

Eight selected mature runs; HCM valid joint2k-b; HNI joint2k-a. Joint4k is valid/saturated. Geometry verify/2k are valid-mechanics/failed-quality. Stage A and public big3dgs are valid but closed.

# Invalid or No-Op Runs

HCM joint2k-a had stale optimizer references and stale evaluator evidence; ROI exactly equaled control. Verify-20-a incomplete. Dry-runs have zero batches. Stage-B debug/stale resumes are not quality results.

# Failed Quality Runs

Geometry HCM2k: ROI22.980811,full22.569934,ROI proxy.045896, severe artifacts. Stage-B HNI:25.869595 vs27.129179. Hybrid: ~11–16dB losses. Bilateral debug heldout10.782439,target11.031550; bilateral5k 21.434753/19.721774. FPS variants underperformed.

# Saturated Experiment Tracks

Public AA target30k20.950215→50k20.967724. Stage A stayed below control. Joint2k24.076806→4k24.094842 with worse full. Nomask/lessdown local sweeps are closed after best retention.

# Superseded Runs

All non-selected baselines/proofs/verifications are path-listed in the deletion manifest. Superseded remains conditional on backup/approval.

# Incomplete or Missing-Artifact Runs

HCM control lacks target renders/export dataset. Bilateral-30k stopped6300, nomask-bilateral2800, low-cull7200. Server copies lack checkpoints. Informal no-downscale artifact is unidentified. No lockfile/complete environment spec; pyproject has no dependencies and missing README.

# Bugs Found and Fixed

1. Split bug `1ef6b00`.
2. Optional masks tested.
3. Stage-B stale resume/local budget `053db3e`,`1181880`.
4. Stale optimizer fixed by model-only/rebuild.
5. Local step separated from maturity origin30000.
6. Evaluator scope/hash fixes.
7. Output root collision guards.
8. Local/server/iteration guards.
9. Optimizer rebinding after geometry growth.

# Stale Optimizer Root Cause and Fix

Splatfacto load replaces Gaussian `Parameter` objects, so pre-load optimizers referenced discarded tensors. Current joint trainer loads model state only, reconstructs optimizers, resets local step, preserves maturity origin, requires equal pipeline hashes, and records parameter IDs/gradients/deltas/schedulers/scaler. Valid evidence confirms active refs and updates.

# Checkpoint Loading and Optimizer Safety

Mature checkpoints are standard Splatfacto. Joint checkpoints require joint registration/code. Custom load sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`; dynamic methods register joint/geometry. Removing modules breaks registry/tests, so no source deletion.

# Evaluation and Provenance Rules

Prefer fresh full-frame; separate masked; compare matched scene/split/scope/hashes; treat unhashed cache as legacy; target count is not quality; LPIPS/DISTS are MAE proxies; native-scale review required.

# Render-Set and ROI-Manifest Hashing

ROI SHA `3131ff73cc934edc7221f56d55fc63fc0a62003c8bc322414c0f33a2d2761cc2`.

- HCM joint2k: `f717c74c2df011157254631a6612119b7ab39ddaca435a131d1895fa71e989e5`
- HCM joint4k: `629afb00019e2b791d372670c0dfda61a35561178fb331bbf24f419fcc1eeb7a`
- HCM geometry: `048f080709b7f17cb9cb47ac0aacbdca1384f1144541ca13852967b45c414778`
- HNI lessdown: `8880fcd1557f0f046f105a487167213886e697c936fe5a4e5b21a8453dbbb4af`
- HNI joint: `19f6ee364a857399c1b480fb655d70ec040b6e263c038e537563265be7fe0c19`

Legacy controls lack hashes.

# Metric Definitions

PSNR/SSIM higher better; `lpips_proxy` lower better and not true LPIPS. Full covers all pixels; masked is limited scope. BTS ROI comes from `optimize/roi_manifest.json` over 24 heldout frames.

# Exact Metrics Tables

## Mature

| scene | full PSNR | SSIM | proxy | masked |
|---|---:|---:|---:|---:|
| HCM0249 control | 23.730687 legacy | .960971 | .041698 | — |
| HCM0254 |25.147864|.977393|.035879|25.033060|
| HCM0276 |24.678723|.969342|.037392|24.597456|
| HCM1439 |27.240735|.976177|.030399|27.273976|
| HNI0131 |27.424131|.976671|.027362|27.465209|
| HNI0265 |25.551600|.955531|.035190|25.690562|
| HNI0366 |27.783817|.980114|.026520|27.894123|
| HNI0437 |27.310240|.978749|.028808|27.241044|

## Stage A

| tag | full | ROI | ROI SSIM | ROI proxy |
|---|---:|---:|---:|---:|
| 3k-b |22.043433|22.115932|.945250|.052282|
| 5k-a |22.771661|22.805141|.952118|.048068|
| 10k-b |23.183488|23.169906|.955359|.045703|
| control |23.730687 legacy|23.786519|.960167|.042809|

## ROI refinement

| tag | validity | true full | masked | ROI | ROI SSIM | ROI proxy |
|---|---|---:|---:|---:|---:|---:|
| HCM control |legacy|23.730687 legacy|—|23.786519|.960167|.042809|
| HCM joint2k-a |invalid|22.916934|23.730687|23.786519|.960167|.042809|
| HCM joint2k-b |valid|22.915151|23.702827|24.076806|.962032|.040934|
| HCM joint4k |saturated|22.882522|23.656110|24.094842|.962143|.040816|
| HCM geometry |failed|22.569934|23.315309|22.980811|.952682|.045896|
| HNI base |valid|27.424131|27.465209|25.376390|.966013|.035735|
| HNI joint |valid|27.306747|27.367571|25.639754|.967712|.034439|

## Public

| tag | heldout | target | verdict |
|---|---:|---:|---|
| AA30k |23.152418|20.950215|superseded|
| AA50k |23.070304|20.967724|saturated|
| nomask30k |27.808246|21.357664|history|
| lessdown |27.906065|21.348885|history|
| FPS-lessdown |25.972130|21.511609|unstable|
| big3dgs20k |25.288917|21.122669|no win|
| bilateral5k |21.434753|19.721774|failed|

# Native-Scale Visual Findings

Joint2k gains subtle; joint4k no meaningful visual improvement; HNI joint subtly improves thin structure with worse full. Geometry frame `DJI_20241229095211_0088_V_compare.png`/montage shows jagged ghosted lattices, blobs and cable artifacts. Stage A no BTS win. Hybrid visibly far below base.

# Current Code Profiles and Guards

`ALLOW_FULL_TRAIN`, `ALLOW_BREAKOUT_PILOT`, `ALLOW_BREAKOUT_10K`, `ALLOW_BREAKOUT_4K`, `ALLOW_BREAKOUT_GEOMETRY`, and `ALLOW_SERVER_PROFILE` enforce local/iteration gates. Geometry is local-4060/2k-only. Existing output roots are refused. Local steps are separate from maturity origin.

# Artifact Ledger

| scene | checkpoint bytes | SHA-256 |
|---|---:|---|
| HCM0249 |959421613|`2c9094443f5f77f677dbba3d7659bc0d3600d445ac142f60dbe2d0837bc4a26e`|
| HCM0254 |822724141|`d3846e5243bdd1321ca49fb9fb6476783f75055558175b6441c42f5b2bacf062`|
| HCM0276 |1145927533|`5c065ebded1d1ec7547b82e13c286d156d9b5e8095c5417d257cd779ce6cf182`|
| HCM1439 |972168493|`540a9e9e275556d142fce82844fdc091841ebad61581d99aa53fe035b5c7ce79`|
| HNI0131 |867289069|`8653ae5ed445064e330fef1ffd1f7ae07fd032d73fcce17cc3800b02e33b159f`|
| HNI0265 |1009431853|`82730ac05ecf74a54175218de3e2bc175b3975bd404aa240a3bb033a6f91e87a`|
| HNI0366 |1018869805|`c90f1822af312d786dcc7cced3e3a6884181e7369aefdd38fd871928e80bdbef`|
| HNI0437 |791433901|`ac6a4f454b78e4d6042c6b76636939d20519a51dbfb8e0c7e7b447bff006a2cb`|

Full ledger: `reports/phase2_real_artifact_ledger.csv/.md`.

# Submission and Manifest Status

Current phase3 is ready for eight scenes, using older splitfix for HCM0249/HCM1439, selected HNI lessdown, and selected nomask for five. Dry-run returned `do_not_apply` because HCM control lacks target renders. No manifest changed. Policy-referenced HCM nomask/HNI non-lessdown are retained.

# Closed Directions — DO NOT REPEAT

Evidence: `SA` Stage A ROI22.116/22.805/23.170 vs23.787; `RJ` joint gains+.290/+.263 and 4k+.018; `RG` geometry ROI−1.096/full≈−.347/artifacts; `NM` all scenes covered; `ND` informal poor plus big3dgs no-win and lessdown=1; `SB` Stage-B−1.260/hybrid double-digit losses; `GUARD` current guards/dry-run.

| # | closed direction | verdict/learning | reopen requirement |
|---:|---|---|---|
|1|Stage A-only|`SA`, below control|new representation+approval|
|2|Stage A15/20/30k|10k below, escalation unjustified|architecture gate|
|3|More big-equivalent|`SA`; big3dgs no win|representation change|
|4|More absgrad-only|already active/no breakout|new mechanism|
|5|More quality-cull|cull.005/low-cull failed|new rationale|
|6|More HCM joint budgets|small2k/saturated4k|new architecture|
|7|Joint4/6/8/10k|+.018/worse full|material method|
|8|ROI loss-weight sweeps|minor gain not breakout|new loss representation|
|9|Full/ROI ratio sweeps|65.15/34.85 small|new architecture|
|10|ROI context sweeps|same ceiling|new context representation|
|11|ROI edge tuning|same ceiling/proxy|new learned formulation|
|12|Checkpoint sweeps|best bases audited|representation change|
|13|Any HCM refinement|`SA`,`RJ`,`RG` exhausted|separate architecture|
|14|Geometry growth cap|cap reached/correct/failure|different representation|
|15|Geometry margin|artifacts method-level|different representation|
|16|Geometry window|controlled window failed|different representation|
|17|Geometry split/clone|120866/13247 and failed|different representation|
|18|Geometry longer|severe at2k|forbidden in method|
|19|More ROI densification|outside preservation insufficient|new representation|
|20|Repeat nomask|all scene coverage|contradictory hash-valid evidence|
|21|Repeat full-res|poor/no-win|new evidence/gate|
|22|Call lessdown no-downscale|config proves downscale1|factual|
|23|Old crop Stage-B|failed/stale resume|different representation|
|24|Exported crop retrain|harms global|scene-wide architecture|
|25|Global-local expert|not approved/implemented|separate explicit approval|
|26|Small knob called breakout|tuning ceilings|representation novelty|
|27|Mature geometry called new|joint/geometry inherit it|non-inherited geometry|
|28|Run because close|+.018 is saturation|preregistered gate|
|29|Longer without gate|AA30→50/joint2→4 negligible|success/kill gate|
|30|Server before local gate|code blocks|post-gate approval|
|31|Manifest without provenance|dry-run do-not-apply|hash-valid renders/approval|

# Evidence Required to Reopen Closed Directions

Material evidence or representation-level change; not renamed knobs; one preregistered local pilot with full/ROI/perceptual/native/runtime/storage gates and kill conditions; matching hashes/scopes; separate explicit human approval.

# Allowed Next Architecture Direction

Current checkpoint refinement is closed for 80+. Separately approved proposals may use scene-wide training from scratch, a genuinely different representation, a model not inheriting mature geometry, or one large architecture pilot with hard gates. Do not implement during cleanup.

# Forbidden Next Actions

No training, refinement, quality rendering, server/deploy/submission/manifest/data/calibration changes, HCM refinement, ROI tuning, checkpoint/budget sweeps, repeated nomask/no-downscale/Stage A, global-local expert, or renamed Gaussian refinement.

# Reproducibility Commands

```bash
git status --short --branch
PYTHONPATH=src /home/thuan/miniconda3/envs/py311/bin/python -m unittest \
  discover -s tests -p 'test_*.py' -q
```

```bash
/home/thuan/miniconda3/envs/py311/bin/python -c \
  "import torch; x=torch.load('CHECKPOINT',map_location='cpu',mmap=True,weights_only=False); print(x['step'],sorted(x),len(x['pipeline']))"
```

```bash
PYTHONPATH=src python scripts/eval_roi_and_provenance.py \
  --project-root . --scene-id hcm0249_private --pipeline-name phase2_real \
  --output-tag breakout-roi-joint-v1-hcm0249-2k-b \
  --policy-path final/_reports/policy_nomask_refresh.json \
  --roi-manifest-path optimize/roi_manifest.json
```

Training commands are preserved but closed.

# Required Files and Dependencies

Raw/processed/calibration data; selected/current-manifest runs; source/scripts/tests/pyproject; external Nerfstudio/PyTorch/gsplat/Pillow/numpy environment at `/home/thuan/miniconda3/envs/py311`; ROI evaluator/manifest; final/phase3; Git/bundle/backup. Risk: no lockfile/complete environment file.

# Files That Must Never Be Deleted

`.git`, raw/processed data, cameras/calibration/sparse/test poses, final competition metadata, package specs, canonical/manifests, bundles/backups, selected/manifest checkpoints, checkpoint classes, evaluator/provenance, ledgers, submission scripts.

# Proposed Top-5 Retention Plan

Exact paths/dependencies: `cleanup/proposed_retention_manifest.tsv`. Directory contents/sizes were inspected. No retained path is safe-to-delete.

Phase A retention-manifest SHA-256: `8ded882dd9da84c7ecefae54b78923ee21ebad40ca8920f980bd7622b7ec5341`.

# Proposed Deletion Manifest Summary

- `cleanup/proposed_deletion_manifest.tsv`
- SHA-256 `731e7253d73e4e160dea9375af7f0fba587aac6bbdf3a4d8c4a654caa3a9fb7a`
- 85 safe paths
- 69,405,918,662 logical bytes
- 53,880,369,152 estimated physical bytes after hardlinks
- 38 superseded; 15 failed-quality; 14 disposable verification; 1 stale cache; 6 saturated; 6 dry-run; 4 interrupted; 1 invalid/no-op
- 2 unknown/unsafe paths totaling 874,383,090 logical bytes
- Backup required; no source/config/test/profile deletion.

# Ambiguous Items Requiring Human Review

1. `outputs_server/raw` 103,384,633 bytes, unknown lineage, unsafe.
2. `outputs_server/processed` 770,998,457 bytes, unknown lineage, unsafe.
3. HCM control legacy metric/hash conflict.
4. Informal no-downscale artifact unidentified.
5. Runtime versions unlocked.

No Git ref requires review; branch deletion still needs separate approval/bundle.

# Backup and Recovery Plan

Exact approval was received with the deletion manifest unchanged at SHA-256 `731e7253d73e4e160dea9375af7f0fba587aac6bbdf3a4d8c4a654caa3a9fb7a`.

- Snapshot commit: `6206cf2bd62bccbbca9da2bf138dd3ea44b381c6` (`chore: snapshot project before top5 cleanup`).
- Annotated tag: `pre-top5-cleanup-20260710T125107Z`.
- All-refs bundle: `/media/thuan/Workspace/backups/aerial-bts-nvs-top5-20260710T125107Z/aerial-bts-nvs-all-refs.bundle`.
- Bundle SHA-256: `83d03fff37e4a1654e452b9e8687211cad1a11430910707917c00d0cf6b51bb6`; `git bundle verify` passed and reported complete history.
- External-to-project archive: `/media/thuan/Workspace/backups/aerial-bts-nvs-top5-20260710T125107Z/aerial-bts-nvs-approved-deletions-and-state.tar.zst` (stored outside the project but on the same `/media/thuan/Workspace` filesystem).
- Archive size: 46,853,935,554 bytes; SHA-256 `0c8552661987f0b6d9dc9fccfbffc368817f35def70de77c05fa4eb35dd021ec`.
- Inventory: 85 approved roots, 19,297 files, 1,079 directories, 69,405,918,489 inventoried file bytes, and 20,387 archive entries. Inventory and archive listing are under the backup directory's `backup_control/` directory.
- Verification: independent archive checksum passed; full archive listing opened successfully; canonical record, both manifests, bundle, and inventory were present; a real artifact extraction matched SHA-256 `27d4db27377f3fc14386ac2291e9aa65934ed4ffc3a9befbb277674f253bb8a1` before deletion.

The verified snapshot, bundle, archive, checksum, and inventory are the recovery sources. On any post-deletion validation failure, restore affected approved paths from the archive and re-run validation before continuing.

# Final Project State

Phase B backup gates passed. The exact approved Top-5 remains: mature per-scene production baselines; validated ROI-joint 2k reference; ROI evaluation/provenance/artifact ledger; submission/render pipeline; core checkpoint/run safety infrastructure. Controlled deletion is authorized only for the 85 safe manifest rows; the two unknown `outputs_server` paths remain protected.

Exact approval phrase:

`APPROVE TOP5 AND EXECUTE CONTROLLED CLEANUP`

Similar wording is not approval.

+## Phase B Controlled Cleanup Record

### Approved Top-5

1. Mature per-scene production baselines.
2. Validated ROI-joint 2k reference.
3. ROI evaluation/provenance/artifact ledger.
4. Submission/render pipeline.
5. Core checkpoint/run safety infrastructure.

### Final Retained State

All 54 paths in cleanup/proposed_retention_manifest.tsv resolve after cleanup. They cover 14 production/reference/manifest run roots; raw, processed, camera, calibration, and test-pose data; scaffold/environment evidence; ROI evaluation and artifact ledgers; final submission artifacts and scripts; source, tests, configuration, plans, documentation, Git history, and cleanup control documents. cleanup/executed_deletion_manifest.tsv is additionally retained as the authoritative execution audit. The two human-review paths, outputs_server/raw and outputs_server/processed, remain untouched.

### Actual Deleted Paths

Exactly 85 approved paths were deleted; no source, configuration, test, or competition-manifest path was deleted. The required columns and per-path recovery notes are also recorded in cleanup/executed_deletion_manifest.tsv.

- `outputs/runs/hcm0031_public/big3dgs_gate/phase2-a5000-big-20k-localtest`
- `outputs/runs/hcm0031_public/big3dgs_gate/phase2-a5000-big-8k-localtest`
- `outputs/runs/hcm0031_public/big3dgs_gate/phase2-a5000-big-smoke-2k-localtest`
- `outputs/runs/hcm0031_public/big3dgs_gate/phase2-local-big-smoke-2k`
- `outputs/runs/hcm0031_public/phase1_real/phase1-real-qfix-10k`
- `outputs/runs/hcm0031_public/phase1_real/phase1-real-qfix-1k`
- `outputs/runs/hcm0031_public/phase1_real/phase1-real-qfix-30k`
- `outputs/runs/hcm0031_public/phase1_real/phase1-real-qfix-5k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-10k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-30k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-50k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-5k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-bilateral-30k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-bilateral-5k`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-bilateral-debug-1`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-30k-public-v1`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-bilateral-lessdown-30k-public-v1`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-fps-lessdown-30k-public-v1`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-lessdown-30k-public-v1`
- `outputs/runs/hcm0031_public/phase2_real/phase2-aa-nomask-lowcull-30k-public-v1`
- `outputs/runs/hcm0249_private/phase1_real/phase1-real-qfix-10k`
- `outputs/runs/hcm0249_private/phase2_real/breakout-local-smoke-v0`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-geometry-v1-hcm0249-2k-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-geometry-v1-hcm0249-dryrun-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-geometry-v1-hcm0249-verify-20-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-2k-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-2k-model-only-dryrun-v1`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-4k-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-4k-dryrun-v1`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-model-only-dryrun-v1`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-verify-20-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-verify-20-b`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-verify-final-20-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-roi-joint-v1-hcm0249-verify-update-20-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-subject-centric-v1-hcm0249-10k-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-subject-centric-v1-hcm0249-10k-b`
- `outputs/runs/hcm0249_private/phase2_real/breakout-subject-centric-v1-hcm0249-3k-a`
- `outputs/runs/hcm0249_private/phase2_real/breakout-subject-centric-v1-hcm0249-3k-b`
- `outputs/runs/hcm0249_private/phase2_real/breakout-subject-centric-v1-hcm0249-5k-a`
- `outputs/runs/hcm0249_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hcm0249_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hcm0254_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hcm0254_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hcm0254_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs/runs/hcm0276_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hcm0276_private/phase2_real/phase2-aa-20k`
- `outputs/runs/hcm0276_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hcm0276_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs/runs/hcm1439_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hcm1439_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hni0131_private/hybrid_selector/cmp-hni0131-12`
- `outputs/runs/hni0131_private/hybrid_selector/smoke-cli`
- `outputs/runs/hni0131_private/hybrid_selector/smoke-task3`
- `outputs/runs/hni0131_private/hybrid_selector/smoke-task4`
- `outputs/runs/hni0131_private/phase2_real/breakout-local-smoke-v0`
- `outputs/runs/hni0131_private/phase2_real/breakout-local-smoke-v1`
- `outputs/runs/hni0131_private/phase2_real/breakout-subject-centric-v1-dryrun-20260709a`
- `outputs/runs/hni0131_private/phase2_real/breakout-subject-centric-v1-smoke-a`
- `outputs/runs/hni0131_private/phase2_real/breakout-subject-centric-v1-stageb-dryrun-20260709a`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-control-splitfix-30k`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-mixed-stageb-5k-smoke`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-mixed-stageb-5k-v1`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-roi-stageb-30k`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-roi-stageb-30k-debug`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-roi-stageb-30k-debug2`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-roi-stageb-30k-v2`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-roi-stageb-30k-v4`
- `outputs/runs/hni0131_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs/runs/hni0131_private/phase2_real/stageb-smoke-hni0131`
- `outputs/runs/hni0265_private/hybrid_selector/cmp-hni0265-12`
- `outputs/runs/hni0265_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hni0265_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hni0265_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs/runs/hni0265_private/phase2_real/stageb-smoke-hni0265`
- `outputs/runs/hni0366_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hni0366_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hni0366_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs/runs/hni0437_private/phase2_real/phase2-aa-1k`
- `outputs/runs/hni0437_private/phase2_real/phase2-aa-30k`
- `outputs/runs/hni0437_private/phase2_real/phase2-aa-splitfix-30k`
- `outputs_server/runs/hcm0031_public/phase2_real/phase2-aa-nomask-bilateral-lessdown-30k-public-v1`
- `outputs_server/runs/hcm1439_private/phase2_real/phase2-aa-nomask-fps-lessdown-4090-40k`
- `.pytest_cache`

### Deletion and Storage Result

- Deletion operations: 85 succeeded, 0 failed.
- Approved logical bytes removed: 69,405,918,662.
- Estimated physical recovery before cleanup: 53,880,369,152 bytes.
- Actual project allocated-byte recovery: 53,885,702,144 bytes (5,332,992 bytes above estimate); filesystem available-space delta corroborated 53,885,657,088 bytes.
- Final project size: 37,614,240,302 apparent bytes; 37,675,003,904 allocated bytes.

### Validation Results

- Python compile: passed for src, scripts, and tests.
- Imports: representative common, ROI geometry/joint, phase-2, phase-3, and CLI modules passed. An initial validation command named nonexistent aerial_bts_nvs.checkpoint_io; the module was absent in the protected snapshot, so the command was corrected and no restoration was required.
- Tests: 129/129 passed via standard-library unittest discovery.
- CLI dry-runs: package help, ROI evaluator help, and submission-finalizer help passed; no training or quality rendering ran.
- Checkpoints: 14/14 retained checkpoint ZIP headers/serialization metadata inspected successfully, including all eight mature scene selections and both ROI-joint references.
- Required scene coverage: 8/8 private scenes are ready; retained source scenes, test poses, run roots, target renders, and final scene roots resolve.
- Cameras/calibration: 8/8 retained camera files and 8/8 private test-pose files resolve.
- Evaluator/provenance: ROI manifest, ROI-joint references, comparison ledgers, and evaluator script resolve.
- Submission pipeline: all eight inputs in final/_reports/phase3_manifest.json resolve; the competition manifest is unchanged from the protected snapshot.
- Manifest checks: 54/54 retained paths resolve, 85/85 approved deletion paths are absent, and 2/2 human-review paths remain.

### Git and Recovery Metadata

- Pre-cleanup commit: 6206cf2bd62bccbbca9da2bf138dd3ea44b381c6.
- Pre-cleanup tag: pre-top5-cleanup-20260710T125107Z.
- Cleanup commit: `3d4b8a8c0cd728c56689efc85612359aa3e8c315` (`chore: retain top5 project state and remove obsolete artifacts`).
- Backup and bundle paths/checksums are recorded in **Backup and Recovery Plan** above.

### Unresolved Risks and Stopping Point

The two unknown outputs_server data roots still require human lineage review. The HCM control legacy metric/hash conflict, unidentified informal no-downscale artifact, and unlocked runtime versions remain unresolved. The archive is outside the project but on the same filesystem, so an independent-volume copy would improve disaster tolerance.

The project stops at a consolidated, validated Top-5 state. Existing Splatfacto checkpoint refinement is closed as the main score-80+ strategy; ROI-joint 2k remains only a validated minor-improvement/evaluator reference. The only allowed next architecture direction is the materially different direction stated in **Allowed Next Architecture Direction**. Closed experiments in **Closed Directions — DO NOT REPEAT** must not be repeated without the documented reopening evidence.

# Changelog

- 2026-07-10: Phase A consolidation created after all-ref, storage, checkpoint, config, metric, provenance/runtime, visual, manifest, and dependency audit. No deletion or experiment performed.
- 2026-07-10: Standard-library test discovery ran 129 tests successfully. The environment has no `pytest` module, so `unittest` is the canonical validation command.
- 2026-07-10: Approved Phase B cleanup deleted 85 exact manifest paths with zero failures after verified snapshot, tag, bundle, and external archive; all post-cleanup validation passed and 53,885,702,144 allocated bytes were recovered.
