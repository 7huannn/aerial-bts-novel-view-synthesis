# Current project status

Updated: 2026-07-13, Asia/Ho_Chi_Minh. Recheck Git state rather than assuming a recorded SHA remains current.

Workflow state: Codex is the only supported assistant. It must load the complete repository harness before every task and write all affected project context back before handoff. Any execution estimated above 15 minutes is handed to the user with complete commands and requirements; Codex records no outcome until the user returns verifiable results.

## Executive state

The project renders known-pose aerial BTS novel views from organizer images, camera calibration, COLMAP geometry, and test poses. Its permanent objective is a stable, reproducible competition score of `80+` without reconstruction regressions. The historical private leaderboard context is approximately `55.91240`, leaving an unverified gap of about `24.09` points; repository evidence cannot query or independently verify that score or decompose the gap because official PSNR normalization is unknown.

All eight private scenes now have verified EXP-026 production-all-images step-29999 Splatfacto artifacts and exactly 434 target renders. The upload candidate is `outputs/submissions/phase1-all-images-q97.zip`: 323,512,840 bytes, 8 scenes, 434 RGB images, SHA-256 `663357cfa68cba2d0c4835760c5f462f7275ad7686d96db19c984b45d3d4c7f2`. The existing Splatfacto checkpoint-refinement family remains closed as a route to 80+: the strongest valid result was only a small ROI gain, longer refinement saturated, and geometry refinement introduced severe artifacts.

FeatSplat is now closed. EXP-020 completed its single approved same-50-view public pilot but regressed PSNR by `-1.012485 dB`, worsened SSIM/proxy, won `0/50` frames, and showed large gray holes plus smeared BTS/background structures at native scale. Taming-3DGS integration, latent/resolution/budget rescue sweeps, private training, and server scaling are not approved.

EXP-021 completed and failed its preregistered gate. The FreGS-style loss improved exact matched PSNR by only `+.016650 dB`, focus sharpness by `4.95%` versus the required `10%`, and BTS-proxy PSNR by `+.130196 dB` versus the required `+.30 dB`. SSIM, MAE, and true LPIPS improved slightly, including LPIPS `.180120` to `.173027`, but native results were nearly indistinguishable and thin BTS clarity remained inadequate. Its 668-file, 2.57 GB failed run was deleted after explicit approval; compact evidence and reproducibility code remain.

Cycle 1 closed EXP-022. Its pinned official SAD-GS process passed environment and extension preflight, then failed at iteration 0 while computing initial multiscale structure tensors: Torch reported 6.30 GiB in use on the 7.62 GiB device and could not allocate another 1.46 GiB. The preregistered 8 GB kill gate therefore closes SAD-GS without rescue. No checkpoint, renders, or quality metrics exist, so the method's quality hypothesis remains untested.

Cycle 2 closed EXP-023 SAGS before approval. Its curvature-aware population and graph-constrained displacement match the local failure mechanism, but benchmark-only evidence, unverified hardware feasibility, and absent official-score normalization do not support a realistic 70–80 score claim. No paid compute, adapter, or mechanics run is justified. The project is research-only until a candidate has direct evidence strong enough to support that score range.

Cycle 3 targeted screen: GaussianPro is the strongest remaining causal lead because it uses multi-view patch matching and progressive propagation to create positioned/oriented Gaussians in SfM-underrepresented regions—the exact failure indicated by the `.810403` ROI-support correlation. Its official paper reports a `+1.15 dB` Waymo gain over 3DGS and gains on Mip-NeRF360, but this is not aerial BTS evidence and cannot be translated into the unknown official score. SCGaussian reports more than `2 dB` ablation gains in few-shot settings, but assumes sparse-view matching-prior training and is not validated for this 200-image aerial regime. 2DGS improves surface accuracy, while Vol3DGS improves rasterization alpha; neither directly supplies missing COLMAP support. SAGS and SAD-GS are closed as recorded. No screened method currently satisfies the 70–80 candidacy gate, so no experiment or paid compute is authorized.

Cycle 4 expanded screen: ARSGaussian/RSGaussian are the best domain match because they use LiDAR-constrained aerial Gaussian densification; the project has no LiDAR artifact and the contest forbids outside scene data, so they are not legal candidates. Horizon-GS is aerial-specific but solves aerial/street view imbalance with a purpose-built mixed dataset, not this single aerial BTS scene. CoMapGS uses MASt3R covisibility maps and enhanced initialization, but its evidence is sparse-view LLFF/Mip-NeRF360. TWINGS reports stronger 12/24-view sparse results with warp-aligned initialization, but has no aerial/BTS validation or verified score mapping. Initialize-to-Generalize reports initialization gains on LLFF/Mip-NeRF360, while InstantSplat targets 2–3-image SfM-free reconstruction; both are regime mismatches. These are research priors, not measured project results. No candidate satisfies the 70–80 gate; no row or paid execution is authorized.

Cycle 5 official-rule and aerial-domain screen: the public AI Race 2026 API describes this task as reconstructing a BTS station and surroundings from 100–300 drone RGB images and rendering 20–50 unseen target views; the public rules define automatic leaderboard scoring plus manual quantitative/qualitative evaluation and compliance review, but publish no documentation-point weight. “BTS” is the telecom base-transceiver-station task, not a behind-the-scenes write-up. The closest current domain paper is HiDeGS (June 2026), which reports UAV-only validation on ISPRS/WHU scenes and compares against 3DGS, RaDeGS, GaussianPro, and PGSR. At the end of this screening cycle its official implementation and matched project score had not yet been verified; the subsequent repository audit is recorded in Cycle 6. ProDiG and AnyCity use diffusion priors for aerial-to-ground or sparse aerial reconstruction, but their training/regime and reproducibility evidence are not matched to this fixed-pose, 100–300-image contest. No candidate passes the 70–80 candidacy gate.

Cycle 6 approved EXP-024 HiDeGS: the official HiDeGS repository is now pinned at `2fca02144b576e41afbf7a1dd5de35554e936d66` under `external/HiDeGS`. Its public code combines frequency-spatial regularization with scale control, monocular-depth/normal uncertainty, and multiview NCC/geometry consistency; its reported UAV scenes contain 78–367 images, making the regime substantially closer than prior sparse-view candidates. The prepared launcher uses only organizer images for depth-prior generation, the unchanged 200-image HCM0031 export, a 3k public pilot, exact 50 target cameras, and the frozen gate. Preflight reached all 200 depth maps and text-COLMAP calibration. Setup recovery also added a Torch-only equivalent for HiDeGS's sole PyTorch3D operation (`quaternion_to_matrix`), verified by train import and rotation checks. The pilot then completed 3k training and 50 renders but failed every quality gate: full PSNR `18.601704` (`-3.011159 dB`), SSIM `.603821`, LPIPS `.297560`, BTS ROI PSNR `20.221064` (`-1.821979 dB`), and focus ratio `.172326`. Peak VRAM was `3541 MiB`; no rescue is authorized. The launcher and evaluator compatibility fixes are retained for provenance.

Cycle 7 closed EXP-024: the HiDeGS mechanism completed legally and within the 8 GB hardware gate, but materially regressed global appearance, thin-structure ROI quality, sharpness, and LPIPS. The exact 50-render gate result is `outputs/evaluation/hcm0031_public/hidegs_gate-final/gate_result.json`; no HiDeGS iteration, depth, resolution, loss-weight, or representation rescue is approved.

Cycle 8 cleaned closed challengers: dedicated FeatSplat and HiDeGS Conda environments, recoverable method checkouts, package/download caches, failed retry datasets, depth weights/maps, checkpoints, renders, and copied point clouds were removed after compact evidence was retained. Root filesystem usage fell from `235 GB` to `142 GB` (approximately `93 GB` reclaimed); only `base` and `py311` Conda environments remain. See D-032.

Cycle 9 found two score-path defects without changing the model. First, the mixed final directory had no strict archive builder; the legacy generic packager cannot represent per-scene selected tags and uses internal lowercase scene IDs. The new package-only validation produced `outputs/submissions/phase1-current-verified.zip` with exactly 8 scenes and 434 RGB images, SHA-256 `1d85afe8024e468d2f22be35bc7d0b7af270cb6f62cdc83181e9abff4e4184af`. Second, every current final checkpoint trained on only 90% of organizer images after profile selection, while the pipeline already supports production retraining on all images. Target `.JPG` files were also serialized with Pillow's default quality 75; the public renderer recorded pre-serialization PSNR `21.678765` versus `21.612863` after saved files, proving `.065902 dB` avoidable codec loss. EXP-025's standalone rerender produced no image because the cleaned gsplat JIT cache could not rebuild with the retained toolchain; this is execution evidence, not a quality verdict. EXP-026 is the approved production correction: all-image retraining plus quality-100 4:4:4 JPEG and strict packaging.

Cycle 10 completed EXP-026 and EXP-027. All eight selected profiles trained from scratch for 30k iterations on all 1,732 legal organizer images; every export and camera audit passes, each scene has a step-29999 checkpoint, and target counts are `60/60/60/26/60/52/60/56 = 434`. The strict quality-100 archive was structurally correct but measured 602,803,544 bytes, exceeding the official portal frontend's `350*1024*1024` ZIP limit. A full 434-image sweep selected optimized quality 97 4:4:4 as the highest safe setting: quality 98 projected only about 1.1 MB raw headroom before ZIP overhead, whereas q97 produced the verified 323,512,840-byte archive with 43,488,760-byte headroom. All members are exact-name RGB images with expected dimensions, sampling code 0, clean CRC, and mean/min q100-to-q97 PSNR `46.151142/45.034714` dB. Hidden-target quality and official score remain unknown until submission.

## Public-test diagnosis

The retained public evidence includes one 50-target HCM0031 set with ground truth and the organizer's public Round-1 leaderboard API. The contest brief confirms `PSNR_norm = clamp(PSNR / PSNR_max, 0, 1)` and final score `0.4*(1-LPIPS) + 0.3*SSIM + 0.3*PSNR_norm`, averaged over all scenes, but still does not publish `PSNR_max` or implementation details for LPIPS/SSIM. The official API snapshot observed 2026-07-13 contains 149 entries: first place `77.0485`, second `77.0243`, and median `62.0953`; no public team has reached 80. The historical project score of approximately `55.91240` remains unlinked to a retained submission-detail record. For the matched public baseline (`LPIPS=.180120`, `SSIM=.655964`, `PSNR=21.612863`), implied score×100 is approximately `78.4` if `PSNR_max=25`, `74.1` if `30`, `71.0` if `35`, `68.7` if `40`, and `65.4` if `50`.

- Baseline full-frame PSNR ranges from `19.752646` to `23.098855` dB (median `21.652942`). The contiguous `0059`–`0061` target sequence contains three of the four worst full-frame results and collapses the pose-derived BTS ROI to `17.104496`–`18.255625` dB. This is a systematic hard-view/region failure, not isolated pixel noise.
- Native review of `0059` confirms the metric pattern: the large colored building remains recognizable, while the central BTS tower, cross-bracing, cables, and antenna edges smear or ghost and the distant skyline develops high-frequency floaters. EXP-021 changes this only marginally. The largest visible error is view-dependent thin-structure/geometry fidelity, not global color or missing coarse scene content.
- Blur is broad: mean rendered-to-ground-truth Laplacian-variance ratio is `.250966` full-frame and `.221987` over 36 frozen BTS-proxy ROIs. The ROI median is only `.215520`, so thin-structure loss is more severe around the subject than globally.
- EXP-021 improved sharpness on `50/50` frames and true LPIPS on `50/50`, but improved full PSNR on only `42/50`; its median PSNR gain was about `+.0348 dB`, and two of the worst frames regressed by `.169` and `.219` dB. Spectral supervision addresses appearance blur slightly but not the dominant hard-view geometry/visibility error.
- A transparent diagnostic using `translation_distance + 0.1 * viewing_angle_degrees` to the best of 200 training cameras has only a modest relationship with full-frame PSNR (correlation about `-.285`; source poses in `outputs/raw/hcm0031_public/cameras.json`; diagnostic rather than a registered evaluator). The worst views often have poor joint pose support, but large pose gaps are not always low-PSNR. Coverage contributes to failure but is not a sufficient selector or causal explanation by itself.
- A direct sparse-support audit strengthens the geometry diagnosis: projected COLMAP point count inside the 36 frozen BTS ROIs correlates `r=.810403` with ROI PSNR. The median is `7,835.5` points, while hard frames `0059`–`0061` contain only `3,060`, `4,131`, and `4,634`; their ROI grid occupancy remains `.879`–`.953`, indicating under-resolved structural sampling rather than a completely empty region. Evidence: `outputs/evaluation/hcm0031_public/point_support_analysis.json`.
- FeatSplat's gray holes and smearing, Zip-NeRF's lower sharpness, failed pose/depth fusion, and failed geometry growth show that neither representation replacement, naive source fusion, nor uncontrolled geometry changes automatically solve the hard views.

Evidence-backed characteristics hypothesized for an 80+ solution are: preserve the mature Splatfacto global reconstruction; materially improve all official components, especially true LPIPS because it has `0.4` weight; recover thin BTS structure without trading away hard-frame PSNR; and handle visibility/geometry uncertainty without holes, ghosting, or unstable growth. These are proposal filters inferred from failures, not claims about inaccessible high-scoring submissions.

## Current production submission

`final_all_images/_reports/phase3_manifest.json` reports all eight EXP-026 scenes ready. The earlier `final/` and `outputs/submissions/phase1-current-verified.zip` remain rollback artifacts.

| Scene | Current final tag | Heldout full PSNR / SSIM / proxy | Note |
|---|---|---|---|
| HCM0249 | `phase2-final-all-images-30k` | 24.485581 / .968702 / .035378 | Masked AA; 240 images; 60 targets. |
| HCM0254 | `phase2-final-all-images-30k` | 26.900745 / .985009 / .029760 | No-mask AA; 240 images; 60 targets. |
| HCM0276 | `phase2-final-all-images-30k` | 26.717695 / .982161 / .029422 | No-mask AA; 240 images; 60 targets. |
| HCM1439 | `phase2-final-all-images-30k` | 30.576209 / .992364 / .019365 | Masked AA; 103 images; 26 targets. |
| HNI0131 | `phase2-final-all-images-30k` | 28.975828 / .984206 / .023121 | No-mask lessdown; 240 images; 60 targets. |
| HNI0265 | `phase2-final-all-images-30k` | 27.262936 / .971098 / .028618 | No-mask AA; 205 images; 52 targets. |
| HNI0366 | `phase2-final-all-images-30k` | 29.485749 / .987103 / .022093 | No-mask AA; 240 images; 60 targets. |
| HNI0437 | `phase2-final-all-images-30k` | 28.760787 / .985290 / .024537 | No-mask AA; 224 images; 56 targets. |

These local metrics are not the competition score. `lpips_proxy` is mean absolute error, not true LPIPS.

## Best validated findings

- Splitfix corrected a 4–5 dB evaluation defect by using real target poses for target-like heldout selection and removing pseudo-target leakage. Camera convention is `flip_yz`; alternatives collapse quality. These are locked.
- Antialiased no-mask training is the selected production family for most scenes. It is a completed scene-level selection, not an open sweep.
- HNI0131 lessdown is the strongest heldout base at PSNR `27.424131`, a small `+.041826 dB` over its standard no-mask alternative.
- ROI-joint 2k improved ROI PSNR by `+.290287 dB` on HCM0249 and `+.263364 dB` on HNI0131, while full-frame changed slightly negatively. HCM 4k added only `+.018036 dB` ROI beyond 2k. Keep it as evaluator/checkpoint-safety evidence, not a breakout route.
- EXP-021 established a real but small spectral-supervision signal: exact matched LPIPS improved by `.007093` with wins on all 50 public targets, but full PSNR gained only `.016650 dB`, focus only `4.95%`, and BTS proxy only `.130196 dB`. It is evidence for diagnosis, not a promotable model.
- Training with all organizer images is supported for final production. Its reported heldout metrics are explicitly `in_sample_diagnostic` and cannot select models. On the public HCM0031 target set, the all-images Splatfacto baseline achieved PSNR `21.678765`, SSIM `.933410`, proxy `.051545`.
- The July 10 cleanup retained the five approved artifact families, deleted exactly 85 approved paths, preserved two unknown `outputs_server` roots, passed 129 tests, and has verified external recovery artifacts recorded in D-007.

## Closed and failed directions

Do not repeat any item below with a renamed profile, checkpoint swap, longer budget, or small knob change. Exact evidence is in `EXPERIMENTS.tsv`.

| Direction | Outcome | Why it did not improve the score path |
|---|---|---|
| Phase1 and AA budget ladders | Saturated | Public target PSNR plateaued: AA 30k `20.950215` to 50k `20.967724`. |
| More no-mask/lessdown/low-cull/bilateral sweeps | Closed | Scene coverage already exists; low-cull and bilateral underperformed; only one small lessdown win survived. |
| Hybrid nearest/blend/warp selector | Failed | Roughly 11–16 dB below the learned base. |
| Crop/full-selected ROI Stage-B | Failed | HNI full PSNR `25.869595` vs `27.129179` base. Local focus harmed global reconstruction. |
| Big/capacity/full-resolution 3DGS | Failed gate | Public target `21.122669`; no clear win over the retained base. |
| Subject-centric Stage A | Failed/saturated | HCM ROI rose `22.116`→`23.170` but stayed below `23.787` control. |
| ROI-joint tuning/longer budgets | Saturated | Small ROI-only gain; 2k→4k added `+.018036 dB` and worsened full-frame. |
| ROI geometry/growth/densification | Failed quality | HCM ROI `-1.095995 dB` vs joint; jagged, ghosted, blob/cable artifacts. Static ROI geometry also failed its public gate. |
| Residual restoration / unsharp / CNN | Failed gate | No same-view public improvement. |
| RPBG sparse | Failed gate | `16.945` vs Splatfacto `24.900`, delta `-7.955 dB`. |
| RPBG Gaussian point cloud | Failed gate | `19.634` vs `24.900`, delta `-5.266 dB`. |
| Zip-NeRF full-resolution 25k | Failed gate | `21.066` vs `21.613`, delta `-.547 dB`; won 6/50 frames and was less sharp. |
| Pose/depth fusion | Failed gate | Best blend strength was `0.0`; no PSNR gain. |
| FeatSplat latent-8 native | Failed gate | `20.600378` vs matched retained Splatfacto `21.612863`, delta `-1.012485 dB`, wins `0/50`; gray holes and smeared BTS structures. |
| FreGS progressive frequency | Failed gate | Exact PSNR `+.016650 dB`, focus `1.0495x`, BTS proxy `+.130196 dB`; small LPIPS gain did not meet any primary clarity gate. |
| Splatfacto checkpoint refinement generally | Closed | Multiple independent variants show the inherited representation/geometry ceiling. |

## In-progress and incomplete work

- FeatSplat commit `473f4ca` and Taming-3DGS commit `fd0f7d9` were audited. They are not integrated with each other.
- FeatSplat latent-8, `images_4`, 20 iterations, no densification produced a valid checkpoint with about 118k Gaussians. This proves only code/data/CUDA compatibility on the RTX 4060 8 GB path.
- `scripts/run_featsplat_smoke.sh` is the current mechanics launcher. Preserve it unless the user explicitly chooses its disposition.
- `scripts/render_featsplat_targets.py` is the minimal target-camera adapter; its pose round-trip test and one-view native-resolution mechanics render passed. The iteration-20 image is not quality evidence.
- The upstream environment file did not resolve. The local `configs/featsplat-environment.yml` resolved and produced PyTorch 2.5.1+cu124, gsplat 1.4.0, and the valid EXP-019 checkpoint on the RTX 4060.
- EXP-020 completed 15k iterations in about 944 seconds with peak VRAM 2746 MiB and 91,431 final Gaussians. Efficiency passed, quality failed. Its retained evidence is `outputs/challengers/featsplat/hcm0031_public/pilot-latent8-native-15k-eval/gate_result.json`.
- Zip-NeRF trained to 25k and was evaluated before its heavy outputs were cleaned; the retained compact log is evidence. Do not infer failure from missing checkpoints.

## Next priority

1. Submit only `outputs/submissions/phase1-all-images-q97.zip`; do not submit the oversized q100 archive or manually created ZIP.
2. Return the organizer submission ID, status, score, and component metrics. Until that evidence arrives, do not infer hidden quality from the in-sample diagnostics.
3. Preserve the q100 masters, prior verified archive, and old `final/` as rollback/evidence.
4. Keep EXP-020 through EXP-024 closed; do not retry their model, loss, geometry, depth, budget, or renamed-profile variants.
5. Use the official score to decide whether any new model-family research is justified; no new model family is currently approved, and paid compute remains prohibited without a numeric spend cap.

## Known risks and blockers

- Local score comparability: true competition LPIPS/PSNR normalization is not implemented; historical local proxy metrics cannot predict the leaderboard reliably.
- HCM0249 has a legacy metric/render provenance conflict. Do not compare unmatched caches.
- `outputs_server/raw` and `outputs_server/processed` have unknown lineage and must not be deleted.
- Runtime dependencies are incompletely locked; `pyproject.toml` intentionally has no runtime dependency set.
- The cleanup archive is on the same physical workspace filesystem, not an independent disaster-recovery volume.
