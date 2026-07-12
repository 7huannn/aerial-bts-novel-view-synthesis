# Current project status

Updated: 2026-07-12, Asia/Ho_Chi_Minh. Repository HEAD observed during consolidation: `09e1ce4695b14ba2ebcb25584b59ac11e15020ec` on `breakout-roi-geometry-v1`. Recheck Git state rather than assuming this SHA remains current.

Workflow state: Codex is the only supported assistant. It must load the complete repository harness before every task and write all affected project context back before handoff.

## Executive state

The project renders known-pose aerial BTS novel views from organizer images, camera calibration, COLMAP geometry, and test poses. The historical private leaderboard context is approximately `55.91240`; the desired score is `80+`. Repository evidence cannot query or independently verify that leaderboard score.

All eight private scenes have mature step-29999 Splatfacto artifacts and a ready final manifest. The existing Splatfacto checkpoint-refinement family is closed as a route to 80+: the strongest valid result was only a small ROI gain, longer refinement saturated, and geometry refinement introduced severe artifacts.

FeatSplat is now closed. EXP-020 completed its single approved same-50-view public pilot but regressed PSNR by `-1.012485 dB`, worsened SSIM/proxy, won `0/50` frames, and showed large gray holes plus smeared BTS/background structures at native scale. Taming-3DGS integration, latent/resolution/budget rescue sweeps, private training, and server scaling are not approved.

EXP-021 completed and failed its preregistered gate. The FreGS-style loss improved exact matched PSNR by only `+.016650 dB`, focus sharpness by `4.95%` versus the required `10%`, and BTS-proxy PSNR by `+.130196 dB` versus the required `+.30 dB`. SSIM, MAE, and true LPIPS improved slightly, including LPIPS `.180120` to `.173027`, but native results were nearly indistinguishable and thin BTS clarity remained inadequate. Its 668-file, 2.57 GB failed run was deleted after explicit approval; compact evidence and reproducibility code remain. No modeling direction is currently approved.

## Current production submission

`final/_reports/phase3_manifest.json` reports all eight scenes ready. It remains unchanged by the later challenger work.

| Scene | Current final tag | Heldout full PSNR / SSIM / proxy | Note |
|---|---|---|---|
| HCM0249 | `phase2-aa-splitfix-30k` | 22.950272 / .953932 / .044236 | Current render-complete choice; stronger masked control lacks target renders and matched provenance. |
| HCM0254 | `phase2-aa-nomask-splitfix-30k` | 25.147864 / .977393 / .035879 | Ready. |
| HCM0276 | `phase2-aa-nomask-splitfix-30k` | 24.678723 / .969342 / .037392 | Ready. |
| HCM1439 | `phase2-aa-splitfix-30k` | 27.207652 / .976256 / legacy | No-mask is +.033 dB but was not promoted; final is ready. |
| HNI0131 | `phase2-aa-nomask-lessdown-30k-probe-v1` | 27.424131 / .976671 / .027362 | `lessdown` is downscale 1/schedule 1500, not full resolution. |
| HNI0265 | `phase2-aa-nomask-splitfix-30k` | 25.551600 / .955531 / .035190 | Ready. |
| HNI0366 | `phase2-aa-nomask-splitfix-30k` | 27.783817 / .980114 / .026520 | Ready. |
| HNI0437 | `phase2-aa-nomask-splitfix-30k` | 27.310240 / .978749 / .028808 | Ready. |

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

1. Preserve the existing mixed-scene Splatfacto production submission; do not promote EXP-021.
2. Do not tune or rerun frequency weights, cutoffs, schedules, checkpoints, budgets, or private variants.
3. Any next modeling proposal must introduce a genuinely different representation or legal supervision source and explain why the closed Splatfacto, RPBG, Zip-NeRF, fusion, restoration, ROI geometry, FeatSplat, and frequency evidence does not answer it.

No other modeling direction is currently approved.

## Known risks and blockers

- Local score comparability: true competition LPIPS/PSNR normalization is not implemented; historical local proxy metrics cannot predict the leaderboard reliably.
- HCM0249 has a legacy metric/render provenance conflict. Do not compare unmatched caches.
- `outputs_server/raw` and `outputs_server/processed` have unknown lineage and must not be deleted.
- Runtime dependencies are incompletely locked; `pyproject.toml` intentionally has no runtime dependency set.
- The cleanup archive is on the same physical workspace filesystem, not an independent disaster-recovery volume.
