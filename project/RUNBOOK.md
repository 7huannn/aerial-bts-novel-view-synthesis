# Project runbook

This file contains stable operational facts. Current selections and priorities live in `STATUS.md`; experiment permission lives in `POLICY.md`.

## Task contract

Per scene, the organizer supplies training RGB images, COLMAP `sparse/0/{cameras,images,points3D}.bin`, and `test/test_poses.csv`. The output is one RGB image for every test pose, using the requested filename and dimensions.

The reported competition score combines LPIPS, SSIM, and normalized PSNR:

```text
PSNR_norm       = clamp(PSNR / 50, 0, 1)
scene_score     = 0.4 * (1 - LPIPS) + 0.3 * SSIM + 0.3 * PSNR_norm
leaderboard_score = 100 * mean(scene_score over every required scene)
```

`PSNR_max=50` is verified because the official EXP-026/027 PSNR, SSIM, and LPIPS components reproduce its displayed score. Missing or extra scenes invalidate scoring. Exact organizer LPIPS/SSIM implementation details remain unpublished. Current local `lpips_proxy` is mean absolute error, not LPIPS; never substitute it into the competition formula or label proxy-based results as official score.

Competition constraints:

- use only organizer-provided scene data and generally available pretrained methods permitted by the rules;
- do not access, infer, reconstruct, or hand-label hidden test ground truth;
- do not manually retouch individual output images;
- preserve reproducible commands, configs, seeds where supported, checkpoints, and manifests;
- validate filenames, dimensions, scene counts, and target counts before packaging.

## Data contract

Required raw files per scene:

```text
SCENE/
  images or train images
  sparse/0/cameras.bin
  sparse/0/images.bin
  sparse/0/points3D.bin
  test/test_poses.csv
```

`test_poses.csv` provides target camera pose and image geometry. Repository poses are camera-to-world; organizer/COLMAP conversions are already implemented. The accepted render convention is `flip_yz`. Preserve native resolution unless a registered experiment explicitly changes image scale.

Private scene target counts:

| Scene | Train / heldout evidence | Targets |
|---|---:|---:|
| HCM0249 | 216 / 24 | 60 |
| HCM0254 | 216 / 24 | 60 |
| HCM0276 | 216 / 24 | 60 |
| HCM1439 | target-like split | 26 |
| HNI0131 | 216 / 24 | 60 |
| HNI0265 | target-like split | 52 |
| HNI0366 | target-like split | 60 |
| HNI0437 | target-like split | 56 |

Never delete raw images, processed manifests/splits, calibration, sparse geometry, test poses, selected checkpoints/renders, final metadata, provenance ledgers, or recovery controls.

## Pipeline

```text
organizer scene
  -> import normalized raw scene
  -> processed manifest + splitfix
  -> pose/mask/geometry QA
  -> Nerfstudio COLMAP export
  -> Splatfacto train
  -> heldout/target render
  -> provenance-aware evaluation
  -> mixed-scene phase3 finalization
  -> submission package
```

Core implementation:

- import/scaffold: `src/aerial_bts_nvs/pipelines/scaffold/`
- COLMAP export: `src/aerial_bts_nvs/pipelines/phase1_real/export_colmap_train.py`
- Splatfacto runner: `src/aerial_bts_nvs/pipelines/splatfacto_runner.py`
- profiles/refinement: `src/aerial_bts_nvs/pipelines/phase2_real/runner_splatfacto.py`
- rendering/evaluation: `src/aerial_bts_nvs/pipelines/phase1_real/render_eval_splatfacto.py`
- finalization: `src/aerial_bts_nvs/pipelines/phase3_final/finalize_submission.py`
- mixed manifest helper: `scripts/finalize_mixed_submission.py`

## Safe startup and validation

```bash
python scripts/project_harness.py start
python scripts/project_harness.py check
git status --short --branch
PYTHONPATH=src /home/thuan/miniconda3/envs/py311/bin/python -m unittest discover -s tests -p 'test_*.py' -q
```

The canonical test runner is standard-library `unittest`; the audited environment did not include `pytest`.

Compile check:

```bash
python -m compileall -q src scripts tests
```

CLI discovery:

```bash
PYTHONPATH=src python -m aerial_bts_nvs --help
```

## Long-running command handoff

Before running any command, estimate total wall-clock time. Codex may execute work estimated at 15 minutes or less. Work estimated above 15 minutes must be executed by the user.

Codex provides this complete handoff:

```text
Purpose:
Estimated runtime:
Command(s):
Required arguments and input paths:
Environment and hardware requirements:
Expected output paths:
Logs, metrics, and artifacts to return:
Resume/overwrite/failure notes:
```

For registered experiments, run the harness gate as a fast preflight, but do not treat it as evidence that the long run started:

```bash
python scripts/project_harness.py gate EXP-NNN
# User then runs the supplied experiment command.
```

Registered pilot launchers automatically re-execute through `project_harness.py run`. The wrapper isolates temporary files, caches, Conda package/environment roots, and virtualenv roots under a scratch directory that is deleted when the command exits; retained experiment outputs remain outside scratch.

The wrapper deletes only resources created inside its scratch directory. A dedicated environment, external checkout, checkpoint, render set, or dataset created outside that directory must be reviewed after the experiment closes. Keep compact logs and gate JSON, then remove heavy closed-run resources only when the canonical verdict and recovery commit/URL are recorded in `DECISIONS.md`. D-032 records the July 13 closed-challenger cleanup.

After handoff, leave result and progress records unchanged. When the user returns evidence, verify exact configuration, baseline, hashes, output completeness, and gates before updating `EXPERIMENTS.tsv`, `STATUS.md`, or `DECISIONS.md`.

## Non-experimental operational commands

Import a new organizer scene only when data changes are in scope:

```bash
PYTHONPATH=src /home/thuan/miniconda3/envs/py311/bin/python -m aerial_bts_nvs import-vai-scene \
  --project-root . --source-scene SOURCE_SCENE --scene-id SCENE_ID
```

Rewrite splits only under D-002 and with explicit data/evaluator authorization:

```bash
PYTHONPATH=src /home/thuan/miniconda3/envs/py311/bin/python -m aerial_bts_nvs rewrite-splits \
  --project-root . --scene-id SCENE_ID
```

Evaluate retained ROI evidence:

```bash
PYTHONPATH=src python scripts/eval_roi_and_provenance.py \
  --project-root . --scene-id hcm0249_private --pipeline-name phase2_real \
  --output-tag breakout-roi-joint-v1-hcm0249-2k-b \
  --policy-path final/_reports/policy_nomask_refresh.json \
  --roi-manifest-path optimize/roi_manifest.json
```

This command is read-only only when it targets existing renders and does not overwrite decision evidence.

Finalization changes `final/`; require explicit submission/finalization authorization even though it is not a modeling experiment:

```bash
PYTHONPATH=src python scripts/finalize_mixed_submission.py \
  --project-root . --final-dir final \
  --policy-path optimize/policy.json --pipeline-name phase2_real
```

Run without `--apply` first where supported. Never promote a tag solely because the artifact ledger reports a higher legacy metric.

Build a strict archive from an already-finalized mixed directory without including reports:

```bash
PYTHONPATH=src python scripts/finalize_mixed_submission.py \
  --project-root . --final-dir final \
  --policy-path final/_reports/policy_nomask_refresh.json \
  --package-only --archive-path outputs/submissions/phase1-current-verified.zip
```

EXP-026 completed all eight production-all-images runs. The command below remains the reproducibility/resume path; it skips completed scenes and now packages the q100 masters at q97 to satisfy the portal limit:

```bash
bash scripts/run_final_all_images.sh 2>&1 | tee outputs/final_all_images.log
```

Verified outputs are eight run roots under `outputs/runs/*/phase2_real/phase2-final-all-images-30k`, `final_all_images/`, `outputs/submissions/phase1-all-images-q97.zip`, and the terminal log. The launcher skips completed scenes, refuses ambiguous partial runs, deletes the active failed scene root, and relies on the harness to delete temporary build/cache resources. The q100 masters remain untouched; only ZIP members are transcoded.

Rebuild only the upload archive without retraining:

```bash
PYTHONPATH=src /home/thuan/miniconda3/envs/py311/bin/python \
  scripts/finalize_mixed_submission.py \
  --project-root . --final-dir final_all_images \
  --policy-path configs/final_all_images_policy.json \
  --package-only \
  --archive-path outputs/submissions/phase1-all-images-q97.zip \
  --jpeg-quality 97 --max-archive-mib 350
```

Submit only that q97 archive. Its verified size is 323,512,840 bytes and SHA-256 is `663357cfa68cba2d0c4835760c5f462f7275ad7686d96db19c984b45d3d4c7f2`. Do not manually ZIP the directory: that includes directory records and bypasses strict member validation.

## Training protocol

All training is experimental or production mutation and requires an allowed experiment/approval context. Before any training command:

```bash
python scripts/project_harness.py gate EXP-NNN
```

Historic Splatfacto settings are retained for reproduction, not permission to rerun:

```text
device=cuda
max iterations=30000
safe profile=4060-laptop
MAX_JOBS=1
rasterize_mode=antialiased
use_absgrad=True
random_init=False
background=black
orientation_method=none
center_method=none
auto_scale_poses=False
assume_colmap_world_coordinate_convention=False
eval_mode=all
load_3D_points=True
```

Winning profiles:

- `aa`: masks, `num_downscales=2`, `resolution_schedule=3000`.
- `aa-no-mask`: no masks, otherwise standard AA.
- HNI0131 lessdown: no masks, `num_downscales=1`, `resolution_schedule=1500`.
- `--production-all-images`: train+heldout after selection; metrics become in-sample diagnostics.

Do not use these commands to reopen EXP-001 through EXP-012.

## FeatSplat boundary

The target-camera adapter is `scripts/render_featsplat_targets.py`. EXP-020 has completed and failed; `scripts/run_featsplat_quality_pilot.sh` is retained only for provenance and must not be rerun.

Known mechanics configuration:

- upstream FeatSplat commit `473f4ca`;
- local replacement environment `configs/featsplat-environment.yml`;
- dataset source `outputs/runs/hcm0031_public/phase2_real/public-all-images-aa-lessdown-30k-gate-v1/01_export_colmap_train/dataset`;
- upstream expects `sparse/0`, while exporter stores `colmap/sparse/0`;
- 8 GB smoke: latent 8, `images_4`, 20 iterations, densification disabled;
- paper-scale latent 32 is estimated around 24 GB VRAM and is not locally approved;
- Taming-3DGS commit `fd0f7d9` is audited but not integrated or approved.

EXP-020 used latent 8, native images, 15k iterations, and densification through 7.5k. It completed in about 944 training seconds at 2746 MiB peak VRAM, but failed all full-frame quality gates and native review. Do not rerun it or change its latent count, resolution, budget, learning rate, seed, or densification window. Taming integration is also closed by D-013.

Do not run `scripts/run_featsplat_smoke.sh` as a quality experiment. It only reproduces EXP-019 mechanics.

## Evaluation rules

- Full-frame PSNR/SSIM higher is better; proxy lower is better.
- Masked and ROI scores have narrower scope and never replace full-frame evidence.
- Compare exact same frames and image geometry.
- Record render-set, ROI-manifest, pipeline/config, and checkpoint hashes.
- Treat absent hashes as legacy evidence.
- Review native-scale BTS wires, antennas, edges, ghosting, floaters, sky, and background.
- A target count, completed training, or loaded checkpoint proves mechanics only.
- Invalid/no-op runs must be labeled invalid, not averaged with quality results.

### Goal-driven research loop

The terminal objective is a verified, reproducible official score of at least `80` without protected-quality regression. Until then, optimization work follows the loop in `POLICY.md`: evidence analysis, bottleneck ranking, targeted primary-source research, causal hypothesis, smallest meaningful experiment, matched validation, canonical writeback, and revised diagnosis. Codex proactively generates hypotheses and advances safe read-only or sub-15-minute work; it does not wait for method suggestions.

Progress is measured by verified score movement, improved protected components/failure cases, reduced causal uncertainty, or a permanently eliminated direction. Number of papers reviewed, methods integrated, experiments run, checkpoints produced, or hours spent are not progress measures.

Before selecting a candidate, use current primary papers, author/project pages, and official repositories; record version/date and direct sources in the experiment evidence. Compare the mechanism against every relevant row in `EXPERIMENTS.tsv` and active decision in `DECISIONS.md`. Select one approach only when it targets the ranked cause, is materially distinct, fits legal and hardware constraints, and has the strongest expected impact toward `80+` among the compared candidates.

### Public-result analysis before proposal

Use retained machine evidence directly; do not create a separate authoritative report. Before registering a new quality experiment:

1. Verify the public baseline and candidate use identical frame, ground-truth, render-geometry, and metric hashes.
2. Inspect aggregate distributions and per-frame tails for every available score component, plus frozen BTS/ROI and sharpness evidence.
3. Group recurring failures by contiguous views, scene region, pose/coverage condition, and native artifact type. Rank them by affected-frame frequency, metric magnitude, and likely contribution to the weighted competition score; state when official normalization prevents exact ranking.
4. Form a falsifiable causal hypothesis for the highest-impact unresolved failure and distinguish the cause from symptoms such as blur.
5. Only then search current primary papers and official implementations for methods that directly target that cause. Do not collect general image-quality methods or treat literature results on other data as project evidence.
6. Compare the candidate mechanism with every closest verdict in `EXPERIMENTS.tsv` and `DECISIONS.md`; reject repetitions, nearby sweeps, and approaches whose measured failure already answers the hypothesis.
7. Register a proposal only when the smallest isolated change has strong evidence of outperforming prior attempts. Document `baseline`, `hypothesis`, supporting sources and observations in `evidence`, `novelty`, expected metric/failure-case impact in `change`, and numeric `success_gate`/`kill_gate` criteria.

After evaluation, update the same experiment row with the observed metrics and causal verdict. If results contradict the hypothesis, permanently record what was falsified, update `STATUS.md` and `DECISIONS.md` when the optimization strategy changes, and do not propose the next experiment until the ranked failure model has been revised.

For the current HCM0031 public evidence, the canonical diagnosis is in `STATUS.md`; the raw sources are `outputs/evaluation/hcm0031_public/fregs_gate/baseline.json`, `gate_result.json`, `lpips_result.json`, and EXP-020's retained gate result. Recompute diagnostics if render or metric hashes change.

## Frequency-supervision boundary

EXP-021 is complete and failed its primary clarity gates. Its heavy run root was deleted under D-018; compact evidence remains in `outputs/evaluation/hcm0031_public/fregs_gate/`. `fregs-splatfacto`, the `fregs-progressive-frequency` profile, and `scripts/eval_fregs_gate.py` are retained for provenance and reproducibility only. Do not rerun or tune frequency weights, radial cutoff, annealing schedule, checkpoint, seed, budget, or private-scene variants without a new material hypothesis and explicit approved reopen evidence.

## EXP-022 SAD-GS closed provenance

EXP-022 is closed by D-022 after the pinned official process failed its preregistered 8 GB execution gate at iteration 0. The commands below are retained only to reproduce provenance; do not execute, retry, or modify them.

Estimated connected runtime: `30–60 minutes` on this workstation. Environment download plus three CUDA-extension builds are expected to take `15–35 minutes`; 3k training about `3–10 minutes`; 50 target renders and full LPIPS evaluation about `3–8 minutes`. The estimate is based on the official method's roughly 52-second high-end-GPU example, the local RTX 4060 Laptop GPU, and the missing system CUDA compiler.

Hardware and storage: NVIDIA RTX 4060 Laptop GPU (`8,188 MiB`), driver `580.126.09`, at least `16 GiB` RAM, and approximately `10 GiB` free disk for the environment, checkout, checkpoint, renders, and build cache. The observed workstation has `30 GiB` RAM and over `250 GiB` free disk. Network access is required for setup.

Run these commands from the repository root. They refuse to replace an existing checkout or EXP-022 output:

```bash
test ! -e external/SADGS
git clone https://github.com/LinjieLyu/SADGS.git external/SADGS
git -C external/SADGS checkout --detach 029814fb5ed773e4a794cec5115951a64f610ab8

/home/thuan/miniconda3/bin/conda create -n sadgs python=3.12 pip -y
/home/thuan/miniconda3/bin/conda install -n sadgs -c nvidia/label/cuda-12.1.0 cuda-toolkit -y
/home/thuan/miniconda3/bin/conda install -n sadgs -c conda-forge \
  gcc_linux-64=12 gxx_linux-64=12 -y
/home/thuan/miniconda3/bin/conda run -n sadgs python -m pip install \
  torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121
/home/thuan/miniconda3/bin/conda run -n sadgs python -m pip install \
  setuptools wheel ninja plyfile tqdm websockets pillow opencv-python lpips

CC=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-gcc \
CXX=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-g++ \
CUDAHOSTCXX=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-g++ \
CUDA_HOME=/home/thuan/miniconda3/envs/sadgs \
  /home/thuan/miniconda3/bin/conda run -n sadgs python -m pip install --no-build-isolation \
  external/SADGS/submodules/diff-gaussian-rasterization_structgs \
  external/SADGS/submodules/simple-knn \
  external/SADGS/submodules/fused-ssim

PYTHON=/home/thuan/miniconda3/envs/sadgs/bin/python \
  bash scripts/run_sadgs_quality_pilot.sh
```

Expected outputs:

- model, logs, pinned commit, environment, GPU, timestamps, exit code, and VRAM samples under `outputs/challengers/sadgs/hcm0031_public/exp022-outdoor-3k/`;
- exactly 50 native target PNGs under its `renders/` directory;
- matched full/focus/BTS/hard-cluster/LPIPS results at `outputs/evaluation/hcm0031_public/sadgs_gate/gate_result.json`;
- evaluation log at `outputs/evaluation/hcm0031_public/sadgs_gate/eval.log`.

Return the terminal output and confirm these paths exist. Codex then verifies the commit, config, 50-frame completeness, hashes, peak VRAM, native `0059`–`0061` artifacts, and every registered gate before changing EXP-022 from `approved`. The launcher is non-resumable and refuses overwrite; after a failure, return the logs before deleting or retrying anything. Do not alter thresholds or commands as a rescue attempt.

The first setup attempt on 2026-07-12 reached the pinned checkout and installed the environment, but pip's default isolated extension build could not import the already-installed Torch package. A second attempt reached compilation with `--no-build-isolation`, then CUDA 12.1 rejected the workstation's system GCC 13 because it supports host GCC only through version 12. No training iteration ran in either attempt. The setup now pins GCC/G++ 12 inside the environment and explicitly selects them for all three extension builds. Do not use CUDA's unsafe `-allow-unsupported-compiler` override. The launcher imports all three extensions before creating any run output.

The following corrected remainder was used before the terminal OOM and is retained for audit only. Do not execute it. The earlier failed scaffold remains at `outputs/challengers/sadgs/hcm0031_public/exp022-setup-failure-20260712`:

```bash
/home/thuan/miniconda3/bin/conda install -n sadgs -c conda-forge \
  gcc_linux-64=12 gxx_linux-64=12 -y

rm -rf \
  external/SADGS/submodules/diff-gaussian-rasterization_structgs/build \
  external/SADGS/submodules/simple-knn/build \
  external/SADGS/submodules/fused-ssim/build

CC=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-gcc \
CXX=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-g++ \
CUDAHOSTCXX=/home/thuan/miniconda3/envs/sadgs/bin/x86_64-conda-linux-gnu-g++ \
CUDA_HOME=/home/thuan/miniconda3/envs/sadgs \
  /home/thuan/miniconda3/bin/conda run -n sadgs python -m pip install --no-build-isolation \
  external/SADGS/submodules/diff-gaussian-rasterization_structgs \
  external/SADGS/submodules/simple-knn \
  external/SADGS/submodules/fused-ssim

/home/thuan/miniconda3/envs/sadgs/bin/python -c \
  'import torch; assert torch.cuda.is_available(); import diff_gaussian_rasterization_structgs, simple_knn, fused_ssim; print(torch.__version__, torch.version.cuda)'

PYTHON=/home/thuan/miniconda3/envs/sadgs/bin/python \
  bash scripts/run_sadgs_quality_pilot.sh
```

## EXP-024 HiDeGS approved pilot

EXP-024 is approved by D-030 and remains user-executed because the connected workflow is expected to take `45–120 minutes`: environment installation and three CUDA-extension builds may take `15–40 minutes`; Depth Anything V2 inference over 200 images may take `10–30 minutes`; 3k HiDeGS training may take `5–20 minutes`; rendering and true LPIPS evaluation may take `5–15 minutes`. These are planning estimates, not results.

Purpose: test the official HiDeGS aerial geometry/depth/frequency method against the exact retained HCM0031 public baseline and frozen 50 target cameras.

The retained HCM0031 export stores COLMAP as `cameras.txt`, `images.txt`, and `points3D.txt`; the launcher explicitly passes `--model_type txt` to HiDeGS depth calibration and leaves the source geometry unchanged. HiDeGS training accepts this text COLMAP path.

The pinned HiDeGS code imports PyTorch3D only for `quaternion_to_matrix`. The checkout contains a mathematically equivalent Torch-only fallback in `scene/gaussian_model.py`; PyTorch3D is therefore not required for this pilot.

Requirements: NVIDIA GPU with at least the local RTX 4060 Laptop GPU's `8 GB` VRAM, at least `16 GiB` system RAM, approximately `15 GiB` free disk, CUDA-capable PyTorch extensions, network access for environment/dependency setup, and an official Depth Anything V2 `vitl` checkpoint at `external/HiDeGS/submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth` or the path supplied through `DEPTH_WEIGHTS`. The checkpoint must be a generally available pretrained model, not scene-specific data.

One-time environment setup from the repository root:

```bash
/home/thuan/miniconda3/bin/conda create -n hidegs python=3.9 pip -y
/home/thuan/miniconda3/bin/conda install -n hidegs -c conda-forge \
  gcc_linux-64=11.4.0 gxx_linux-64=11.4.0 -y
/home/thuan/miniconda3/bin/conda install -n hidegs \
  -c nvidia/label/cuda-11.8.0 \
  cuda-compiler=11.8.0 cuda-cudart-dev=11.8.89 cuda-nvtx=11.8.86 -y
/home/thuan/miniconda3/bin/conda run -n hidegs python -m pip install \
  torch==2.0.1 torchvision==0.15.2 \
  --index-url https://download.pytorch.org/whl/cu118
(cd external/HiDeGS && \
  /home/thuan/miniconda3/bin/conda run -n hidegs python -m pip install \
  -r requirements.txt)

# HiDeGS's pinned OpenCV wheel requires NumPy 1.x; these are the runtime
# packages used by depth generation, calibration, training, and PLY loading.
/home/thuan/miniconda3/bin/conda run -n hidegs python -m pip install \
  numpy==1.26.4 opencv-python==4.9.0.80 matplotlib==3.7.5 \
  joblib==1.4.2 tqdm==4.67.1 pandas==2.0.3 plyfile==1.1.2 \
  scipy==1.10.1 lpips==0.1.4

# Set build variables inside the activated environment. Ordinary local installs
# avoid the legacy editable-install/PEP 517 recursion in modern pip/setuptools.
/home/thuan/miniconda3/bin/conda run -n hidegs bash -lc '
  export MAX_JOBS=1
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="$CXX"
  export CUDA_HOME="$CONDA_PREFIX"
  python -m pip install --no-build-isolation \
    external/HiDeGS/submodules/simple-knn
  python -m pip install --no-build-isolation \
    external/HiDeGS/submodules/hierarchy-rasterizer
  python -m pip install --no-build-isolation \
    external/HiDeGS/submodules/gaussianhierarchy
'
```

The official Depth Anything V2 Large checkpoint is hosted at Hugging Face. It is approximately `1.34 GB`; verify the SHA-256 after downloading. This download is data-only and does not reinstall or modify the `hidegs` environment:

```bash
DEPTH_PATH=external/HiDeGS/submodules/Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth
DEPTH_URL=https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth
mkdir -p "$(dirname "$DEPTH_PATH")"
curl --fail --location --retry 3 --continue-at - "$DEPTH_URL" -o "$DEPTH_PATH"
echo 'a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345  '"$DEPTH_PATH" | sha256sum --check -
stat -c '%n %s bytes' "$DEPTH_PATH"
```

Then run exactly:

```bash
PYTHON=/home/thuan/miniconda3/envs/hidegs/bin/python \
  bash scripts/run_hidegs_quality_pilot.sh
```

The launcher records the pinned commit, environment, GPU, depth generation, depth calibration, training, render, VRAM, and evaluation logs under `outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k/`. It writes the matched gate result to `outputs/evaluation/hcm0031_public/hidegs_gate/gate_result.json` and the evaluation log to `outputs/evaluation/hcm0031_public/hidegs_gate/eval.log`.

If a preflight failure has already created the default run root, preserve that evidence and use fresh roots for the retry. Relative `RUN_ROOT` and `EVAL_ROOT` values are normalized to repository-absolute paths before the launcher changes directories:

```bash
RUN_ROOT=outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k-retry \
EVAL_ROOT=outputs/evaluation/hcm0031_public/hidegs_gate-retry \
PYTHON=/home/thuan/miniconda3/envs/hidegs/bin/python \
  bash scripts/run_hidegs_quality_pilot.sh
```

When a prior attempt completed depth generation and calibration but failed before training, reuse its prepared dataset instead of recomputing 200 depth maps:

```bash
PREPARED_DATASET=outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k-retry-txt/dataset \
RUN_ROOT=outputs/challengers/hidegs/hcm0031_public/exp024-uav-3k-final \
EVAL_ROOT=outputs/evaluation/hcm0031_public/hidegs_gate-final \
PYTHON=/home/thuan/miniconda3/envs/hidegs/bin/python \
  bash scripts/run_hidegs_quality_pilot.sh
```

Return the complete terminal output and confirm those paths exist. Do not change the commit, depth encoder, resolution, iteration count, gates, loss weights, or retry behavior. Codex will verify exact provenance, 50-frame completeness, metric/render hashes, LPIPS, hard `0059–0061` artifacts, native review, peak VRAM, and every registered gate before updating EXP-024.

## EXP-029 MVSGaussian approved public pilot

EXP-029 completed and failed under D-043. It was a single 50-target public pilot using the pinned MVSGaussian commit `86ee0df0058a866733b5d778c05774d79297d6f5` and its public DTU-pretrained checkpoint. The adapter read only `outputs/processed/hcm0031_public/manifest.json`, selected three nearest source cameras for each target pose, and supplied a blank target tensor to the upstream ray builder; target ground-truth pixels were never read by the renderer.

The complete user-run command is:

```bash
cd /media/thuan/Workspace/project/aerial-bts-novel-view-synthesis
bash scripts/run_mvsgs_quality_pilot.sh 2>&1 | tee outputs/exp029_mvsgs_terminal.log
```

The launcher checks the harness gate, clones and pins the official checkout, creates the Python 3.7.13 environment using Conda's `--no-channel-priority` flag, installs CUDA 11.6/PyTorch 1.13.1 extensions with a separate GCC 10.4 toolchain, and omits only upstream's optional video extras. Full-resolution final rasterization OOMed on the 7.62 GiB GPU; the verified retry used `mvsgs.cas_config.render_scale=[0.25,0.5]`, completed all 50 outputs, resized predictions to native dimensions, and scored `18.169278`. The checkout, environments, and disposable renders were removed after closure; only compact logs and the gate JSON remain. Do not rerun or promote this failed direction.

Evidence: `outputs/evaluation/hcm0031_public/mvsgs_gate/gate_result.json`, `outputs/exp029_mvsgs_retry3.log`, and `outputs/exp029_gate_final.log`. Do not generate private targets, rerun MVSGaussian, or replace the q97 archive.

## EXP-028 GIMM-VFI closed provenance

EXP-028 completed and failed every quality gate under D-038. The commands and setup details below are provenance only. Do not execute this launcher again or alter its checkpoint, timestep, downsample, bracket, policy, or scene scope.

The completed process took 9m22s on the RTX 4060 Laptop GPU. The exact historical command was:

```bash
cd /media/thuan/Workspace/project/aerial-bts-novel-view-synthesis

bash scripts/run_gimm_vfi_quality_pilot.sh 2>&1 \
  | tee outputs/exp028_softsplat_fixed_terminal.log
```

The launcher gates EXP-028, pins upstream commit `dbc56449994a3c2e045d46fd46bed570239913f8`, installs NVIDIA `cuda-libraries=11.7.0` inside scratch, exports that matched prefix as `CUDA_HOME`, and validates both a CuPy GPU operation and GIMM's compiled soft-splat kernel before downloading and verifying the three official checkpoints. The bundle provides the matched CUDA runtime, NVRTC, cuBLAS, cuFFT, cuRAND, cuSolver, and cuSparse libraries required by the CuPy wheel. The launcher fixes inference downsampling at `0.5`, renders both checkpoints, and evaluates all four predeclared checkpoint-policy results. The public promotion floor is score `>=78`, PSNR `>=27`, SSIM `>=.80`, LPIPS `<=.12`, improvement in all three components, and at least `35/50` frame wins; score `>=82` is the separate private-80 readiness condition. Native tower/cable review remains required after a metric pass.

Retained final evidence is:

- compact provenance and logs under `outputs/challengers/gimm-vfi/hcm0031_public/exp028-flowformer-softsplat-fixed/`;
- complete metrics at `outputs/evaluation/hcm0031_public/gimm_vfi_gate-softsplat-fixed/gate_result.json`;
- the complete terminal transcript at `outputs/exp028_softsplat_fixed_terminal.log`.

The temporary Conda environment, package/download caches, GIMM-VFI checkout, three model files, raw renders, and failed selected images were deleted automatically. Compact logs, metadata, and the gate result remain. The final run exited `0`, rendered `50+50` targets, and cleaned scratch; its best policy scored only `39.363311` versus baseline `65.717465` and won `0/50` frames.

Three dependency failures and one bounded mechanics smoke preceded the valid final run. Their duplicate compact directories and terminal logs were deleted under D-039 after the final metrics, configuration, environment, commit, weight hashes, and runtime evidence were safely retained. They are reproducible from the pinned launcher but must not be rerun because EXP-028 is closed.

## Artifact and recovery rules

## Competition reproducibility dossier

The public AI Race rules describe automatic leaderboard scoring together with manual quantitative/qualitative review and compliance checks. No public rule assigns score points for process-documentation length. Maintain a concise dossier because later rounds or organizers may require source/data verification, and comparable 3DGS challenges require technical reports from top entries.

For every submission candidate, retain one machine-readable manifest and one short human-facing summary containing:

- exact submission format, scene/target counts, filenames, image dimensions, and SHA-256 hashes;
- legal data inventory and a statement that no outside scene data, hidden ground truth, manual retouching, or target-selected training was used;
- pinned code commit, environment/package versions, GPU, commands, seeds, checkpoints, and resource profile;
- per-scene PSNR/SSIM/true LPIPS plus the official weighted-score calculation or an explicit `PSNR_max` sensitivity table;
- baseline, ablations, hard-view/BTS native crops, known failures, and the reason the final model was selected;
- a clean one-command or containerized reproduction path, expected outputs, and a short compliance checklist.

Do not put authoritative conclusions in a new report Markdown file; promote durable conclusions into `project/STATUS.md`, `project/EXPERIMENTS.tsv`, and `project/DECISIONS.md`.

Machine evidence may live outside `project/`, but conclusions may not. Preferred evidence is JSON/CSV/TSV rather than prose Markdown.

Before deleting artifacts:

1. verify the experiment row contains decisive metrics and evidence/recovery location;
2. confirm no current final manifest or retained checkpoint depends on the path;
3. use the artifact cleanup dry-run;
4. obtain explicit deletion approval;
5. record actual deletion and recovery metadata.

The July 10 cleanup controls are `cleanup/proposed_retention_manifest.tsv`, `cleanup/proposed_deletion_manifest.tsv`, and `cleanup/executed_deletion_manifest.tsv`. They are audit evidence and must remain immutable.

## Documentation maintenance

- Never add a new plan/spec/strategy/report Markdown file.
- Update the existing canonical owner listed in `project/README.md`.
- Prefer machine-readable raw evidence outside the canonical folder.
- Generated Markdown from pipelines is permitted under ignored artifact roots, but it is non-authoritative and the harness excludes it from documentation checks.
- Run `python scripts/project_harness.py check` after edits.
