# Project runbook

This file contains stable operational facts. Current selections and priorities live in `STATUS.md`; experiment permission lives in `POLICY.md`.

## Task contract

Per scene, the organizer supplies training RGB images, COLMAP `sparse/0/{cameras,images,points3D}.bin`, and `test/test_poses.csv`. The output is one RGB image for every test pose, using the requested filename and dimensions.

The reported competition score combines LPIPS, SSIM, and normalized PSNR:

```text
score = 0.4 * (1 - LPIPS) + 0.3 * SSIM + 0.3 * PSNR_norm
```

The exact official PSNR normalization is not verified in repository code. Current local `lpips_proxy` is mean absolute error, not LPIPS. Never label local PSNR or proxy values as competition score.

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

## Frequency-supervision boundary

EXP-021 is complete and failed its primary clarity gates. Its heavy run root was deleted under D-018; compact evidence remains in `outputs/evaluation/hcm0031_public/fregs_gate/`. `fregs-splatfacto`, the `fregs-progressive-frequency` profile, and `scripts/eval_fregs_gate.py` are retained for provenance and reproducibility only. Do not rerun or tune frequency weights, radial cutoff, annealing schedule, checkpoint, seed, budget, or private-scene variants without a new material hypothesis and explicit approved reopen evidence.

## Artifact and recovery rules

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
