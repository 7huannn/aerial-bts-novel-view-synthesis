# Phase3 Manifest Dry-Run Diff

## Current Manifest Tags
- `hcm0249_private`: `phase2-aa-splitfix-30k`
- `hcm0254_private`: `phase2-aa-nomask-splitfix-30k`
- `hcm0276_private`: `phase2-aa-nomask-splitfix-30k`
- `hcm1439_private`: `phase2-aa-splitfix-30k`
- `hni0131_private`: `phase2-aa-nomask-lessdown-30k-probe-v1`
- `hni0265_private`: `phase2-aa-nomask-splitfix-30k`
- `hni0366_private`: `phase2-aa-nomask-splitfix-30k`
- `hni0437_private`: `phase2-aa-nomask-splitfix-30k`

## Ledger Best Tags
- `hcm0249_private`: `phase2-aa-control-splitfix-30k`
- `hcm0254_private`: `phase2-aa-nomask-splitfix-30k`
- `hcm0276_private`: `phase2-aa-nomask-splitfix-30k`
- `hcm1439_private`: `phase2-aa-nomask-splitfix-30k`
- `hni0131_private`: `phase2-aa-nomask-lessdown-30k-probe-v1`
- `hni0265_private`: `phase2-aa-nomask-splitfix-30k`
- `hni0366_private`: `phase2-aa-nomask-splitfix-30k`
- `hni0437_private`: `phase2-aa-nomask-splitfix-30k`

## Proposed Swaps
- `hcm0249_private -> phase2-aa-control-splitfix-30k`
- `hcm1439_private -> phase2-aa-nomask-splitfix-30k`

## Expected Metric Delta
| scene_id | current_manifest_tag | proposed_best_tag | current heldout PSNR | current heldout SSIM | proposed heldout PSNR | proposed heldout SSIM | delta PSNR | delta SSIM | current render_metrics.json | proposed render_metrics.json | proposed checkpoint_exists | proposed render outputs exist |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `hcm0249_private` | `phase2-aa-splitfix-30k` | `phase2-aa-control-splitfix-30k` | 22.950272 | 0.953932 | 23.730687 | 0.960971 | +0.780415 | +0.007039 | `outputs/runs/hcm0249_private/phase2_real/phase2-aa-splitfix-30k/03_render_eval/validation/render_metrics.json` | `outputs/runs/hcm0249_private/phase2_real/phase2-aa-control-splitfix-30k/03_render_eval/validation/render_metrics.json` | yes | no |
| `hcm1439_private` | `phase2-aa-splitfix-30k` | `phase2-aa-nomask-splitfix-30k` | 27.207652 | 0.976256 | 27.240735 | 0.976177 | +0.033083 | -0.000080 | `outputs/runs/hcm1439_private/phase2_real/phase2-aa-splitfix-30k/03_render_eval/validation/render_metrics.json` | `outputs/runs/hcm1439_private/phase2_real/phase2-aa-nomask-splitfix-30k/03_render_eval/validation/render_metrics.json` | yes | yes |

## Safety Checks
- `hcm0249_private`
  - proposed `render_metrics.json` exists: yes
  - proposed checkpoint exists: yes
  - proposed render output directory exists: no
  - no `final/` modification: yes
  - no submission generation: yes
  - no training: yes
  - no server run: yes
- `hcm1439_private`
  - proposed `render_metrics.json` exists: yes
  - proposed checkpoint exists: yes
  - proposed render output directory exists: yes
  - no `final/` modification: yes
  - no submission generation: yes
  - no training: yes
  - no server run: yes

## Stale / Low-Priority Loops Explicitly Blocked
- nomask rerun loop is blocked because all 8 private scenes already have 30k-class nomask artifacts.
- HCM0249 aa-no-mask rerun is blocked because HCM0249 nomask is not the ledger best.
- no-downscale/full-resolution rerun is blocked because the human reports it was tried informally and performed poorly, even though the artifact was not retained.
- lessdown is not treated as no-downscale.

## Recommendation
`do_not_apply`

Reason:
- `hcm0249_private -> phase2-aa-control-splitfix-30k` is artifact-backed on metrics and checkpoint, but fails the render-output safety check because `outputs/runs/hcm0249_private/phase2_real/phase2-aa-control-splitfix-30k/03_render_eval/renders` is missing.
- The requested dry-run only allows the two specified swaps; with one proposed swap failing safety, this should not be applied as-is.
- After manifest bookkeeping, the next architecture stage remains `splatfacto-big + absgrad + quality-cull + ROI crop sampling + ROI losses`, not nomask and not no-downscale.
