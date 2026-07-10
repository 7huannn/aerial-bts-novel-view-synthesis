# Breakout Local Smoke

Use only the local-safe smoke path.

## Dry-Run Validation

```bash
PYTHONPATH=src python -m aerial_bts_nvs phase2-real \
  --project-root . \
  --scene-id hcm0249_private \
  --phase2-profile breakout-local-smoke \
  --safe-profile 4060-laptop \
  --max-num-iterations 500 \
  --output-tag breakout-local-smoke-v0 \
  --baseline-output-tag phase1-real-qfix-10k \
  --skip-train
```

## Local Smoke Command

Run only after human approval. This is smoke-scale: `max-num-iterations=500`, local-safe profile, new output tag.

```bash
PYTHONPATH=src python -m aerial_bts_nvs phase2-real \
  --project-root . \
  --scene-id hcm0249_private \
  --phase2-profile breakout-local-smoke \
  --safe-profile 4060-laptop \
  --max-num-iterations 500 \
  --output-tag breakout-local-smoke-v0 \
  --baseline-output-tag phase1-real-qfix-10k
```

## ROI Eval Command

```bash
PYTHONPATH=src python scripts/eval_roi_and_provenance.py \
  --project-root . \
  --scene-id hcm0249_private \
  --pipeline-name phase2_real \
  --output-tag breakout-local-smoke-v0 \
  --policy-path final/_reports/policy_nomask_refresh.json \
  --roi-manifest-path optimize/roi_manifest.json
```

No full training or server deployment was run.
