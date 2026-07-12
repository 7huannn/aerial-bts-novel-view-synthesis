# Aerial BTS Novel View Synthesis

Repository context is intentionally centralized in [`project/`](project/README.md).

Before Codex does any work, it must run:

```bash
python scripts/project_harness.py start
```

The command prints the mandatory current state, operating policy, experiment history, decisions, and runbook in canonical order. Codex must update the relevant canonical files after every task. Generated reports under `outputs/` and `final/` are evidence, not competing documentation.
