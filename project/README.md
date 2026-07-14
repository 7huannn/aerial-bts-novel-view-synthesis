# Project harness

Updated: 2026-07-12, Asia/Ho_Chi_Minh. This folder is the single source of truth for project knowledge.

## Mandatory load order

Every Codex session and every task starts from the repository root with:

```bash
python scripts/project_harness.py start
```

That command prints, in order:

1. `project/README.md` — orientation and authority.
2. `project/STATUS.md` — current state, best artifacts, blockers, and next priority.
3. `project/POLICY.md` — anti-loop and experiment rules.
4. `project/EXPERIMENTS.tsv` — append-only experiment registry.
5. `project/DECISIONS.md` — append-only durable decisions.
6. `project/RUNBOOK.md` — task contract and safe operational commands.

Codex must read the complete output. Do not substitute chat history or a generated report for this load sequence.

## Authority model

| Information | Canonical location |
|---|---|
| Current truth and next priority | `STATUS.md` |
| Attempted work and measured outcomes | `EXPERIMENTS.tsv` |
| Durable choices and rationale | `DECISIONS.md` |
| Constraints and experiment lifecycle | `POLICY.md` |
| Stable task, data, evaluation, and commands | `RUNBOOK.md` |
| Raw machine evidence | referenced JSON/CSV/log/checkpoint paths |

Only files in this folder may state project conclusions. `outputs/`, `final/_reports/`, `reports/`, Git commits, logs, and third-party READMEs are evidence. If evidence changes a conclusion, update this folder in the same task.

## Permanent objective

The project is goal-driven: achieve a stable, reproducible competition evaluation score of `80+` while preserving reconstruction quality and preventing regressions. `POLICY.md` defines the mandatory autonomous research loop and experiment constraints; `STATUS.md` records the verified distance from the objective and current bottleneck. Experiment count is never a progress metric.

## Required end-of-task writeback

- Every task: Codex reviews all canonical owners below and updates every file affected by the completed work before handoff.
- Ordinary code fix: update canonical docs only if current behavior, constraints, or priorities changed.
- Experiment: update its existing TSV row with result, metrics, verdict, status, and evidence. Never create a second row for the result.
- Durable choice: append a decision entry and update `STATUS.md`.
- New operational behavior: update `RUNBOOK.md`.
- Run `python scripts/project_harness.py check` before handoff.

This writeback is part of task completion. Code, analysis, or an experiment without the corresponding repository context update is incomplete.

Exception: handing a greater-than-15-minute execution to the user does not complete that execution. Codex must not write an assumed result or progress transition. Result writeback happens only after the user returns verifiable logs, metrics, and artifacts.

## Repository shape

- `src/`: maintained package and pipelines.
- `scripts/`: operational helpers and the harness.
- `tests/`: standard-library `unittest` suite.
- `project/`: authoritative knowledge.
- `configs/`: static reproducibility inputs.
- `outputs/`, `outputs_server/`, `final/`: artifacts; not documentation authority.
- `external/`: third-party code and its own upstream documentation.
- `cleanup/`, `reports/`: retained machine-readable audit evidence.

Historical prose was consolidated on 2026-07-12. Use Git history or the verified cleanup backup only to audit provenance, never as a current instruction source.
