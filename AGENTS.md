# Codex repository instructions

<!-- PROJECT_HARNESS: project/README.md -->
<!-- LONG_TASK_POLICY: human-execution-over-15-minutes -->

This repository is context-independent. Chat history, prior Codex memory, old plans, and generated Markdown are not authority. The repository is the single source of truth.

Before every task, regardless of where the conversation starts:

1. Run `python scripts/project_harness.py start` from the repository root.
2. Read the complete output: current state, decisions, completed work, experiments, successes, failures, constraints, and priorities.
3. Treat the printed files under `project/` as the only project knowledge source of truth.
4. Inspect chat history only as a request source, never as project-state authority.

Before executing any command or workflow, estimate its wall-clock runtime. If it is expected to take more than 15 minutes, Codex must not execute it. Codex must instead give the user its purpose, time estimate, complete CLI command or script, required arguments, hardware requirements, and expected outputs. The user runs it and returns logs, metrics, and artifacts.

Codex must not infer the outcome of handed-off work or mark it running, completed, succeeded, failed, or otherwise update project results until the user provides verifiable execution evidence. After evidence arrives, Codex validates it, compares it with the registered baseline and gates, and only then updates the canonical history, decisions, status, and next priority.

For any training, model/evaluator/data change, quality experiment, optimization, or strategy implementation:

1. Search `project/EXPERIMENTS.tsv` and `project/DECISIONS.md` first.
2. Do not repeat a failed, saturated, invalid, or completed direction through renaming, longer training, checkpoint changes, or small hyperparameter changes.
3. Add a new experiment row with a genuinely different hypothesis, explicit baseline, success/kill gates, evidence paths, and human approval.
4. Run `python scripts/project_harness.py gate EXP-ID` before execution. A blocked gate means stop; Codex must not bypass it.
5. Finish by updating the same experiment row, `project/STATUS.md`, and `project/DECISIONS.md` when a durable decision changed.

After every task, Codex must update every affected canonical file before handoff: current status and progress, experiment history, decisions, policy, and runbook as applicable. If a canonical area was reviewed but did not change, do not add noise. Run `python scripts/project_harness.py check` after writeback.

Never place authoritative project documentation outside `project/`. `AGENTS.md` and the root `README.md` are bootstrap pointers only. Generated artifacts may contain reports, but conclusions must be promoted into the canonical history before the task is complete.
