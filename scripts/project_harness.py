from __future__ import annotations

import argparse
import csv
import os
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "project"
LOAD_ORDER = (
    "README.md",
    "STATUS.md",
    "POLICY.md",
    "EXPERIMENTS.tsv",
    "DECISIONS.md",
    "RUNBOOK.md",
)
ENTRYPOINTS = (
    ROOT / "AGENTS.md",
)
FINAL_STATUSES = {"succeeded", "failed", "saturated", "invalid", "mechanics_only", "cancelled"}
ALL_STATUSES = FINAL_STATUSES | {"proposed", "approved", "running"}
EXCLUDED_DOC_ROOTS = {"external", "outputs", "outputs_server", "final", "final_all_images", ".git", ".pytest_cache"}
LONG_TASK_MARKER = "LONG_TASK_POLICY: human-execution-over-15-minutes"
PUBLIC_EVIDENCE_MARKER = "PUBLIC_EVIDENCE_POLICY: required-before-experiment"
GOAL_DRIVEN_MARKER = "GOAL_DRIVEN_POLICY: reproducible-score-80-plus"
SCRATCH_ENV = {
    "PROJECT_HARNESS_SCRATCH": ".",
    "TMPDIR": "tmp",
    "TMP": "tmp",
    "TEMP": "tmp",
    "XDG_CACHE_HOME": "cache",
    "PIP_CACHE_DIR": "pip",
    "PYTHONPYCACHEPREFIX": "pycache",
    "TORCH_EXTENSIONS_DIR": "torch-extensions",
    "TRITON_CACHE_DIR": "triton",
    "CUDA_CACHE_PATH": "cuda",
    "HF_HOME": "huggingface",
    "MPLCONFIGDIR": "matplotlib",
    "NUMBA_CACHE_DIR": "numba",
    "CONDA_ENVS_PATH": "conda-envs",
    "CONDA_PKGS_DIRS": "conda-pkgs",
    "WORKON_HOME": "virtualenvs",
}


def rows() -> list[dict[str, str]]:
    with (PROJECT / "EXPERIMENTS.tsv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def check() -> list[str]:
    errors: list[str] = []
    for name in LOAD_ORDER:
        path = PROJECT / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing canonical file: {path.relative_to(ROOT)}")

    marker = "PROJECT_HARNESS: project/README.md"
    for path in ENTRYPOINTS:
        if not path.is_file() or marker not in path.read_text(encoding="utf-8"):
            errors.append(f"missing harness marker: {path.relative_to(ROOT)}")
    for path in (ROOT / "AGENTS.md", PROJECT / "POLICY.md"):
        if path.is_file() and LONG_TASK_MARKER not in path.read_text(encoding="utf-8"):
            errors.append(f"missing long-task policy marker: {path.relative_to(ROOT)}")
    if PUBLIC_EVIDENCE_MARKER not in (PROJECT / "POLICY.md").read_text(encoding="utf-8"):
        errors.append("missing public-evidence experiment policy")
    if GOAL_DRIVEN_MARKER not in (PROJECT / "POLICY.md").read_text(encoding="utf-8"):
        errors.append("missing permanent 80+ objective policy")
    seen: set[str] = set()
    required = {
        "id", "date", "method", "scope", "hypothesis", "change", "baseline",
        "result", "metrics", "verdict", "status", "reopen_of", "reopen_evidence",
        "approval", "evidence", "success_gate", "kill_gate", "novelty",
    }
    experiment_rows = rows()
    if experiment_rows and set(experiment_rows[0]) != required:
        errors.append("EXPERIMENTS.tsv columns do not match the canonical schema")
    for row in experiment_rows:
        experiment_id = row.get("id", "")
        if not experiment_id.startswith("EXP-") or experiment_id in seen:
            errors.append(f"invalid or duplicate experiment id: {experiment_id!r}")
        seen.add(experiment_id)
        if row.get("status") not in ALL_STATUSES:
            errors.append(f"invalid status for {experiment_id}: {row.get('status')!r}")
        if row.get("reopen_of") and not row.get("reopen_evidence"):
            errors.append(f"reopened experiment lacks new evidence: {experiment_id}")
        if row.get("status") in {"approved", "running"}:
            for field in (
                "hypothesis", "change", "baseline", "approval", "evidence",
                "success_gate", "kill_gate", "novelty",
            ):
                if not row.get(field):
                    errors.append(f"{experiment_id} is executable but lacks {field}")
            if not (row.get("approval") or "").startswith("human:"):
                errors.append(f"{experiment_id} approval must start with 'human:'")
            if "80+" not in (row.get("change") or ""):
                errors.append(f"{experiment_id} expected impact must explain its path toward 80+")

    allowed_root_markdown = {"README.md", "AGENTS.md"}
    for path in ROOT.rglob("*.md"):
        relative = path.relative_to(ROOT)
        if relative.parts[0] in EXCLUDED_DOC_ROOTS or relative.parts[0] == "project":
            continue
        if len(relative.parts) == 1 and relative.name in allowed_root_markdown:
            continue
        errors.append(f"authoritative Markdown must live in project/: {relative}")
    return errors


def start() -> int:
    errors = check()
    if errors:
        print("HARNESS INVALID")
        for error in errors:
            print(f"- {error}")
        return 1
    for name in LOAD_ORDER:
        print(f"\n===== {PROJECT.relative_to(ROOT) / name} =====\n")
        print((PROJECT / name).read_text(encoding="utf-8").rstrip())
    print("\n===== END PROJECT HARNESS =====")
    return 0


def gate(experiment_id: str) -> int:
    errors = check()
    if errors:
        print("BLOCKED: project harness is invalid; run `python scripts/project_harness.py check`.")
        return 1
    matches = [row for row in rows() if row["id"] == experiment_id]
    if not matches:
        print(f"BLOCKED: {experiment_id} is not registered in project/EXPERIMENTS.tsv.")
        return 1
    row = matches[0]
    status = row["status"]
    if status not in {"approved", "running"}:
        print(f"BLOCKED: {experiment_id} has status {status!r}, not 'approved' or 'running'.")
        return 1
    if row["reopen_of"] and not row["reopen_evidence"]:
        print(f"BLOCKED: {experiment_id} reopens {row['reopen_of']} without new evidence.")
        return 1
    print(f"ALLOWED: {experiment_id} ({status})")
    print(f"hypothesis: {row['hypothesis']}")
    print(f"change: {row['change']}")
    print(f"baseline: {row['baseline']}")
    print(f"approval: {row['approval']}")
    return 0


def run_experiment(experiment_id: str, command: list[str]) -> int:
    if gate(experiment_id):
        return 1
    if not command:
        print("BLOCKED: run requires a command after `--`.")
        return 2
    try:
        with tempfile.TemporaryDirectory(prefix=f"project-harness-{experiment_id.lower()}-") as raw:
            scratch = Path(raw)
            environment = os.environ.copy()
            for name, relative in SCRATCH_ENV.items():
                path = scratch / relative
                path.mkdir(parents=True, exist_ok=True)
                environment[name] = str(path)
            return subprocess.run(command, cwd=ROOT, env=environment, check=False).returncode
    except FileNotFoundError as error:
        print(f"FAILED: command not found: {error.filename}")
        return 127
    except KeyboardInterrupt:
        return 130


def main() -> int:
    parser = argparse.ArgumentParser(description="Load and validate the repository project harness")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("start", help="validate and print all mandatory project context")
    subparsers.add_parser("check", help="validate canonical documentation and experiment registry")
    gate_parser = subparsers.add_parser("gate", help="verify an experiment is registered and approved")
    gate_parser.add_argument("experiment_id")
    run_parser = subparsers.add_parser("run", help="run an approved experiment with automatic scratch cleanup")
    run_parser.add_argument("experiment_id")
    run_parser.add_argument("argv", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.command == "start":
        return start()
    if args.command == "gate":
        return gate(args.experiment_id)
    if args.command == "run":
        command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
        return run_experiment(args.experiment_id, command)
    errors = check()
    if errors:
        print("HARNESS INVALID")
        for error in errors:
            print(f"- {error}")
        return 1
    print(f"HARNESS OK: {len(rows())} experiments; {len(LOAD_ORDER)} canonical files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
