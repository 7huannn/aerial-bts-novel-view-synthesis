from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("project_harness", ROOT / "scripts" / "project_harness.py")
assert SPEC and SPEC.loader
HARNESS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HARNESS)


class ProjectHarnessTest(unittest.TestCase):
    def test_repository_harness_is_valid(self) -> None:
        self.assertEqual(HARNESS.check(), [])

    def test_closed_experiment_cannot_run(self) -> None:
        row = next(row for row in HARNESS.rows() if row["id"] == "EXP-011")
        self.assertIn(row["status"], HARNESS.FINAL_STATUSES)
        self.assertNotIn(row["status"], {"approved", "running"})

    def test_only_codex_bootstrap_is_supported(self) -> None:
        self.assertEqual(HARNESS.ENTRYPOINTS, (ROOT / "AGENTS.md",))

    def test_long_tasks_require_human_execution(self) -> None:
        for path in (ROOT / "AGENTS.md", ROOT / "project" / "POLICY.md"):
            text = path.read_text(encoding="utf-8")
            self.assertIn(HARNESS.LONG_TASK_MARKER, text)
            self.assertIn("more than 15 minutes", text)

    def test_experiments_require_public_evidence(self) -> None:
        policy = (ROOT / "project" / "POLICY.md").read_text(encoding="utf-8")
        self.assertIn(HARNESS.PUBLIC_EVIDENCE_MARKER, policy)
        for label in (
            "**Baseline:**", "**Hypothesis:**", "**Supporting evidence:**",
            "**Novelty:**", "**Expected impact:**", "**Success criteria:**",
        ):
            self.assertIn(label, policy)

    def test_goal_driven_80_plus_objective_is_permanent(self) -> None:
        policy = (ROOT / "project" / "POLICY.md").read_text(encoding="utf-8")
        status = (ROOT / "project" / "STATUS.md").read_text(encoding="utf-8")
        self.assertIn(HARNESS.GOAL_DRIVEN_MARKER, policy)
        self.assertIn("stable, reproducible", policy)
        self.assertIn("80+", status)

    def test_executable_experiment_must_target_80_plus(self) -> None:
        row = dict(HARNESS.rows()[0])
        row.update(
            id="EXP-999", status="approved", approval="human:test",
            hypothesis="falsifiable", change="improve hard views", baseline="public evidence",
            evidence="sources and output path", success_gate="numeric", kill_gate="numeric",
            novelty="distinct mechanism",
        )
        with patch.object(HARNESS, "rows", return_value=[row]):
            self.assertIn(
                "EXP-999 expected impact must explain its path toward 80+",
                HARNESS.check(),
            )

    def test_run_cleans_scratch_after_command_failure(self) -> None:
        with tempfile.TemporaryDirectory() as retained:
            pointer = Path(retained) / "scratch.txt"
            script = (
                "from pathlib import Path; import os; "
                "scratch=Path(os.environ['PROJECT_HARNESS_SCRATCH']); "
                "(scratch/'created').write_text('x'); "
                f"Path({str(pointer)!r}).write_text(str(scratch)); "
                "raise SystemExit(7)"
            )
            original_gate = HARNESS.gate
            HARNESS.gate = lambda _experiment_id: 0
            try:
                status = HARNESS.run_experiment("EXP-999", [sys.executable, "-c", script])
            finally:
                HARNESS.gate = original_gate
            scratch = Path(pointer.read_text())
        self.assertEqual(status, 7)
        self.assertFalse(scratch.exists())


if __name__ == "__main__":
    unittest.main()
