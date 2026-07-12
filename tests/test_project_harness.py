from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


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


if __name__ == "__main__":
    unittest.main()
