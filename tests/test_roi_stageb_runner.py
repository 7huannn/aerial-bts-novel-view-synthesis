from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aerial_bts_nvs.pipelines.roi_finetune.runner import compute_total_iterations, resolve_base_checkpoint


class RoiStageBRunnerTest(unittest.TestCase):
    def test_compute_total_iterations_adds_on_top_of_loaded_step(self) -> None:
        self.assertEqual(compute_total_iterations(29999, 30000), 59999)

    def test_resolve_base_checkpoint_picks_latest_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "outputs/runs/scene_a/phase2_real/base/02_train_splatfacto/run/nerfstudio_models"
            models.mkdir(parents=True, exist_ok=True)
            (models / "step-000010000.ckpt").write_text("", encoding="utf-8")
            (models / "step-000029999.ckpt").write_text("", encoding="utf-8")

            checkpoint, step = resolve_base_checkpoint(root, "scene_a", "base")

            self.assertEqual(checkpoint.name, "step-000029999.ckpt")
            self.assertEqual(step, 29999)


if __name__ == "__main__":
    unittest.main()
