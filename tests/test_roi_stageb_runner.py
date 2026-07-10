from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from aerial_bts_nvs.pipelines.roi_finetune.runner import (
    compute_total_iterations,
    discover_existing_stageb_checkpoints,
    resolve_base_checkpoint,
    resolve_stageb_dataset_mode,
)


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

    def test_discover_existing_stageb_checkpoints_sorts_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "nerfstudio" / "scene_a" / "splatfacto" / "run" / "nerfstudio_models"
            models.mkdir(parents=True, exist_ok=True)
            (models / "step-000010000.ckpt").write_text("", encoding="utf-8")
            (models / "step-000075300.ckpt").write_text("", encoding="utf-8")

            checkpoints = discover_existing_stageb_checkpoints(root)

            self.assertEqual([path.name for path in checkpoints], ["step-000010000.ckpt", "step-000075300.ckpt"])

    def test_resolve_stageb_dataset_mode_uses_roi_crop_when_flag_enabled(self) -> None:
        dataset_mode = resolve_stageb_dataset_mode(
            {"feature_flags": {"use_roi_crop_sampling": True}},
            "full-frame-selected",
        )
        self.assertEqual(dataset_mode, "roi-crop")


if __name__ == "__main__":
    unittest.main()
