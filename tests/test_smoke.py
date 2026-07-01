import shutil
import tempfile
import unittest
from pathlib import Path

from aerial_bts_nvs.pipeline import bootstrap_sample_dataset, run_phase1


class SmokeTest(unittest.TestCase):
    def test_phase1_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for name in ("data/raw", "data/processed", "experiments", "outputs"):
                (root / name).mkdir(parents=True, exist_ok=True)
            bootstrap_sample_dataset(root)
            run_phase1(root)
            scene_root = root / "data" / "processed" / "sample_bts_tower"
            self.assertTrue((scene_root / "manifest.json").exists())
            self.assertTrue((scene_root / "stage_d_sparse_points.ply").exists())
            self.assertTrue((root / "experiments" / "sample_bts_tower" / "baseline-mini-gs" / "checkpoint_locked.npz").exists())
            self.assertTrue((root / "outputs" / "sample_bts_tower" / "validation" / "heldout_validation_v1.md").exists())


if __name__ == "__main__":
    unittest.main()
