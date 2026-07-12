import importlib.util
import unittest
from pathlib import Path

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "render_sadgs_targets", Path(__file__).parents[1] / "scripts/render_sadgs_targets.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SadgsTargetCameraTest(unittest.TestCase):
    def test_colmap_extrinsics_round_trip(self) -> None:
        c2w = np.eye(4)
        c2w[:3, 3] = [1.0, 2.0, 3.0]
        rotation, translation = MODULE.colmap_extrinsics(c2w.tolist())
        reconstructed = np.eye(4)
        reconstructed[:3, :3] = rotation.T
        reconstructed[:3, 3] = translation
        np.testing.assert_allclose(np.linalg.inv(reconstructed), c2w)


if __name__ == "__main__":
    unittest.main()
