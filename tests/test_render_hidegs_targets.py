import unittest

import numpy as np

from scripts.render_hidegs_targets import colmap_extrinsics


class RenderHiDeGSTargetsTests(unittest.TestCase):
    def test_identity_pose_round_trips(self) -> None:
        rotation, translation = colmap_extrinsics(np.eye(4).tolist())
        np.testing.assert_allclose(rotation, np.eye(3))
        np.testing.assert_allclose(translation, np.zeros(3))

    def test_rejects_non_homogeneous_pose(self) -> None:
        with self.assertRaises(ValueError):
            colmap_extrinsics(np.eye(3).tolist())


if __name__ == "__main__":
    unittest.main()
