from __future__ import annotations

import unittest

import numpy as np

from aerial_bts_nvs.common.geometry import qvec_to_rotmat, rotmat_to_qvec


class QuaternionRoundtripTest(unittest.TestCase):
    def test_rotmat_qvec_roundtrip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(20):
            qvec = rng.normal(size=4)
            qvec /= np.linalg.norm(qvec)
            rotation = qvec_to_rotmat(qvec)
            restored = qvec_to_rotmat(rotmat_to_qvec(rotation))
            self.assertLess(np.max(np.abs(rotation - restored)), 1e-10)


if __name__ == "__main__":
    unittest.main()
