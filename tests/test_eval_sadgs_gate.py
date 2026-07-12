import importlib.util
import sys
import unittest
from pathlib import Path


SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("eval_sadgs_gate", SCRIPTS / "eval_sadgs_gate.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def result(psnr: float, roi_psnr: float, hard_psnr: float) -> dict:
    frames = [
        {"frame_id": frame_id, "bts_proxy": {"psnr": hard_psnr}}
        for frame_id in sorted(MODULE.HARD_FRAMES)
    ]
    return {
        "full": {"psnr": psnr, "ssim": 0.66, "mae": 0.052},
        "focus": {"mean_laplacian_variance_ratio": 0.28},
        "bts_proxy": {"psnr": roi_psnr},
        "frames": frames,
    }


class SadgsGateTest(unittest.TestCase):
    def test_all_registered_thresholds_pass(self) -> None:
        baseline = result(21.612863, 22.043043, 18.0)
        baseline["focus"]["mean_laplacian_variance_ratio"] = 0.250966
        candidate = result(21.82, 22.35, 18.51)
        lpips = {"candidate": 0.1700, "candidate_minus_baseline": -0.0101}
        gate = MODULE.gate(candidate, baseline, lpips)
        self.assertEqual(gate["status"], "metrics_pass")
        self.assertTrue(all(gate["checks"].values()))


if __name__ == "__main__":
    unittest.main()
