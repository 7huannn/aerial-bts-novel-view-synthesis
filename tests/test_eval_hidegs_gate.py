import unittest

from scripts.eval_hidegs_gate import gate


def metrics(psnr: float, ssim: float, mae: float, bts: float, focus: float) -> dict:
    frames = [
        {"frame_id": name, "bts_proxy": {"psnr": bts}}
        for name in (
            "DJI_20241227155431_0059_V",
            "DJI_20241227155432_0060_V",
            "DJI_20241227155433_0061_V",
        )
    ]
    return {
        "full": {"psnr": psnr, "ssim": ssim, "mae": mae},
        "focus": {"mean_laplacian_variance_ratio": focus},
        "bts_proxy": {"psnr": bts},
        "frames": frames,
    }


class EvalHiDeGSGateTests(unittest.TestCase):
    def test_gate_passes_registered_thresholds(self) -> None:
        baseline = metrics(21.612863, 0.655964, 0.052453, 22.043043, 0.250966)
        candidate = metrics(21.812864, 0.653964, 0.053453, 22.543044, 0.276064)
        lpips = {"candidate": 0.170120, "candidate_minus_baseline": -0.010001}
        self.assertEqual(gate(candidate, baseline, lpips)["status"], "metrics_pass")

    def test_gate_rejects_missing_full_psnr_gain(self) -> None:
        baseline = metrics(21.612863, 0.655964, 0.052453, 22.043043, 0.250966)
        candidate = metrics(21.70, 0.653964, 0.053453, 22.543044, 0.276064)
        lpips = {"candidate": 0.170120, "candidate_minus_baseline": -0.010001}
        self.assertEqual(gate(candidate, baseline, lpips)["status"], "failed")


if __name__ == "__main__":
    unittest.main()
