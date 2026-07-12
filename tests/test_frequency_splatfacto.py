from __future__ import annotations

import unittest

import torch

from aerial_bts_nvs.nerfstudio.frequency_splatfacto import frequency_discrepancy, radial_frequency_masks


class FrequencySplatfactoTest(unittest.TestCase):
    def test_frequency_band_expands_and_loss_is_zero_for_match(self) -> None:
        low, early = radial_frequency_masks(
            16, 20, device=torch.device("cpu"), dtype=torch.float32, low_radius=0.125, high_progress=0.0
        )
        _, late = radial_frequency_masks(
            16, 20, device=torch.device("cpu"), dtype=torch.float32, low_radius=0.125, high_progress=1.0
        )
        self.assertTrue(torch.any(low))
        self.assertFalse(torch.any(early))
        self.assertGreater(int(late.sum()), int(low.sum()))
        image = torch.rand(16, 20, 3)
        self.assertEqual(float(frequency_discrepancy(image, image, low)), 0.0)

    def test_frequency_loss_detects_detail_difference(self) -> None:
        _, high = radial_frequency_masks(
            16, 16, device=torch.device("cpu"), dtype=torch.float32, low_radius=0.125, high_progress=1.0
        )
        reference = torch.zeros(16, 16, 3)
        reference[::2, ::2] = 1.0
        prediction = torch.zeros_like(reference)
        self.assertGreater(float(frequency_discrepancy(prediction, reference, high)), 0.0)


if __name__ == "__main__":
    unittest.main()
