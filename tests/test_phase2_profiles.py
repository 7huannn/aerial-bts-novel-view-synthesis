from __future__ import annotations

import unittest

from aerial_bts_nvs.pipelines.phase2_real.runner_splatfacto import PHASE2_PROFILES


class Phase2ProfilesTest(unittest.TestCase):
    def test_new_nomask_profiles_keep_masks_disabled(self) -> None:
        for name in (
            "aa-no-mask-lessdown",
            "aa-no-mask-fps-lessdown",
            "aa-no-mask-bilateral-lessdown",
        ):
            with self.subTest(profile=name):
                self.assertIn(name, PHASE2_PROFILES)
                self.assertFalse(PHASE2_PROFILES[name]["use_masks"])

    def test_lessdown_profile_matches_known_good_resolution_knobs(self) -> None:
        args = PHASE2_PROFILES["aa-no-mask-lessdown"]["extra_train_args"]
        self.assertIn("--pipeline.model.num-downscales", args)
        self.assertIn("1", args)
        self.assertIn("--pipeline.model.resolution-schedule", args)
        self.assertIn("1500", args)


if __name__ == "__main__":
    unittest.main()
