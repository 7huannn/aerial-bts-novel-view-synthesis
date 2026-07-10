from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aerial_bts_nvs.pipelines.splatfacto_runner import build_ns_train_command, ensure_config_dataset_path


class SplatfactoRunnerCommandTest(unittest.TestCase):
    def test_build_ns_train_command_uses_masks_by_default(self) -> None:
        command = build_ns_train_command(
            ns_train=Path("/tmp/ns-train"),
            export_root=Path("/tmp/export"),
            train_output_root=Path("/tmp/out"),
            scene_id="demo",
            project_name="demo",
            safe_settings={
                "max_num_iterations": 1000,
                "steps_per_save": 100,
                "steps_per_eval_image": 100,
                "steps_per_eval_all_images": 1000,
            },
            extra_train_args=None,
            use_masks=True,
        )
        self.assertIn("--masks-path", command)

    def test_build_ns_train_command_can_skip_masks(self) -> None:
        command = build_ns_train_command(
            ns_train=Path("/tmp/ns-train"),
            export_root=Path("/tmp/export"),
            train_output_root=Path("/tmp/out"),
            scene_id="demo",
            project_name="demo",
            safe_settings={
                "max_num_iterations": 1000,
                "steps_per_save": 100,
                "steps_per_eval_image": 100,
                "steps_per_eval_all_images": 1000,
            },
            extra_train_args=None,
            use_masks=False,
        )
        self.assertNotIn("--masks-path", command)

    def test_build_ns_train_command_can_disable_absgrad(self) -> None:
        command = build_ns_train_command(
            ns_train=Path("/tmp/ns-train"),
            export_root=Path("/tmp/export"),
            train_output_root=Path("/tmp/out"),
            scene_id="demo",
            project_name="demo",
            safe_settings={
                "max_num_iterations": 1000,
                "steps_per_save": 100,
                "steps_per_eval_image": 100,
                "steps_per_eval_all_images": 1000,
            },
            extra_train_args=None,
            use_masks=False,
            use_absgrad=False,
        )
        idx = command.index("--pipeline.model.use-absgrad")
        self.assertEqual(command[idx + 1], "False")

    def test_build_ns_train_command_can_use_custom_method_and_checkpoint(self) -> None:
        command = build_ns_train_command(
            ns_train=Path("/tmp/ns-train"),
            export_root=Path("/tmp/export"),
            train_output_root=Path("/tmp/out"),
            scene_id="demo",
            project_name="demo",
            safe_settings={
                "max_num_iterations": 1000,
                "steps_per_save": 100,
                "steps_per_eval_image": 100,
                "steps_per_eval_all_images": 1000,
            },
            extra_train_args=["--pipeline.datamanager.use-mixed-roi-training", "True"],
            use_masks=True,
            method_name="breakout-roi-joint-v1",
            load_checkpoint=Path("/tmp/base.ckpt"),
        )
        self.assertEqual(command[1], "breakout-roi-joint-v1")
        self.assertIn("--load-checkpoint", command)
        self.assertIn("/tmp/base.ckpt", command)

    def test_ensure_config_dataset_path_links_missing_probe_export(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_root = root / "fresh-export"
            export_root.mkdir()
            stale_root = root / "old-export"
            config_path = root / "config.yml"
            config_path.write_text(
                "\n".join(
                    [
                        "      data: !!python/object/apply:pathlib.PosixPath",
                        "      - /",
                        *[f"      - {part}" for part in stale_root.parts[1:]],
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            ensure_config_dataset_path(config_path, export_root)
            self.assertTrue(stale_root.is_symlink())
            self.assertEqual(stale_root.resolve(), export_root.resolve())


if __name__ == "__main__":
    unittest.main()
