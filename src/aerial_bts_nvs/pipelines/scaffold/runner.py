from __future__ import annotations

from pathlib import Path

from ...common.layout import processed_data_root, raw_data_root
from .bootstrap_sample_scene import bootstrap_sample_dataset
from .stage_01_inventory import stage_01_inventory
from .stage_02_pose_qa import stage_02_pose_qa
from .stage_03_masking import stage_03_masking
from .stage_04_geometry_prior import stage_04_geometry_prior
from .stage_05_debug_baseline_mini_gaussian_cpu import stage_05_debug_baseline_mini_gaussian_cpu


def run_phase1(project_root: Path) -> None:
    ensure_sample_if_empty(project_root)
    raw_root = raw_data_root(project_root)
    processed_root = processed_data_root(project_root)
    for scene_dir in sorted(path for path in raw_root.iterdir() if path.is_dir()):
        manifest_path = stage_01_inventory(scene_dir, processed_root)
        stage_02_pose_qa(manifest_path)
        stage_03_masking(manifest_path)
        stage_04_geometry_prior(manifest_path)
        stage_05_debug_baseline_mini_gaussian_cpu(manifest_path)


def ensure_sample_if_empty(project_root: Path) -> None:
    raw_root = raw_data_root(project_root)
    raw_root.mkdir(parents=True, exist_ok=True)
    if any(path.is_dir() for path in raw_root.iterdir()):
        return
    bootstrap_sample_dataset(project_root)
