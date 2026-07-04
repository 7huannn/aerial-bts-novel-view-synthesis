from __future__ import annotations

import os
import sys
from pathlib import Path


def vai_nvs_data_root(project_root: Path) -> Path:
    return project_root / "outputs"


def raw_data_root(project_root: Path) -> Path:
    return vai_nvs_data_root(project_root) / "raw"


def processed_data_root(project_root: Path) -> Path:
    return vai_nvs_data_root(project_root) / "processed"


def external_data_root(project_root: Path) -> Path:
    return vai_nvs_data_root(project_root) / "external"


def default_nerfstudio_python() -> Path:
    env_python = os.environ.get("BTS_NERFSTUDIO_PYTHON")
    if env_python:
        return Path(env_python).resolve()
    preferred = Path("/home/thuan/miniconda3/envs/py311/bin/python")
    if preferred.exists():
        return preferred
    return Path(sys.executable).resolve()


def project_root_from_scene_dir(scene_dir: Path) -> Path:
    return scene_dir.parents[2]


def runs_root(project_root: Path) -> Path:
    return vai_nvs_data_root(project_root) / "runs"


def pipeline_root(project_root: Path, scene_id: str, pipeline_name: str, output_tag: str) -> Path:
    return runs_root(project_root) / scene_id / pipeline_name / output_tag


def pipeline_step_root(project_root: Path, scene_id: str, pipeline_name: str, output_tag: str, step_name: str) -> Path:
    root = pipeline_root(project_root, scene_id, pipeline_name, output_tag) / step_name
    root.mkdir(parents=True, exist_ok=True)
    return root


def pipeline_env_root(project_root: Path, pipeline_name: str, output_tag: str) -> Path:
    root = runs_root(project_root) / "_env" / pipeline_name / output_tag / "00_prepare_env_gsplat"
    root.mkdir(parents=True, exist_ok=True)
    return root


def scaffold_pipeline_root(project_root: Path, scene_id: str) -> Path:
    return runs_root(project_root) / scene_id / "scaffold"


def scaffold_step_root(project_root: Path, scene_id: str, step_name: str) -> Path:
    root = scaffold_pipeline_root(project_root, scene_id) / step_name
    root.mkdir(parents=True, exist_ok=True)
    return root


def phase1_real_pipeline_root(project_root: Path, scene_id: str, output_tag: str) -> Path:
    return pipeline_root(project_root, scene_id, "phase1_real", output_tag)


def phase1_real_step_root(project_root: Path, scene_id: str, output_tag: str, step_name: str) -> Path:
    return pipeline_step_root(project_root, scene_id, "phase1_real", output_tag, step_name)


def phase1_real_env_root(project_root: Path, output_tag: str) -> Path:
    return pipeline_env_root(project_root, "phase1_real", output_tag)
