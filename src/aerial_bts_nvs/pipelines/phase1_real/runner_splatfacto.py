from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ...common.io import read_json, relpath, write_json, write_text
from ...common.layout import phase1_real_env_root, phase1_real_step_root, processed_data_root
from .export_colmap_train import export_scene_for_splatfacto
from .prepare_env_gsplat import build_nerfstudio_env, get_safe_profile_settings, prepare_phase1_real_env, shell_quote


def run_phase1_real(
    project_root: Path,
    scene_id: str | None,
    ns_python: Path,
    max_num_iterations: int,
    output_tag: str,
    skip_train: bool,
    skip_prepare: bool,
    safe_profile: str,
    max_jobs: int | None,
) -> None:
    processed_root = processed_data_root(project_root)
    scenes = [processed_root / scene_id] if scene_id else sorted(path for path in processed_root.iterdir() if path.is_dir())
    if not scenes:
        raise RuntimeError("No processed scenes found. Run phase1 scaffold first.")
    if not ns_python.exists():
        raise FileNotFoundError(f"Nerfstudio python not found: {ns_python}")
    ns_train = ns_python.parent / "ns-train"
    if not ns_train.exists():
        raise FileNotFoundError(f"ns-train not found next to {ns_python}")
    safe_settings = get_safe_profile_settings(safe_profile, max_num_iterations=max_num_iterations, max_jobs=max_jobs)
    runtime_env = build_nerfstudio_env(ns_python, project_root, safe_settings["max_jobs"])
    prepare_root = phase1_real_env_root(project_root, output_tag)
    if not skip_prepare:
        prepare_phase1_real_env(project_root=project_root, ns_python=ns_python, output_tag=output_tag, safe_profile=safe_profile, max_jobs=safe_settings["max_jobs"])

    for scene_dir in scenes:
        manifest_path = scene_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        if "stage_d" not in manifest.get("artifacts", {}):
            raise RuntimeError(f"Scene {manifest['scene_id']} missing Stage D sparse prior. Run phase1 first.")

        export_step_root = phase1_real_step_root(project_root, manifest["scene_id"], output_tag, "01_export_colmap_train")
        train_step_root = phase1_real_step_root(project_root, manifest["scene_id"], output_tag, "02_train_splatfacto")
        render_step_root = phase1_real_step_root(project_root, manifest["scene_id"], output_tag, "03_render_eval")
        export_root = export_step_root / "dataset"
        train_output_root = train_step_root / "nerfstudio"
        render_root = render_step_root / "renders"
        validation_root = render_step_root / "validation"
        reports_root = render_step_root / "reports"
        reports_root.mkdir(parents=True, exist_ok=True)

        log_phase1_real_progress(manifest["scene_id"], "1/3 export")
        export_info = export_scene_for_splatfacto(manifest_path, export_root)
        write_json(export_step_root / "export_info.json", export_info)
        training_command = build_ns_train_command(ns_train=ns_train, export_root=export_root, train_output_root=train_output_root, scene_id=manifest["scene_id"], safe_settings=safe_settings)
        write_text(
            train_step_root / "train_command.sh",
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f"export CUDA_HOME={shell_quote(runtime_env['CUDA_HOME'])}",
                    f"export MAX_JOBS={shell_quote(runtime_env['MAX_JOBS'])}",
                    f"export PATH={shell_quote(str(ns_python.parent))}:$PATH",
                    " ".join(shell_quote(arg) for arg in training_command),
                ]
            ),
        )
        os.chmod(train_step_root / "train_command.sh", 0o755)
        if not skip_train:
            log_phase1_real_progress(manifest["scene_id"], f"2/3 train ({safe_settings['max_num_iterations']} iters)")
            subprocess.run(training_command, check=True, cwd=project_root, env=runtime_env)

        config_path = find_single_file(train_output_root, "config.yml")
        log_phase1_real_progress(manifest["scene_id"], "3/3 render-eval")
        subprocess.run(
            [
                str(ns_python),
                "-m",
                "aerial_bts_nvs.pipelines.phase1_real.render_eval_splatfacto",
                "--config-path",
                str(config_path),
                "--manifest-path",
                str(manifest_path),
                "--output-root",
                str(render_root),
                "--validation-root",
                str(validation_root),
                "--ns-export-root",
                str(export_root),
            ],
            check=True,
            cwd=project_root,
            env=runtime_env,
        )
        write_experiment_cards(
            manifest_path,
            reports_root,
            read_json(validation_root / "render_metrics.json"),
            config_path,
            export_info,
            max_num_iterations,
            ns_python,
            safe_profile,
            safe_settings,
            prepare_root / "prepare_report.json",
        )
        log_phase1_real_progress(manifest["scene_id"], "done")


def log_phase1_real_progress(scene_id: str, message: str) -> None:
    print(f"[phase1-real][{scene_id}] {message}", file=sys.stderr, flush=True)


def build_ns_train_command(
    ns_train: Path,
    export_root: Path,
    train_output_root: Path,
    scene_id: str,
    safe_settings: dict[str, int | str],
) -> list[str]:
    return [
        str(ns_train),
        "splatfacto",
        "--output-dir",
        str(train_output_root),
        "--experiment-name",
        scene_id,
        "--project-name",
        "phase1-real",
        "--timestamp",
        "run",
        "--vis",
        "tensorboard",
        "--viewer.quit-on-train-completion",
        "True",
        "--machine.device-type",
        "cuda",
        "--max-num-iterations",
        str(safe_settings["max_num_iterations"]),
        "--steps-per-save",
        str(safe_settings["steps_per_save"]),
        "--steps-per-eval-image",
        str(safe_settings["steps_per_eval_image"]),
        "--steps-per-eval-all-images",
        str(safe_settings["steps_per_eval_all_images"]),
        "--pipeline.model.enable-collider",
        "False",
        "--pipeline.model.use-absgrad",
        "True",
        "--pipeline.model.random-init",
        "False",
        "--pipeline.model.background-color",
        "black",
        "colmap",
        "--data",
        str(export_root),
        "--images-path",
        "images",
        "--masks-path",
        "masks",
        "--colmap-path",
        "colmap/sparse/0",
        "--orientation-method",
        "none",
        "--center-method",
        "none",
        "--auto-scale-poses",
        "False",
        "--assume-colmap-world-coordinate-convention",
        "False",
        "--eval-mode",
        "all",
        "--load-3D-points",
        "True",
    ]


def write_experiment_cards(
    manifest_path: Path,
    exp_root: Path,
    render_metrics: dict,
    config_path: Path,
    export_info: dict,
    max_num_iterations: int,
    ns_python: Path,
    safe_profile: str,
    safe_settings: dict[str, int | str],
    prepare_report_path: Path,
) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    real_metrics = render_metrics["metrics"]
    mini_metrics = manifest.get("artifacts", {}).get("stage_e", {})
    target_metrics = real_metrics.get("target", {})
    manifest.setdefault("artifacts", {})["stage_e_real"] = {
        "backend": "nerfstudio-splatfacto",
        "config_path": relpath(config_path, scene_dir),
        "export_root": relpath(Path(export_info["export_root"]), scene_dir),
        "train_psnr": real_metrics["train"]["psnr"],
        "heldout_psnr": real_metrics["heldout"]["psnr"],
        "target_psnr": target_metrics.get("psnr"),
    }
    write_json(manifest_path, manifest)
    write_text(
        exp_root / "splatfacto_experiment_card.md",
        "\n".join(
            [
                f"# Phase 1-real Experiment - {manifest['scene_id']}",
                "",
                "- backbone: nerfstudio splatfacto + gsplat",
                "- init: exported COLMAP 3D points from Stage D geometry prior",
                f"- trainer_python: {ns_python}",
                f"- safe_profile: {safe_profile}",
                f"- max_jobs: {safe_settings['max_jobs']}",
                f"- max_num_iterations: {max_num_iterations}",
                f"- config_path: {config_path}",
                f"- prepare_report: {prepare_report_path}",
                f"- target_views: {len(manifest.get('target_views', []))}",
                "",
                "## Metrics",
                f"- train_psnr: {real_metrics['train']['psnr']:.3f}",
                f"- heldout_psnr: {real_metrics['heldout']['psnr']:.3f}",
                f"- heldout_ssim: {real_metrics['heldout']['ssim']:.4f}",
                f"- heldout_lpips: {real_metrics['heldout']['lpips']:.4f}" if "lpips" in real_metrics["heldout"] else "- heldout_lpips: n/a (install lpips package)",
                f"- heldout_lpips_proxy: {real_metrics['heldout']['lpips_proxy']:.4f}",
                f"- target_psnr: {target_metrics['psnr']:.3f}" if "psnr" in target_metrics else "- target_psnr: n/a (no target ground truth)",
            ]
        ),
    )
    write_text(
        exp_root / "splatfacto_vs_mini_gaussian_cpu.md",
        "\n".join(
            [
                f"# Mini vs Real 3DGS - {manifest['scene_id']}",
                "",
                "| backend | train_psnr | heldout_psnr | notes |",
                "|---|---:|---:|---|",
                f"| mini_gaussian_cpu | {mini_metrics.get('train_psnr', float('nan')):.3f} | {mini_metrics.get('heldout_psnr', float('nan')):.3f} | scaffold/debug fallback |",
                f"| nerfstudio-splatfacto | {real_metrics['train']['psnr']:.3f} | {real_metrics['heldout']['psnr']:.3f} | real 3DGS baseline |",
            ]
        ),
    )


def find_single_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]
