from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..common.io import read_json, relpath, write_json, write_text
from ..common.layout import pipeline_env_root, pipeline_step_root, processed_data_root, pipeline_root
from .phase1_real.export_colmap_train import export_scene_for_splatfacto
from .phase1_real.prepare_env_gsplat import build_nerfstudio_env, get_safe_profile_settings, prepare_phase1_real_env, shell_quote


def run_splatfacto_pipeline(
    project_root: Path,
    scene_id: str | None,
    ns_python: Path,
    max_num_iterations: int,
    output_tag: str,
    skip_train: bool,
    skip_prepare: bool,
    safe_profile: str,
    max_jobs: int | None,
    pipeline_name: str,
    project_name: str,
    train_profile: str,
    extra_train_args: list[str] | None = None,
    use_masks: bool = True,
    use_absgrad: bool = True,
    method_name: str = "splatfacto",
    load_checkpoint: Path | None = None,
    dry_run_extra_lines: list[str] | None = None,
    comparison_ref: dict | None = None,
    production_all_images: bool = False,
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
    if load_checkpoint is not None:
        runtime_env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    repo_methods = ",".join(
        [
            "breakout-roi-joint-v1=aerial_bts_nvs.nerfstudio.breakout_roi_joint:breakout_roi_joint_v1_method",
            "breakout-roi-geometry-v1=aerial_bts_nvs.nerfstudio.breakout_roi_geometry:breakout_roi_geometry_v1_method",
            "fregs-splatfacto=aerial_bts_nvs.nerfstudio.frequency_splatfacto:frequency_splatfacto_method",
        ]
    )
    runtime_env["NERFSTUDIO_METHOD_CONFIGS"] = ",".join(
        part for part in [runtime_env.get("NERFSTUDIO_METHOD_CONFIGS", ""), repo_methods] if part
    )
    prepare_root = pipeline_env_root(project_root, pipeline_name, output_tag)
    if not skip_prepare:
        prepare_phase1_real_env(
            project_root=project_root,
            ns_python=ns_python,
            output_tag=output_tag,
            safe_profile=safe_profile,
            max_jobs=safe_settings["max_jobs"],
            pipeline_name=pipeline_name,
        )

    for scene_dir in scenes:
        manifest_path = scene_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = read_json(manifest_path)
        if "stage_d" not in manifest.get("artifacts", {}):
            raise RuntimeError(f"Scene {manifest['scene_id']} missing Stage D sparse prior. Run phase1 first.")

        export_step_root = pipeline_step_root(project_root, manifest["scene_id"], pipeline_name, output_tag, "01_export_colmap_train")
        train_step_root = pipeline_step_root(project_root, manifest["scene_id"], pipeline_name, output_tag, "02_train_splatfacto")
        render_step_root = pipeline_step_root(project_root, manifest["scene_id"], pipeline_name, output_tag, "03_render_eval")
        export_root = export_step_root / "dataset"
        train_output_root = train_step_root / "nerfstudio"
        render_root = render_step_root / "renders"
        validation_root = render_step_root / "validation"
        reports_root = render_step_root / "reports"
        reports_root.mkdir(parents=True, exist_ok=True)

        log_pipeline_progress(pipeline_name, manifest["scene_id"], "1/3 export")
        export_info = export_scene_for_splatfacto(
            manifest_path, export_root, include_heldout=production_all_images
        )
        write_json(export_step_root / "export_info.json", export_info)
        training_command = build_ns_train_command(
            ns_train=ns_train,
            export_root=export_root,
            train_output_root=train_output_root,
            scene_id=manifest["scene_id"],
            project_name=project_name,
            safe_settings=safe_settings,
            extra_train_args=extra_train_args,
            use_masks=use_masks,
            use_absgrad=use_absgrad,
            method_name=method_name,
            load_checkpoint=load_checkpoint,
        )
        write_text(
            train_step_root / "train_command.sh",
            "\n".join(
                [
                    "#!/usr/bin/env bash",
                    f"export CUDA_HOME={shell_quote(runtime_env['CUDA_HOME'])}",
                    f"export MAX_JOBS={shell_quote(runtime_env['MAX_JOBS'])}",
                    f"export PYTHONPATH={shell_quote(runtime_env['PYTHONPATH'])}",
                    f"export NERFSTUDIO_METHOD_CONFIGS={shell_quote(runtime_env['NERFSTUDIO_METHOD_CONFIGS'])}",
                    *(
                        [
                            f"export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD={shell_quote(runtime_env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'])}"
                        ]
                        if "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" in runtime_env
                        else []
                    ),
                    f"export PATH={shell_quote(str(ns_python.parent))}:$PATH",
                    " ".join(shell_quote(arg) for arg in training_command),
                ]
            ),
        )
        os.chmod(train_step_root / "train_command.sh", 0o755)
        if not skip_train:
            log_pipeline_progress(pipeline_name, manifest["scene_id"], f"2/3 train ({train_profile}, {safe_settings['max_num_iterations']} iters)")
            subprocess.run(training_command, check=True, cwd=project_root, env=runtime_env)
        elif not any(train_output_root.rglob("config.yml")):
            extra_lines = dry_run_extra_lines or []
            write_text(
                reports_root / "dry_run_validation.md",
                "\n".join(
                    [
                        f"# {project_name} Dry-Run Validation - {manifest['scene_id']}",
                        "",
                        "- status: ready-for-smoke",
                        f"- train_profile: {train_profile}",
                        f"- safe_profile: {safe_profile}",
                        f"- max_num_iterations: {max_num_iterations}",
                        f"- dataset_mode: {export_info['dataset_mode']}",
                        f"- train_command: {' '.join(shell_quote(arg) for arg in training_command)}",
                        *extra_lines,
                    ]
                ),
            )
            log_pipeline_progress(pipeline_name, manifest["scene_id"], "skip-train dry-run validated")
            continue

        config_path = find_single_file(train_output_root, "config.yml")
        ensure_config_dataset_path(config_path, export_root)
        log_pipeline_progress(pipeline_name, manifest["scene_id"], "3/3 render-eval")
        render_command = [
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
            ]
        if production_all_images:
            render_command.append("--production-all-images")
        subprocess.run(
            render_command,
            check=True,
            cwd=project_root,
            env=runtime_env,
        )
        write_experiment_cards(
            manifest_path=manifest_path,
            exp_root=reports_root,
            render_metrics=read_json(validation_root / "render_metrics.json"),
            config_path=config_path,
            export_info=export_info,
            max_num_iterations=max_num_iterations,
            ns_python=ns_python,
            safe_profile=safe_profile,
            safe_settings=safe_settings,
            prepare_report_path=prepare_root / "prepare_report.json",
            pipeline_name=pipeline_name,
            project_name=project_name,
            train_profile=train_profile,
            output_tag=output_tag,
            comparison_ref=comparison_ref,
            project_root=project_root,
        )
        log_pipeline_progress(pipeline_name, manifest["scene_id"], "done")


def log_pipeline_progress(pipeline_name: str, scene_id: str, message: str) -> None:
    print(f"[{pipeline_name}][{scene_id}] {message}", file=sys.stderr, flush=True)


def build_ns_train_command(
    ns_train: Path,
    export_root: Path,
    train_output_root: Path,
    scene_id: str,
    project_name: str,
    safe_settings: dict[str, int | str],
    extra_train_args: list[str] | None,
    use_masks: bool,
    use_absgrad: bool = True,
    method_name: str = "splatfacto",
    load_checkpoint: Path | None = None,
) -> list[str]:
    command = [
        str(ns_train),
        method_name,
        "--output-dir",
        str(train_output_root),
        "--experiment-name",
        scene_id,
        "--project-name",
        project_name,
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
        "True" if use_absgrad else "False",
        "--pipeline.model.random-init",
        "False",
        "--pipeline.model.background-color",
        "black",
    ]
    if load_checkpoint is not None:
        command.extend(["--load-checkpoint", str(load_checkpoint)])
    if extra_train_args:
        command.extend(extra_train_args)
    command.extend(
        [
            "colmap",
            "--data",
            str(export_root),
            "--images-path",
            "images",
        ]
    )
    if use_masks:
        command.extend(["--masks-path", "masks"])
    command.extend(
        [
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
    )
    return command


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
    pipeline_name: str,
    project_name: str,
    train_profile: str,
    output_tag: str,
    comparison_ref: dict | None,
    project_root: Path,
) -> None:
    manifest = read_json(manifest_path)
    scene_dir = manifest_path.parent
    real_metrics = render_metrics["metrics"]
    heldout_metrics = resolve_heldout_metrics(real_metrics)
    heldout_masked_metrics = real_metrics.get("heldout_masked")
    target_metrics = real_metrics.get("target", {})
    stage_key = "stage_e_real" if pipeline_name == "phase1_real" else f"{pipeline_name}_result"
    manifest.setdefault("artifacts", {})[stage_key] = {
        "backend": "nerfstudio-splatfacto",
        "config_path": relpath(config_path, scene_dir),
        "export_root": relpath(Path(export_info["export_root"]), scene_dir),
        "train_psnr": real_metrics["train"]["psnr"],
        "heldout_psnr": heldout_metrics["psnr"],
        "target_psnr": target_metrics.get("psnr"),
        "profile": train_profile,
        "output_tag": output_tag,
    }
    write_json(manifest_path, manifest)
    write_text(
        exp_root / "splatfacto_experiment_card.md",
        "\n".join(
            [
                f"# {project_name} Experiment - {manifest['scene_id']}",
                "",
                "- backbone: nerfstudio splatfacto + gsplat",
                f"- pipeline: {pipeline_name}",
                f"- profile: {train_profile}",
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
                f"- heldout_full_frame_psnr: {heldout_metrics['psnr']:.3f}",
                f"- heldout_full_frame_ssim: {heldout_metrics['ssim']:.4f}",
                f"- heldout_full_frame_lpips: {heldout_metrics['lpips']:.4f}" if "lpips" in heldout_metrics else "- heldout_full_frame_lpips: n/a (install lpips package)",
                f"- heldout_full_frame_lpips_proxy: {heldout_metrics['lpips_proxy']:.4f}",
                f"- heldout_masked_psnr: {heldout_masked_metrics['psnr']:.3f}" if heldout_masked_metrics else "- heldout_masked_psnr: n/a",
                f"- heldout_masked_ssim: {heldout_masked_metrics['ssim']:.4f}" if heldout_masked_metrics else "- heldout_masked_ssim: n/a",
                f"- target_psnr: {target_metrics['psnr']:.3f}" if "psnr" in target_metrics else "- target_psnr: n/a (no target ground truth)",
            ]
        ),
    )
    if pipeline_name == "phase1_real":
        mini_metrics = manifest.get("artifacts", {}).get("stage_e", {})
        write_text(
            exp_root / "splatfacto_vs_mini_gaussian_cpu.md",
            "\n".join(
                [
                    f"# Mini vs Real 3DGS - {manifest['scene_id']}",
                    "",
                    "| backend | train_psnr | heldout_psnr | notes |",
                    "|---|---:|---:|---|",
                    f"| mini_gaussian_cpu | {mini_metrics.get('train_psnr', float('nan')):.3f} | {mini_metrics.get('heldout_psnr', float('nan')):.3f} | scaffold/debug fallback |",
                    f"| nerfstudio-splatfacto | {real_metrics['train']['psnr']:.3f} | {heldout_metrics['psnr']:.3f} | real 3DGS baseline |",
                ]
            ),
        )
    if comparison_ref:
        try:
            baseline_metrics = load_render_metrics(
                project_root=project_root,
                scene_id=manifest["scene_id"],
                pipeline_name=comparison_ref["pipeline_name"],
                output_tag=comparison_ref["output_tag"],
            )
        except FileNotFoundError:
            write_text(
                exp_root / comparison_ref["report_name"],
                "\n".join(
                    [
                        f"# {comparison_ref['label']} - {manifest['scene_id']}",
                        "",
                        "- comparison skipped: missing baseline render_metrics.json",
                        f"- baseline_pipeline: {comparison_ref['pipeline_name']}",
                        f"- baseline_output_tag: {comparison_ref['output_tag']}",
                    ]
                ),
            )
        else:
            write_text(
                exp_root / comparison_ref["report_name"],
                build_comparison_report(
                    scene_id=manifest["scene_id"],
                    label=comparison_ref["label"],
                    baseline_metrics=baseline_metrics,
                    current_metrics=real_metrics,
                ),
            )


def load_render_metrics(project_root: Path, scene_id: str, pipeline_name: str, output_tag: str) -> dict:
    path = pipeline_root(project_root, scene_id, pipeline_name, output_tag) / "03_render_eval" / "validation" / "render_metrics.json"
    return read_json(path)["metrics"]


def resolve_heldout_metrics(metrics: dict) -> dict:
    return metrics.get("heldout_full_frame") or metrics["heldout"]


def build_comparison_report(scene_id: str, label: str, baseline_metrics: dict, current_metrics: dict) -> str:
    def row(split: str) -> str:
        baseline = resolve_heldout_metrics(baseline_metrics) if split == "heldout" else baseline_metrics[split]
        current = resolve_heldout_metrics(current_metrics) if split == "heldout" else current_metrics[split]
        if "psnr" not in baseline or "psnr" not in current:
            return f"| {split} | n/a | n/a | n/a | n/a |"
        return (
            f"| {split} | {baseline['psnr']:.3f} | {current['psnr']:.3f} | "
            f"{current['psnr'] - baseline['psnr']:+.3f} | "
            f"{current['ssim'] - baseline['ssim']:+.4f} |"
        )

    return "\n".join(
        [
            f"# {label} - {scene_id}",
            "",
            "| split | baseline_psnr | current_psnr | delta_psnr | delta_ssim |",
            "|---|---:|---:|---:|---:|",
            row("train"),
            row("heldout"),
            row("target"),
        ]
    )


def find_single_file(root: Path, name: str) -> Path:
    matches = list(root.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches[0]


def ensure_config_dataset_path(config_path: Path, export_root: Path) -> None:
    configured_root = read_config_dataset_path(config_path)
    if configured_root is None or configured_root.exists() or not export_root.exists():
        return
    if configured_root.is_symlink():
        configured_root.unlink()
    configured_root.parent.mkdir(parents=True, exist_ok=True)
    # ponytail: old probe configs may point at a deleted export; link them to the current export root.
    configured_root.symlink_to(export_root.resolve(), target_is_directory=True)


def read_config_dataset_path(config_path: Path) -> Path | None:
    lines = config_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.strip() != "data: !!python/object/apply:pathlib.PosixPath":
            continue
        parts: list[str] = []
        for part_line in lines[index + 1 :]:
            if not part_line.startswith("      - "):
                break
            parts.append(part_line.removeprefix("      - "))
        if parts:
            return Path(*parts)
    return None
