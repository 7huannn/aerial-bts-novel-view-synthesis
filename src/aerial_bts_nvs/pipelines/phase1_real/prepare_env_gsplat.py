from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ...common.io import write_json, write_text
from ...common.layout import pipeline_env_root

GSPLAT_PROBE_CODE = """
import json
import torch
from gsplat.cuda._wrapper import _make_lazy_cuda_obj
camera_model = _make_lazy_cuda_obj("CameraModelType.PINHOLE")
print(json.dumps({
    "cuda_available": bool(torch.cuda.is_available()),
    "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "camera_model": str(camera_model),
}))
""".strip()


def prepare_phase1_real_env(
    project_root: Path,
    ns_python: Path,
    output_tag: str,
    safe_profile: str,
    max_jobs: int | None,
    pipeline_name: str = "phase1_real",
) -> None:
    if not ns_python.exists():
        raise FileNotFoundError(f"Nerfstudio python not found: {ns_python}")
    safe_settings = get_safe_profile_settings(safe_profile, max_num_iterations=0, max_jobs=max_jobs)
    runtime_env = build_nerfstudio_env(ns_python, project_root, safe_settings["max_jobs"])
    prepare_root = pipeline_env_root(project_root, pipeline_name, output_tag)
    report = {"safe_profile": safe_profile, "max_jobs": safe_settings["max_jobs"], "ns_python": str(ns_python), "status": "started"}
    write_json(prepare_root / "prepare_report.json", report)
    probe = run_gsplat_probe(ns_python, runtime_env)
    if probe.returncode != 0:
        report["probe_first"] = summarize_probe(probe)
        report["manual_link_attempted"] = True
        report["manual_link"] = try_fix_gsplat_manual_link(ns_python, runtime_env)
        probe = run_gsplat_probe(ns_python, runtime_env)
    else:
        report["probe_first"] = summarize_probe(probe)
        report["manual_link_attempted"] = False
        report["manual_link"] = {"applied": False, "reason": "probe passed"}
    report["probe_final"] = summarize_probe(probe)
    report["status"] = "ready" if probe.returncode == 0 else "failed"
    write_json(prepare_root / "prepare_report.json", report)
    write_text(
        prepare_root / "prepare_command.sh",
        "\n".join(
            [
                "#!/usr/bin/env bash",
                f"export CUDA_HOME={shell_quote(runtime_env['CUDA_HOME'])}",
                f"export MAX_JOBS={shell_quote(runtime_env['MAX_JOBS'])}",
                f"export PATH={shell_quote(str(ns_python.parent))}:$PATH",
                f"{shell_quote(str(ns_python))} -c {shell_quote(GSPLAT_PROBE_CODE)}",
            ]
        ),
    )
    if probe.returncode != 0:
        raise RuntimeError(f"gsplat prepare failed. See {prepare_root / 'prepare_report.json'}")


def get_safe_profile_settings(safe_profile: str, max_num_iterations: int, max_jobs: int | None) -> dict[str, int | str]:
    if safe_profile == "4060-laptop":
        effective_max_jobs = max_jobs if max_jobs is not None else 1
    elif safe_profile == "a5000-24gb":
        effective_max_jobs = max_jobs if max_jobs is not None else 4
    else:
        raise ValueError(f"Unsupported safe profile: {safe_profile}")
    eval_off = max_num_iterations + 1 if max_num_iterations > 0 else 1000000
    save_every = max(25, min(100, max_num_iterations)) if max_num_iterations > 0 else 100
    return {
        "name": safe_profile,
        "max_num_iterations": max_num_iterations,
        "max_jobs": effective_max_jobs,
        "steps_per_save": save_every,
        "steps_per_eval_image": eval_off,
        "steps_per_eval_all_images": eval_off,
    }


def build_nerfstudio_env(ns_python: Path, project_root: Path, max_jobs: int) -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = resolve_cuda_home(ns_python)
    env["PATH"] = str(ns_python.parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(project_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["MAX_JOBS"] = str(max_jobs)
    env["CUDA_HOME"] = str(cuda_home)
    env["BTS_NERFSTUDIO_PYTHON"] = str(ns_python)
    return env


def run_gsplat_probe(ns_python: Path, runtime_env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(ns_python), "-c", GSPLAT_PROBE_CODE], env=runtime_env, text=True, capture_output=True, timeout=1800, check=False)


def summarize_probe(probe: subprocess.CompletedProcess[str]) -> dict:
    return {"returncode": probe.returncode, "stdout": probe.stdout.strip()[-4000:], "stderr": probe.stderr.strip()[-4000:]}


def try_fix_gsplat_manual_link(ns_python: Path, runtime_env: dict[str, str]) -> dict:
    build_dir = Path(query_python_value(ns_python, runtime_env, "from torch.utils.cpp_extension import _get_build_directory; print(_get_build_directory('gsplat_cuda', verbose=False))"))
    site_packages = Path(query_python_value(ns_python, runtime_env, "import site; print(next(path for path in site.getsitepackages() if 'site-packages' in path))"))
    py_tag = query_python_value(ns_python, runtime_env, "import sys; print(f'python{sys.version_info.major}.{sys.version_info.minor}')")
    if not (build_dir / "build.ninja").exists():
        return {"applied": False, "reason": f"missing build.ninja under {build_dir}"}
    object_files = sorted(build_dir.glob("*.cuda.o"))
    if len(object_files) < 24:
        return {"applied": False, "reason": f"only {len(object_files)} cuda objects present"}
    cuda_home = resolve_cuda_home(ns_python)
    csrc_root = site_packages / "gsplat" / "cuda" / "csrc"
    ext_cpp = csrc_root / "ext.cpp"
    if not ext_cpp.exists():
        return {"applied": False, "reason": f"missing {ext_cpp}"}
    tmp_dir = Path(tempfile.mkdtemp(prefix="gsplat-link-"))
    ext_obj = tmp_dir / "ext.o"
    ext_dep = tmp_dir / "ext.o.d"
    so_path = tmp_dir / "gsplat_cuda.so"
    subprocess.run(
        [
            "c++",
            "-MMD",
            "-MF",
            str(ext_dep),
            "-DTORCH_EXTENSION_NAME=gsplat_cuda",
            "-DTORCH_API_INCLUDE_EXTENSION_H",
            "-I" + str(csrc_root),
            "-I" + str(csrc_root / "third_party" / "glm"),
            "-isystem",
            str(site_packages / "torch" / "include"),
            "-isystem",
            str(site_packages / "torch" / "include" / "torch" / "csrc" / "api" / "include"),
            "-isystem",
            str(cuda_home / "include"),
            "-isystem",
            str(env_root / "include" / py_tag),
            "-isystem",
            str(cuda_home / "targets" / "x86_64-linux" / "include"),
            "-isystem",
            str(cuda_home / "targets" / "x86_64-linux" / "include" / "cccl"),
            "-fPIC",
            "-std=c++20",
            "-O3",
            "-c",
            str(ext_cpp),
            "-o",
            str(ext_obj),
        ],
        check=True,
        env=runtime_env,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            "c++",
            *[str(path) for path in object_files],
            str(ext_obj),
            "-shared",
            "-L" + str(site_packages / "torch" / "lib"),
            "-lc10",
            "-lc10_cuda",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch",
            "-ltorch_python",
            "-L" + str(cuda_home / "lib64"),
            "-lcudart",
            "-o",
            str(so_path),
        ],
        check=True,
        env=runtime_env,
        capture_output=True,
        text=True,
    )
    shutil.copy2(ext_obj, build_dir / "ext.o")
    shutil.copy2(so_path, build_dir / "gsplat_cuda.so")
    return {"applied": True, "build_dir": str(build_dir), "ext_object": str(build_dir / "ext.o"), "shared_object": str(build_dir / "gsplat_cuda.so")}


def query_python_value(ns_python: Path, runtime_env: dict[str, str], code: str) -> str:
    result = subprocess.run([str(ns_python), "-c", code], env=runtime_env, text=True, capture_output=True, check=True)
    return result.stdout.strip()


def resolve_cuda_home(ns_python: Path) -> Path:
    cuda_home = os.environ.get("CUDA_HOME")
    if cuda_home:
        return Path(cuda_home).resolve()
    for candidate in (Path("/usr/local/cuda"), Path("/usr/local/cuda-12.8")):
        if candidate.exists():
            return candidate
    return ns_python.parent.parent


def shell_quote(value: str) -> str:
    if not value or any(char in value for char in " \t\n'\""):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value
