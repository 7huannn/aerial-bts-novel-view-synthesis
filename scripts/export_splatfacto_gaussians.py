from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Splatfacto Gaussian centers as an RPBG point cloud")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--bounds-cloud", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-opacity", type=float, default=0.1)
    parser.add_argument("--bounds-margin", type=float, default=0.05)
    args = parser.parse_args()
    state = torch.load(Path(args.checkpoint).resolve(), map_location="cpu", weights_only=False)["pipeline"]
    means = state["_model.gauss_params.means"].numpy()
    opacity = torch.sigmoid(state["_model.gauss_params.opacities"][:, 0]).numpy()
    rgb = np.clip(state["_model.gauss_params.features_dc"].numpy() * 0.28209479177387814 + 0.5, 0, 1)
    bounds_vertex = PlyData.read(Path(args.bounds_cloud).resolve())["vertex"]
    bounds_xyz = np.column_stack((bounds_vertex["x"], bounds_vertex["y"], bounds_vertex["z"]))
    lower, upper = bounds_xyz.min(axis=0), bounds_xyz.max(axis=0)
    margin = (upper - lower) * args.bounds_margin
    keep = (opacity >= args.min_opacity) & np.all((means >= lower - margin) & (means <= upper + margin), axis=1)
    means, rgb = means[keep], (rgb[keep] * 255).astype(np.uint8)
    vertex = np.empty(len(means), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = means.T
    vertex["red"], vertex["green"], vertex["blue"] = rgb.T
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertex, "vertex")], text=False).write(output)
    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "source_gaussian_count": int(len(keep)),
        "exported_point_count": int(keep.sum()),
        "min_opacity": args.min_opacity,
        "bounds_margin": args.bounds_margin,
        "output": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
