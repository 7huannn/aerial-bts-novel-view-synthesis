from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerial_bts_nvs.pipelines.hybrid_selector.runner import run_hybrid_compare


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hybrid compare on heldout-hard frames")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--base-output-tag", required=True)
    parser.add_argument("--candidate-output-tag", required=True)
    parser.add_argument("--roi-manifest-path", required=True)
    parser.add_argument("--heldout-limit", type=int, default=0)
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    roi_manifest_path = Path(args.roi_manifest_path)
    if not roi_manifest_path.is_absolute():
        roi_manifest_path = project_root / roi_manifest_path

    payload = run_hybrid_compare(
        project_root=project_root,
        scene_id=args.scene_id,
        base_output_tag=args.base_output_tag,
        candidate_output_tag=args.candidate_output_tag,
        roi_manifest_path=roi_manifest_path.resolve(),
        heldout_limit=args.heldout_limit or None,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
