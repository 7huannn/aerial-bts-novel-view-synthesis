from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval_roi_and_provenance import compare_runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--base-output-tag", required=True)
    parser.add_argument("--candidate-output-tag", required=True)
    parser.add_argument("--policy-path", default="optimize/policy.json")
    parser.add_argument("--roi-manifest-path", default="optimize/roi_manifest.json")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    policy_path = Path(args.policy_path)
    if not policy_path.is_absolute():
        policy_path = project_root / policy_path
    roi_manifest_path = Path(args.roi_manifest_path)
    if not roi_manifest_path.is_absolute():
        roi_manifest_path = project_root / roi_manifest_path
    payload = compare_runs(
        project_root=project_root,
        scene_id=args.scene_id,
        pipeline_name="phase2_real",
        output_tag_a=args.base_output_tag,
        output_tag_b=args.candidate_output_tag,
        policy_path=policy_path.resolve(),
        roi_manifest_path=roi_manifest_path.resolve(),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
