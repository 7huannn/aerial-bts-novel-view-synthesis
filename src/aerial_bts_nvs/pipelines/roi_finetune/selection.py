from __future__ import annotations

from typing import Any

from ..hybrid_selector.pose_features import compute_view_pose_features, score_heldout_hardness, similarity_score


def select_stageb_train_frames(
    manifest: dict[str, Any],
    *,
    hard_heldout_count: int = 8,
    per_anchor_top_k: int = 2,
    min_selected_frames: int = 24,
    max_selected_frames: int = 48,
) -> dict[str, Any]:
    train_frames = [frame for frame in manifest.get("frames", []) if frame.get("split") == "train"]
    heldout_frames = [frame for frame in manifest.get("frames", []) if frame.get("split") == "heldout"]
    target_views = manifest.get("target_views", [])
    if not train_frames:
        raise ValueError("manifest has no train frames")
    if not target_views:
        raise ValueError("manifest has no target views")
    if min_selected_frames > max_selected_frames:
        raise ValueError("min_selected_frames must be <= max_selected_frames")

    hard_heldout = sorted(heldout_frames, key=lambda frame: score_heldout_hardness(frame, target_views))[:hard_heldout_count]
    anchors: list[tuple[str, dict[str, Any]]] = [("target", target) for target in target_views]
    anchors.extend(("heldout_hard", frame) for frame in hard_heldout)

    selected: dict[str, dict[str, Any]] = {}
    per_anchor = []
    for anchor_type, anchor in anchors:
        ranked = sorted(
            (
                {
                    "frame_id": frame["frame_id"],
                    "score": similarity_score(frame, anchor),
                }
                for frame in train_frames
            ),
            key=lambda item: (item["score"], item["frame_id"]),
        )
        top_ranked = ranked[:per_anchor_top_k]
        per_anchor.append(
            {
                "anchor_type": anchor_type,
                "anchor_id": anchor["frame_id"],
                "top_matches": top_ranked,
            }
        )
        for rank, item in enumerate(top_ranked, start=1):
            entry = selected.setdefault(
                item["frame_id"],
                {
                    "frame_id": item["frame_id"],
                    "best_score": item["score"],
                    "anchor_hits": 0,
                    "best_rank": rank,
                },
            )
            entry["best_score"] = min(entry["best_score"], item["score"])
            entry["best_rank"] = min(entry["best_rank"], rank)
            entry["anchor_hits"] += 1

    aggregate_ranked = sorted(
        (
            {
                "frame_id": frame["frame_id"],
                "aggregate_score": min(similarity_score(frame, anchor) for _, anchor in anchors),
            }
            for frame in train_frames
        ),
        key=lambda item: (item["aggregate_score"], item["frame_id"]),
    )
    for item in aggregate_ranked:
        if len(selected) >= min_selected_frames:
            break
        selected.setdefault(
            item["frame_id"],
            {
                "frame_id": item["frame_id"],
                "best_score": item["aggregate_score"],
                "anchor_hits": 0,
                "best_rank": per_anchor_top_k + 1,
            },
        )

    ordered = sorted(
        selected.values(),
        key=lambda item: (-item["anchor_hits"], item["best_score"], item["best_rank"], item["frame_id"]),
    )[:max_selected_frames]
    selected_ids = [item["frame_id"] for item in ordered]
    feature_samples = [compute_view_pose_features(train_frames, target) for target in target_views[: min(5, len(target_views))]]
    return {
        "scene_id": manifest.get("scene_id"),
        "train_frame_count": len(train_frames),
        "heldout_frame_count": len(heldout_frames),
        "target_view_count": len(target_views),
        "hard_heldout_ids": [frame["frame_id"] for frame in hard_heldout],
        "selected_frame_ids": selected_ids,
        "selected_count": len(selected_ids),
        "selection_details": ordered,
        "per_anchor": per_anchor,
        "target_feature_samples": feature_samples,
    }
