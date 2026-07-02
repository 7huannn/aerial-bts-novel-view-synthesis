from __future__ import annotations

import cv2
import numpy as np


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def w2c_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation = qvec_to_rotmat(qvec)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rotation
    w2c[:3, 3] = tvec
    return np.linalg.inv(w2c)


def projection_matrix(camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    return (camera @ w2c[:3, :]).astype(np.float64)


def intrinsic_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def project_points(points: np.ndarray, camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    homo = np.concatenate([points.astype(np.float64), np.ones((len(points), 1), dtype=np.float64)], axis=1)
    cam = (w2c @ homo.T).T[:, :3]
    proj = (camera @ cam.T).T
    proj[:, 0] /= np.clip(proj[:, 2], 1e-8, None)
    proj[:, 1] /= np.clip(proj[:, 2], 1e-8, None)
    return proj


def reproject(points: np.ndarray, camera: np.ndarray, w2c: np.ndarray) -> np.ndarray:
    return project_points(points, camera, w2c)


def project_for_frame(points: np.ndarray, frame: dict) -> tuple[np.ndarray, np.ndarray]:
    intr = frame["intrinsics"]
    k = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float32))
    proj = project_points(points, k, w2c)
    return proj[:, :2], proj[:, 2]


def triangulate_frame_pair(
    frame_a: dict,
    frame_b: dict,
    image_a: np.ndarray,
    image_b: np.ndarray,
    mask_a: np.ndarray | None = None,
    mask_b: np.ndarray | None = None,
) -> dict:
    gray_a = cv2.cvtColor(image_a, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(2500)
    key_a, desc_a = orb.detectAndCompute(gray_a, mask_a)
    key_b, desc_b = orb.detectAndCompute(gray_b, mask_b)
    if desc_a is None or desc_b is None or len(key_a) < 8 or len(key_b) < 8:
        return {"points": np.empty((0, 3), dtype=np.float32), "errors": np.empty((0,), dtype=np.float32), "pixels_a": np.empty((0, 2), dtype=np.float32)}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(desc_a, desc_b), key=lambda item: item.distance)[:300]
    if len(matches) < 8:
        return {"points": np.empty((0, 3), dtype=np.float32), "errors": np.empty((0,), dtype=np.float32), "pixels_a": np.empty((0, 2), dtype=np.float32)}

    pts_a = np.float32([key_a[m.queryIdx].pt for m in matches])
    pts_b = np.float32([key_b[m.trainIdx].pt for m in matches])
    k_a = intrinsic_matrix(frame_a["intrinsics"]["fx"], frame_a["intrinsics"]["fy"], frame_a["intrinsics"]["cx"], frame_a["intrinsics"]["cy"])
    k_b = intrinsic_matrix(frame_b["intrinsics"]["fx"], frame_b["intrinsics"]["fy"], frame_b["intrinsics"]["cx"], frame_b["intrinsics"]["cy"])
    p_a = projection_matrix(k_a, np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64)))
    p_b = projection_matrix(k_b, np.linalg.inv(np.asarray(frame_b["pose_c2w"], dtype=np.float64)))
    homog = cv2.triangulatePoints(p_a, p_b, pts_a.T, pts_b.T).T
    points = homog[:, :3] / np.clip(homog[:, 3:], 1e-8, None)
    repro_a = reproject(points, k_a, np.linalg.inv(np.asarray(frame_a["pose_c2w"], dtype=np.float64)))
    repro_b = reproject(points, k_b, np.linalg.inv(np.asarray(frame_b["pose_c2w"], dtype=np.float64)))
    err_a = np.linalg.norm(repro_a[:, :2] - pts_a, axis=1)
    err_b = np.linalg.norm(repro_b[:, :2] - pts_b, axis=1)
    depth_ok = (repro_a[:, 2] > 0.0) & (repro_b[:, 2] > 0.0)
    error = 0.5 * (err_a + err_b)
    keep = depth_ok & np.isfinite(error) & (error < np.percentile(error, 85) if len(error) > 10 else True)
    if not np.any(keep):
        keep = depth_ok
    return {"points": points[keep].astype(np.float32), "errors": error[keep].astype(np.float32), "pixels_a": pts_a[keep].astype(np.float32)}


def filter_point_cloud(points: np.ndarray, colors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    center = np.median(points, axis=0)
    dist = np.linalg.norm(points - center, axis=1)
    cutoff = np.percentile(dist, 92)
    keep = dist <= cutoff
    return points[keep], colors[keep]


def sample_colors(image: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    xs = np.clip(np.round(pixels[:, 0]).astype(np.int32), 0, image.shape[1] - 1)
    ys = np.clip(np.round(pixels[:, 1]).astype(np.int32), 0, image.shape[0] - 1)
    return image[ys, xs]


def normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return vector / norm


def look_at_c2w(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = normalize(target - eye)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = normalize(np.cross(forward, world_up))
    down = normalize(np.cross(forward, right))
    rotation = np.column_stack([right, down, forward])
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, :3] = rotation
    c2w[:3, 3] = eye
    return c2w


def project_point_for_frame(point_xyz: np.ndarray, frame: dict) -> tuple[float, float] | None:
    intr = frame["intrinsics"]
    camera = intrinsic_matrix(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    w2c = np.linalg.inv(np.asarray(frame["pose_c2w"], dtype=np.float64))
    proj = (projection_matrix(camera, w2c) @ np.array([point_xyz[0], point_xyz[1], point_xyz[2], 1.0], dtype=np.float64)).reshape(3)
    if proj[2] <= 0:
        return None
    x = float(proj[0] / proj[2])
    y = float(proj[1] / proj[2])
    if x < 0 or y < 0 or x >= intr["width"] or y >= intr["height"]:
        return None
    return x, y


def rotmat_to_qvec(rotation: np.ndarray) -> np.ndarray:
    k = np.array(
        [
            [rotation[0, 0] - rotation[1, 1] - rotation[2, 2], 0.0, 0.0, 0.0],
            [rotation[1, 0] + rotation[0, 1], rotation[1, 1] - rotation[0, 0] - rotation[2, 2], 0.0, 0.0],
            [rotation[2, 0] + rotation[0, 2], rotation[2, 1] + rotation[1, 2], rotation[2, 2] - rotation[0, 0] - rotation[1, 1], 0.0],
            [rotation[1, 2] - rotation[2, 1], rotation[2, 0] - rotation[0, 2], rotation[0, 1] - rotation[1, 0], rotation[0, 0] + rotation[1, 1] + rotation[2, 2]],
        ],
        dtype=np.float64,
    ) / 3.0
    eigvals, eigvecs = np.linalg.eigh(k)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1.0
    return qvec
