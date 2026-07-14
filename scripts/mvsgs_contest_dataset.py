"""MVSGaussian adapter for the legal HCM0031 public manifest.

The upstream dataset assumes target cameras are also source images.  This
adapter keeps source images and target poses separate and never reads target
pixels; target tensors exist only to build rays and satisfy the upstream API.
"""

from pathlib import Path

import cv2
import imageio
import numpy as np

from lib.config import cfg
from lib.datasets.colmap.mvsgs import Dataset as UpstreamDataset


class Dataset(UpstreamDataset):
    def build_metas(self):
        manifest_path = Path(self.data_root) / "manifest.json"
        manifest = __import__("json").loads(manifest_path.read_text())
        scene = manifest["scene_id"]
        if self.scenes and scene not in self.scenes:
            raise ValueError(f"requested scene {self.scenes!r}, manifest is {scene!r}")

        sources = manifest["frames"]
        targets = manifest["target_views"]
        source_poses = [np.asarray(row["pose_c2w"], dtype=np.float32) for row in sources]
        target_poses = [np.asarray(row["pose_c2w"], dtype=np.float32) for row in targets]
        source_ixts = [self._intrinsics(row["intrinsics"]) for row in sources]
        target_ixts = [self._intrinsics(row["intrinsics"]) for row in targets]
        source_paths = [str((Path(self.data_root) / row["image_path"]).resolve()) for row in sources]

        all_poses = np.stack(source_poses + target_poses).astype(np.float32)
        all_ixts = np.stack(source_ixts + target_ixts).astype(np.float32)
        self.scene_infos = {
            scene: {
                "scene_name": scene,
                "source_count": len(sources),
                "target_views": targets,
                "image_names": source_paths,
                "c2ws": all_poses,
                "ixts": all_ixts,
                "depth_ranges": np.tile(np.asarray([[0.1, 100.0]], dtype=np.float32), (len(all_poses), 1)),
            }
        }
        self.metas = []
        source_centers = all_poses[: len(sources), :3, 3]
        for target_offset, target_pose in enumerate(target_poses):
            distances = np.linalg.norm(source_centers - target_pose[:3, 3], axis=1)
            src_views = np.argsort(distances)[: int(cfg.mvsgs.test_input_views)].tolist()
            self.metas.append((scene, len(sources) + target_offset, src_views))

    @staticmethod
    def _intrinsics(values):
        matrix = np.eye(3, dtype=np.float32)
        matrix[0, 0] = values["fx"]
        matrix[1, 1] = values["fy"]
        matrix[0, 2] = values["cx"]
        matrix[1, 2] = values["cy"]
        return matrix

    def __getitem__(self, index_meta):
        ret = super().__getitem__(index_meta)
        index = index_meta[0]
        scene, target_index, _ = self.metas[index]
        target = self.scene_infos[scene]["target_views"][target_index - self.scene_infos[scene]["source_count"]]
        ret["meta"].update(
            target_name=target["image_name"],
            target_height=int(target["intrinsics"]["height"]),
            target_width=int(target["intrinsics"]["width"]),
        )
        return ret

    def read_image(self, scene, view_idx):
        image = np.asarray(imageio.imread(scene["image_names"][view_idx]))
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=2)
        image = image[..., :3]
        original_size = image.shape[:2][::-1]
        image = cv2.resize(image, self.input_h_w[::-1], interpolation=cv2.INTER_AREA)
        return image.astype(np.float32), original_size

    def read_tar(self, scene, view_idx):
        target_offset = view_idx - scene["source_count"]
        target = scene["target_views"][target_offset]
        original_size = (int(target["intrinsics"]["width"]), int(target["intrinsics"]["height"]))
        ixt, ext, _ = self.read_cam(scene, view_idx, original_size)
        height, width = self.input_h_w
        image = np.zeros((height, width, 3), dtype=np.float32)
        mask = np.ones((height, width), dtype=np.uint8)
        return image, mask, ext, ixt

