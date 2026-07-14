"""Save MVSGaussian predictions as native-size contest target images only."""

from pathlib import Path

import cv2
import imageio
import numpy as np

from lib.config import cfg


def _item(value, index):
    value = value[index]
    return value.item() if hasattr(value, "item") else value


class Evaluator:
    def __init__(self):
        self.count = 0
        Path(cfg.result_dir).mkdir(parents=True, exist_ok=True)

    def evaluate(self, output, batch):
        _, _, _, input_h, input_w = batch["src_inps"].shape
        level = cfg.mvsgs.cas_config.num - 1
        scale = cfg.mvsgs.cas_config.render_scale[level]
        height, width = int(input_h * scale), int(input_w * scale)
        predictions = output[f"rgb_level{level}"].reshape(-1, height, width, 3).detach().cpu().numpy()
        meta = batch["meta"]
        for index, prediction in enumerate(predictions):
            target_name = _item(meta["target_name"], index)
            native_height = int(_item(meta["target_height"], index))
            native_width = int(_item(meta["target_width"], index))
            prediction = cv2.resize(prediction, (native_width, native_height), interpolation=cv2.INTER_CUBIC)
            path = Path(cfg.result_dir) / str(target_name)
            path.parent.mkdir(parents=True, exist_ok=True)
            imageio.imwrite(path, (np.clip(prediction, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
            self.count += 1

    def summarize(self):
        print(f"Saved {self.count} target predictions to {cfg.result_dir}")

