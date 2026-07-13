from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, JpegImagePlugin

from aerial_bts_nvs.common.io import write_rgb


class CommonIoTest(unittest.TestCase):
    def test_write_rgb_uses_max_quality_444_for_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "target.JPG"
            write_rgb(path, np.zeros((8, 8, 3), dtype=np.uint8))
            with Image.open(path) as image:
                self.assertEqual(JpegImagePlugin.get_sampling(image), 0)
                self.assertTrue(all(value == 1 for table in image.quantization.values() for value in table))


if __name__ == "__main__":
    unittest.main()
