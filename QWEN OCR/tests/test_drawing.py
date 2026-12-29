import importlib.util
import sys
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from PIL import Image

QWEN_DIR = Path(__file__).resolve().parent.parent


@dataclass
class _TextBox:
    bbox: tuple[int, int, int, int]
    text: str


def _load_drawing():
    fake_inf = types.ModuleType("inference")
    fake_inf.TextBox = _TextBox
    with mock.patch.dict(sys.modules, {"inference": fake_inf}):
        spec = importlib.util.spec_from_file_location("qwen_drawing_test", QWEN_DIR / "drawing.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


class QwenDrawingTests(unittest.TestCase):
    def test_draw_boxes_flattens_alpha_onto_white_and_handles_inverted_bbox(self):
        mod = _load_drawing()
        img = Image.new("RGBA", (60, 60), (0, 0, 0, 0))
        out = mod.draw_boxes(img, [_TextBox((40, 50, 10, 20), "hello")])
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
