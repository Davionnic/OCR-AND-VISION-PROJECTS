import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

QWEN_DIR = Path(__file__).resolve().parent.parent


def _load_inference():
    fake_cfg = types.SimpleNamespace(MAX_NEW_TOKENS=128, TEXT_SPOTTING_PROMPT="p")
    fake_ml = types.SimpleNamespace(LoadedModel=object)
    with mock.patch.dict(sys.modules, {"config": fake_cfg, "model_loader": fake_ml}):
        spec = importlib.util.spec_from_file_location("qwen_inference", QWEN_DIR / "inference.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


class QwenInferenceTests(unittest.TestCase):
    def test_extract_json_array_ignores_trailing_brackets(self):
        mod = _load_inference()
        raw = '[{"bbox_2d": [0, 0, 10, 10], "text_content": "Hi"}]\nNote: [x1, y1, x2, y2]'
        self.assertEqual(
            mod._extract_json_array(raw),
            [{"bbox_2d": [0, 0, 10, 10], "text_content": "Hi"}],
        )

    def test_text_spotting_rejects_bad_bboxes_and_keeps_zero_text(self):
        mod = _load_inference()
        payload = (
            '[{"bbox_2d": "1234", "text_content": "bad"}, '
            '{"bbox_2d": [0, 0, 10, 20], "text_content": 0}]'
        )
        img = Image.new("RGB", (100, 100))
        fake_inputs = {"image_grid_thw": [mock.Mock(tolist=lambda: [1, 10, 10])]}
        with mock.patch.object(mod, "_run", return_value=(payload, fake_inputs)):
            boxes, _ = mod.text_spotting(object(), img)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0].text, "0")

    def test_extract_json_array_skips_non_json_fence(self):
        mod = _load_inference()
        raw = '```text\nDetected regions:\n```\n```json\n[{"bbox_2d": [1, 2, 3, 4], "text": "ok"}]\n```'
        self.assertEqual(
            mod._extract_json_array(raw),
            [{"bbox_2d": [1, 2, 3, 4], "text": "ok"}],
        )

    def test_text_spotting_rejects_bool_and_degenerate_bboxes(self):
        mod = _load_inference()
        payload = (
            '[{"bbox_2d": [true, false, 10, 20], "text_content": "bool"}, '
            '{"bbox_2d": [200, 200, 300, 300], "text_content": "oob"}, '
            '{"bbox_2d": [10.1, 20.1, 10.9, 20.9], "text_content": "subpixel"}, '
            '{"bbox_2d": [1, 2, 10, 20], "text_content": "valid"}]'
        )
        img = Image.new("RGB", (100, 100))
        fake_inputs = {"image_grid_thw": [mock.Mock(tolist=lambda: [1, 10, 10])]}
        with mock.patch.object(mod, "_run", return_value=(payload, fake_inputs)):
            boxes, _ = mod.text_spotting(object(), img)
        self.assertEqual([b.text for b in boxes], ["valid"])

    def test_extract_json_array_skips_prose_array_before_boxes(self):
        mod = _load_inference()
        raw = 'Detected items [1]:\n[{"bbox_2d": [1, 2, 10, 20], "text_content": "ok"}]'
        self.assertEqual(
            mod._extract_json_array(raw),
            [{"bbox_2d": [1, 2, 10, 20], "text_content": "ok"}],
        )
        fenced = '```json\n[]\n```\n[{"bbox_2d": [1, 2, 10, 20], "text_content": "real"}]'
        self.assertEqual(
            mod._extract_json_array(fenced),
            [{"bbox_2d": [1, 2, 10, 20], "text_content": "real"}],
        )
        self.assertEqual(mod._extract_json_array("No detections: []"), [])
        prose_then_empty_fence = 'Detected items [1]:\n```json\n[]\n```'
        self.assertEqual(mod._extract_json_array(prose_then_empty_fence), [])


if __name__ == "__main__":
    unittest.main()
