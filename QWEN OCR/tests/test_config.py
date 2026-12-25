import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

QWEN_DIR = Path(__file__).resolve().parent.parent


def _load_config(env):
    with mock.patch.dict(os.environ, env, clear=True):
        spec = importlib.util.spec_from_file_location("qwen_cfg_test", QWEN_DIR / "config.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def _load_model_loader():
    cfg = _load_config({})
    with mock.patch.dict(sys.modules, {"config": cfg}):
        spec = importlib.util.spec_from_file_location("qwen_loader_test", QWEN_DIR / "model_loader.py")
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"qwen_loader_test": mod}):
            spec.loader.exec_module(mod)
    return mod


class QwenConfigAndDtypeTests(unittest.TestCase):
    def test_blank_env_vars_fall_back_to_defaults(self):
        cfg = _load_config(
            {
                "QWEN_OCR_MODEL_ID": "   ",
                "QWEN_OCR_DTYPE": " ",
                "QWEN_OCR_MIN_PIXELS": "   ",
                "QWEN_OCR_MAX_PIXELS": "",
                "QWEN_OCR_MAX_NEW_TOKENS": "  ",
            }
        )
        self.assertEqual(cfg.MODEL_ID, "Qwen/Qwen2.5-VL-7B-Instruct")
        self.assertEqual(cfg.TORCH_DTYPE, "auto")
        self.assertEqual(cfg.MIN_PIXELS, 256 * 28 * 28)
        self.assertEqual(cfg.MAX_PIXELS, 1280 * 28 * 28)
        self.assertEqual(cfg.MAX_NEW_TOKENS, 2048)

    def test_rejects_non_positive_and_inverted_pixel_bounds(self):
        for bad in ("0", "-10"):
            with self.assertRaises(ValueError):
                _load_config({"QWEN_OCR_MIN_PIXELS": bad})
            with self.assertRaises(ValueError):
                _load_config({"QWEN_OCR_MAX_NEW_TOKENS": bad})
        with self.assertRaises(ValueError):
            _load_config({"QWEN_OCR_MIN_PIXELS": "5000", "QWEN_OCR_MAX_PIXELS": "4000"})

    def test_resolve_dtype_normalizes_and_validates_type(self):
        loader = _load_model_loader()

        class FakeDtype:
            pass

        fp16 = FakeDtype()
        fake_torch = types.SimpleNamespace(dtype=FakeDtype, float16=fp16, tensor=lambda x: x)
        self.assertEqual(loader._resolve_dtype(fake_torch, "  AUTO  "), "auto")
        self.assertEqual(loader._resolve_dtype(fake_torch, "   "), "auto")
        self.assertIs(loader._resolve_dtype(fake_torch, " float16 "), fp16)
        with self.assertRaises(ValueError):
            loader._resolve_dtype(fake_torch, "tensor")
        with self.assertRaises(ValueError):
            loader._resolve_dtype(fake_torch, "bogus_dtype")


if __name__ == "__main__":
    unittest.main()
