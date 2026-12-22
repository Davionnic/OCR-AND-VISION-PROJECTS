import sys
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import latex_ocr


class LatexOcrTests(unittest.TestCase):
    def test_clean_latex_preserves_multiple_expressions_and_fences(self):
        self.assertEqual(latex_ocr.clean_latex("$$x^2 + y^2$$"), "x^2 + y^2")
        self.assertEqual(latex_ocr.clean_latex(r"\[a + b\]"), "a + b")
        self.assertEqual(latex_ocr.clean_latex("$x$ + $y$"), "$x$ + $y$")
        self.assertEqual(latex_ocr.clean_latex("$$a$$ + $$b$$"), "$$a$$ + $$b$$")
        two_blocks = "```latex\na=1\n```\nand\n```latex\nb=2\n```"
        self.assertEqual(latex_ocr.clean_latex(two_blocks), two_blocks)

    def test_image_to_latex_normalizes_backend_name(self):
        cfg = latex_ocr.Config(backend="  OLLAMA  ")
        with mock.patch.object(latex_ocr, "_read_image_b64", return_value="img"), \
             mock.patch.object(latex_ocr, "_ocr_with_ollama", return_value="$E=mc^2$") as fn:
            self.assertEqual(latex_ocr.image_to_latex("eq.png", cfg), "E=mc^2")
        fn.assert_called_once()

    def test_ollama_timeout_raises_runtime_error(self):
        cfg = latex_ocr.Config(timeout=5)
        with mock.patch.object(latex_ocr.requests, "post", side_effect=requests.exceptions.Timeout("slow")):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                latex_ocr._ocr_with_ollama("img", cfg)

    def test_config_reads_env_at_instantiation_time(self):
        env = {
            "LATEX_OCR_BACKEND": "openai",
            "OLLAMA_MODEL": "custom-model:7b",
            "LATEX_OCR_TIMEOUT": "",
        }
        with mock.patch.dict("os.environ", env, clear=False):
            cfg = latex_ocr.Config()
        self.assertEqual(cfg.backend, "openai")
        self.assertEqual(cfg.ollama_model, "custom-model:7b")
        self.assertEqual(cfg.timeout, 180)


if __name__ == "__main__":
    unittest.main()
