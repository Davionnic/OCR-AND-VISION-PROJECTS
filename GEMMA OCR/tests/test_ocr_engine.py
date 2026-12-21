import io
import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ocr_engine


class GemmaOcrEngineTests(unittest.TestCase):
    def test_transparent_image_flattens_onto_white(self):
        img = Image.new("RGBA", (2, 2), (0, 0, 0, 0))
        out = Image.open(io.BytesIO(ocr_engine._image_to_png_bytes(img)))
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_extract_text_handles_none_content(self):
        img = Image.new("RGB", (2, 2), (255, 255, 255))
        with mock.patch.object(ocr_engine.ollama, "chat", return_value={"message": {"content": None}}):
            result = ocr_engine.extract_text(img)
        self.assertEqual(result.text, "")


if __name__ == "__main__":
    unittest.main()
