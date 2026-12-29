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

    def test_list_local_models_guards_malformed_shapes(self):
        for payload in ({"models": None}, [], {"models": ["bad-item", {"name": 123}, {"name": "   "}]}):
            with mock.patch.object(ocr_engine.ollama, "list", return_value=payload):
                self.assertEqual(ocr_engine.list_local_models(), [])

    def test_list_local_models_falls_back_when_model_key_is_blank_or_invalid(self):
        payload = {
            "models": [
                {"model": "   ", "name": "gemma3:4b"},
                {"model": 123, "name": " llama3.2-vision "},
                {"model": "qwen2.5vl:7b"},
            ]
        }
        with mock.patch.object(ocr_engine.ollama, "list", return_value=payload):
            self.assertEqual(
                ocr_engine.list_local_models(),
                ["gemma3:4b", "llama3.2-vision", "qwen2.5vl:7b"],
            )

    def test_extract_text_raises_runtime_error_on_malformed_payload(self):
        img = Image.new("RGB", (2, 2), (255, 255, 255))
        for payload in ({"message": "bad"}, [], {"message": {"content": ["not-a-str"]}}):
            with mock.patch.object(ocr_engine.ollama, "chat", return_value=payload):
                with self.assertRaises(RuntimeError):
                    ocr_engine.extract_text(img)

    def test_extract_text_rejects_blank_model(self):
        img = Image.new("RGB", (2, 2), (255, 255, 255))
        with self.assertRaises(ValueError):
            ocr_engine.extract_text(img, model="   ")

    def test_pa_alpha_image_flattens_onto_white_and_blank_prompt_uses_default(self):
        pa_img = Image.new("PA", (2, 2), (0, 0))
        out = Image.open(io.BytesIO(ocr_engine._image_to_png_bytes(pa_img)))
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

        img = Image.new("RGB", (2, 2), (255, 255, 255))
        with mock.patch.object(
            ocr_engine.ollama, "chat", return_value={"message": {"content": "ok"}}
        ) as chat_mock:
            ocr_engine.extract_text(img, prompt="   ")
        sent_prompt = chat_mock.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(sent_prompt, ocr_engine.STRUCTURED_PROMPT)

    def test_trns_transparency_on_l_and_rgb_png_flattens_onto_white(self):
        for mode, color, trns in (("L", 0, 0), ("RGB", (0, 0, 0), (0, 0, 0))):
            raw = io.BytesIO()
            Image.new(mode, (2, 2), color).save(raw, format="PNG", transparency=trns)
            raw.seek(0)
            loaded = Image.open(raw)
            out = Image.open(io.BytesIO(ocr_engine._image_to_png_bytes(loaded)))
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_exif_rotated_jpeg_is_transposed_before_png_export(self):
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees CW
        raw = io.BytesIO()
        Image.new("RGB", (4, 2), (255, 0, 0)).save(raw, format="JPEG", exif=exif)
        raw.seek(0)
        out = Image.open(io.BytesIO(ocr_engine._image_to_png_bytes(Image.open(raw))))
        self.assertEqual(out.size, (2, 4))


if __name__ == "__main__":
    unittest.main()
