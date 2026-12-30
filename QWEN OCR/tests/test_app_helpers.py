import ast
import unittest
from pathlib import Path

from PIL import Image, ImageOps

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_rgb_helper():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"), filename=str(APP_PATH))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_to_rgb_white_bg")
    mod = ast.Module(body=[fn], type_ignores=[])
    ns = {"Image": Image, "ImageOps": ImageOps}
    exec(compile(mod, str(APP_PATH), "exec"), ns)
    return ns["_to_rgb_white_bg"]


class QwenAppHelperTests(unittest.TestCase):
    def test_alpha_modes_flatten_onto_white_background(self):
        to_rgb = _load_rgb_helper()
        for mode, color in (("RGBA", (0, 0, 0, 0)), ("LA", (0, 0)), ("PA", (0, 0))):
            with self.subTest(mode=mode):
                out = to_rgb(Image.new(mode, (2, 2), color))
                self.assertEqual(out.mode, "RGB")
                self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_trns_transparency_on_l_and_rgb_png_flattens_onto_white(self):
        import io

        to_rgb = _load_rgb_helper()
        for mode, color, trns in (("L", 0, 0), ("RGB", (0, 0, 0), (0, 0, 0))):
            raw = io.BytesIO()
            Image.new(mode, (2, 2), color).save(raw, format="PNG", transparency=trns)
            raw.seek(0)
            out = to_rgb(Image.open(raw))
            self.assertEqual(out.mode, "RGB")
            self.assertEqual(out.getpixel((0, 0)), (255, 255, 255))

    def test_exif_orientation_is_transposed_before_rgb_conversion(self):
        import io

        to_rgb = _load_rgb_helper()
        img = Image.new("RGB", (4, 2), (10, 20, 30))
        exif = img.getexif()
        exif[274] = 6  # Rotate 90 CW
        raw = io.BytesIO()
        img.save(raw, format="JPEG", exif=exif)
        raw.seek(0)
        out = to_rgb(Image.open(raw))
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, (2, 4))

    def test_app_guards_image_open_and_warmup_model_load(self):
        src = APP_PATH.read_text(encoding="utf-8")
        self.assertIn("UnidentifiedImageError", src)
        self.assertGreaterEqual(src.count("Failed to load the model:"), 2)


if __name__ == "__main__":
    unittest.main()
