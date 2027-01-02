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

    def test_extract_text_rejects_non_string_model_and_prompt(self):
        img = Image.new("RGB", (2, 2), (255, 255, 255))
        with self.assertRaises(ValueError):
            ocr_engine.extract_text(img, model=123)
        with self.assertRaises(ValueError):
            ocr_engine.extract_text(img, prompt=123)

    def test_app_clears_stale_result_on_upload_change_or_removal(self):
        import importlib.util
        import types

        def _png_bytes(color):
            buf = io.BytesIO()
            Image.new("RGB", (2, 2), color).save(buf, format="PNG")
            return buf.getvalue()

        class _Upload(io.BytesIO):
            def __init__(self, name, data):
                super().__init__(data)
                self.name = name

            def getvalue(self):
                return super().getvalue()

        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def header(self, *a, **k):
                return None

            def success(self, *a, **k):
                return None

            def error(self, *a, **k):
                return None

            def markdown(self, *a, **k):
                return None

            def selectbox(self, *a, **k):
                return "gemma3:4b"

            def text_area(self, *a, **k):
                return k.get("value", "")

            def divider(self, *a, **k):
                return None

            def caption(self, *a, **k):
                return None

        class _State(dict):
            def __getattr__(self, k):
                return self[k]

            def __setattr__(self, k, v):
                self[k] = v

        state = _State()
        downloads = []
        warnings = []
        st = types.ModuleType("streamlit")
        st.session_state = state
        st.set_page_config = lambda *a, **k: None
        st.title = lambda *a, **k: None
        st.caption = lambda *a, **k: None
        st.header = lambda *a, **k: None
        st.subheader = lambda *a, **k: None
        st.image = lambda *a, **k: None
        st.markdown = lambda *a, **k: None
        st.code = lambda *a, **k: None
        st.info = lambda *a, **k: None
        st.error = lambda *a, **k: None
        st.warning = lambda msg: warnings.append(msg)
        st.rerun = lambda: None
        st.download_button = lambda *a, **k: downloads.append(k.get("file_name"))
        st.divider = lambda *a, **k: None
        st.text_input = lambda *a, **k: k.get("value", "")
        st.text_area = lambda *a, **k: k.get("value", "")
        st.selectbox = lambda *a, **k: "gemma3:4b"
        st.columns = lambda spec, **k: [_Ctx() for _ in (range(spec) if isinstance(spec, int) else spec)]
        st.tabs = lambda labels: [_Ctx() for _ in labels]
        st.sidebar = _Ctx()
        st.spinner = lambda *a, **k: _Ctx()
        st.button = lambda label, *a, **k: "Extract" in label
        img_a = _Upload("doc1.png", _png_bytes((255, 0, 0)))
        img_b = _Upload("doc2.png", _png_bytes((0, 0, 255)))
        st.file_uploader = lambda *a, **k: img_a

        fake_engine = types.SimpleNamespace(
            DEFAULT_MODEL="gemma3:4b",
            STRUCTURED_PROMPT="p",
            is_ollama_available=lambda: True,
            list_local_models=lambda: ["gemma3:4b"],
            extract_text=lambda *a, **k: types.SimpleNamespace(text="text-from-doc1"),
        )
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        with mock.patch.dict(sys.modules, {"streamlit": st, "ocr_engine": fake_engine}):
            spec = importlib.util.spec_from_file_location("gemma_app_test", app_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.main()
            self.assertEqual(state["result"], "text-from-doc1")
            self.assertEqual(downloads, ["doc1.md"])

            # Switching to a new image without clicking run clears stale result
            downloads.clear()
            st.button = lambda *a, **k: False
            st.file_uploader = lambda *a, **k: img_b
            mod.main()
            self.assertIsNone(state["result"])
            self.assertEqual(downloads, [])

            # Returning empty string shows warning
            st.button = lambda label, *a, **k: "Extract" in label
            fake_engine.extract_text = lambda *a, **k: types.SimpleNamespace(text="")
            mod.main()
            self.assertTrue(warnings)

            # Removing upload clears result
            st.button = lambda *a, **k: False
            st.file_uploader = lambda *a, **k: None
            mod.main()
            self.assertIsNone(state["result"])


if __name__ == "__main__":
    unittest.main()
