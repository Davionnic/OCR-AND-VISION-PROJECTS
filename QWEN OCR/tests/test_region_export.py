"""Offline region export and actual Qwen app rerun behavior."""

import importlib.util
import io
import json
import sys
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock
from zipfile import ZipFile

from PIL import Image

QWEN_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(QWEN_DIR))

export_regions = importlib.import_module("region_export").export_regions


def image_bytes(color="white"):
    image = Image.new("RGB", (10, 8), color)
    image.paste((255, 0, 0), (2, 1, 6, 4))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def region(bbox=(2, 1, 6, 4), text="sample"):
    return types.SimpleNamespace(bbox=bbox, text=text)


class RegionExportTests(unittest.TestCase):
    def test_zip_manifest_and_crops_match_actual_source_pixels_in_order(self):
        boxes = [region(text="こんにちは"), region((0, 6, 10, 8), "second")]
        with Image.open(io.BytesIO(image_bytes())) as image:
            data = export_regions(image, boxes)
            with ZipFile(io.BytesIO(data)) as archive:
                self.assertEqual(
                    archive.namelist(),
                    ["regions/region_0001.png", "regions/region_0002.png", "manifest.json"],
                )
                manifest = json.loads(archive.read("manifest.json"))
                self.assertEqual(manifest["schema_version"], 1)
                self.assertEqual((manifest["image_width"], manifest["image_height"]), image.size)
                self.assertEqual(manifest["box_format"], "xyxy_right_bottom_exclusive")
                self.assertEqual(manifest["regions"][0]["text"], "こんにちは")
                self.assertEqual(manifest["regions"][1]["index"], 2)
                for box, entry in zip(boxes, manifest["regions"]):
                    self.assertEqual(entry["bbox"], list(box.bbox))
                    with Image.open(io.BytesIO(archive.read(entry["image"]))) as crop:
                        self.assertEqual(crop.size, image.crop(box.bbox).size)
                        self.assertEqual(crop.tobytes(), image.crop(box.bbox).tobytes())

    def test_invalid_region_fails_instead_of_exporting_wrong_pixels(self):
        image = Image.new("RGB", (10, 8))
        for bbox in ((-1, 0, 4, 8), (1, 1, 1, 3), (0, 0, 11, 8)):
            with self.subTest(bbox=bbox), self.assertRaisesRegex(ValueError, "Region 1"):
                export_regions(image, [region(bbox)])

    def test_empty_region_export_has_empty_manifest(self):
        data = export_regions(Image.new("RGB", (2, 3)), [])
        with ZipFile(io.BytesIO(data)) as archive:
            self.assertEqual(archive.namelist(), ["manifest.json"])
            self.assertEqual(json.loads(archive.read("manifest.json"))["regions"], [])


class AppRerunTests(unittest.TestCase):
    def setUp(self):
        self.ui = mock.Mock()
        self.ui.session_state = {}
        self.ui.cache_resource.side_effect = lambda **kw: lambda fn: fn
        self.ui.columns.side_effect = lambda *args, **kw: (nullcontext(), nullcontext())
        self.ui.spinner.side_effect = lambda *args, **kw: nullcontext()
        self.ui.expander.side_effect = lambda *args, **kw: nullcontext()
        self.inference = types.ModuleType("inference")
        self.inference.text_spotting = mock.Mock(return_value=([region()], "raw"))
        self.inference.full_page_ocr = mock.Mock(return_value="Text from model")
        drawing = types.ModuleType("drawing")
        drawing.draw_boxes = mock.Mock(side_effect=lambda image, *args, **kw: image.copy())
        self.drawing = drawing
        module_patch = mock.patch.dict(
            sys.modules,
            {"streamlit": self.ui, "inference": self.inference, "drawing": drawing,
             "config": types.ModuleType("config")},
        )
        module_patch.start()
        self.addCleanup(module_patch.stop)
        spec = importlib.util.spec_from_file_location("qwen_app_export_test", QWEN_DIR / "app.py")
        self.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.app)
        self.app._get_model = mock.Mock(return_value=object())
        self.options = {"mode": "Text Spotting", "show_labels": True, "show_index": True}
        self.app.sidebar = mock.Mock(side_effect=lambda: self.options.copy())
        self.upload = image_bytes()

    def run_app(self, clicked):
        self.ui.file_uploader.return_value = (
            io.BytesIO(self.upload) if self.upload is not None else None
        )
        self.ui.button.return_value = clicked
        self.ui.download_button.reset_mock()
        self.app.main()

    def test_spotting_rerenders_and_downloads_without_model_then_invalidates_input(self):
        self.run_app(True)
        self.inference.text_spotting.assert_called_once()
        self.app._get_model.assert_called_once()
        zip_data = next(
            call.kwargs["data"] for call in self.ui.download_button.call_args_list
            if call.kwargs["mime"] == "application/zip"
        )
        with ZipFile(io.BytesIO(zip_data)) as archive:
            self.assertEqual(json.loads(archive.read("manifest.json"))["regions"][0]["text"], "sample")

        self.options["show_labels"] = False
        self.run_app(False)
        self.inference.text_spotting.assert_called_once()
        self.app._get_model.assert_called_once()
        self.assertFalse(self.drawing.draw_boxes.call_args.kwargs["show_labels"])
        self.assertTrue(any(
            call.kwargs["mime"] == "application/zip"
            for call in self.ui.download_button.call_args_list
        ))

        self.upload = image_bytes("blue")
        self.run_app(False)
        self.assertNotIn("ocr_result", self.ui.session_state)
        self.ui.download_button.assert_not_called()
        self.inference.text_spotting.assert_called_once()
        self.run_app(True)
        self.assertEqual(self.inference.text_spotting.call_count, 2)

    def test_mode_switch_clears_results_and_full_page_download_persists(self):
        self.run_app(True)
        self.options["mode"] = "Full Page OCR"
        self.run_app(False)
        self.ui.download_button.assert_not_called()
        self.inference.full_page_ocr.assert_not_called()
        self.run_app(True)
        self.inference.full_page_ocr.assert_called_once()
        self.run_app(False)
        self.inference.full_page_ocr.assert_called_once()
        self.assertEqual(self.ui.download_button.call_args.kwargs["data"], b"Text from model")
        self.upload = None
        self.run_app(False)
        self.assertNotIn("ocr_result", self.ui.session_state)

    def test_failed_refresh_does_not_offer_stale_download(self):
        self.run_app(True)
        self.inference.text_spotting.side_effect = RuntimeError("offline model failure")
        self.run_app(True)
        self.ui.error.assert_called_with("OCR failed: offline model failure")
        self.assertNotIn("ocr_result", self.ui.session_state)
        self.ui.download_button.assert_not_called()
        self.run_app(False)
        self.ui.download_button.assert_not_called()


if __name__ == "__main__":
    unittest.main()
