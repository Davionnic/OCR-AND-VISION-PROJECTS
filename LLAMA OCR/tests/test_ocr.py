import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ocr


class LlamaOcrTests(unittest.TestCase):
    def test_clean_markdown_strips_only_single_outer_fence(self):
        self.assertEqual(ocr.clean_markdown("```markdown\n# Hi\n```"), "# Hi")
        two_blocks = "```python\nx = 1\n```\ntext\n```python\ny = 2\n```"
        self.assertEqual(ocr.clean_markdown(two_blocks), two_blocks)

    def test_encode_image_rejects_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                ocr._encode_image(tmp)

    def test_image_to_markdown_wraps_http_error(self):
        resp = mock.Mock(status_code=500)
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError("boom")
        with mock.patch.object(ocr, "_encode_image", return_value="img"), \
             mock.patch.object(ocr.requests, "post", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
                ocr.image_to_markdown("doc.png", ocr.Config())

    def test_image_to_markdown_wraps_request_exception(self):
        with mock.patch.object(ocr, "_encode_image", return_value="img"), \
             mock.patch.object(
                 ocr.requests,
                 "post",
                 side_effect=requests.exceptions.InvalidURL("bad url"),
             ):
            with self.assertRaisesRegex(RuntimeError, "Ollama request failed"):
                ocr.image_to_markdown("doc.png", ocr.Config())

    def test_list_models_handles_invalid_json_and_unexpected_shapes(self):
        bad_json = mock.Mock()
        bad_json.json.side_effect = ValueError("not json")
        list_body = mock.Mock(json=mock.Mock(return_value=[]))
        null_models = mock.Mock(json=mock.Mock(return_value={"models": None}))
        for resp in (bad_json, list_body, null_models):
            with mock.patch.object(ocr.requests, "get", return_value=resp):
                self.assertEqual(ocr.list_models(ocr.Config()), [])

    def test_list_models_supports_model_key_and_filters_invalid_names(self):
        resp = mock.Mock(
            json=mock.Mock(
                return_value={
                    "models": [
                        {"model": " llama3.2-vision:11b "},
                        {"name": "minicpm-v"},
                        {"model": "   ", "name": "fallback:1"},
                        {"name": 123},
                        {"model": "   "},
                        "bad-entry",
                    ]
                }
            )
        )
        with mock.patch.object(ocr.requests, "get", return_value=resp):
            self.assertEqual(
                ocr.list_models(ocr.Config()),
                ["llama3.2-vision:11b", "minicpm-v", "fallback:1"],
            )

    def test_config_validates_timeout_and_temperature(self):
        for bad_timeout in (0, -5, True):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                ocr.Config(timeout=bad_timeout)
        for bad_temp in (-0.1, 2.1, float("nan"), float("inf"), False):
            with self.subTest(temperature=bad_temp), self.assertRaises(ValueError):
                ocr.Config(temperature=bad_temp)
        cfg = ocr.Config(timeout=60, temperature=0.2)
        self.assertEqual(cfg.timeout, 60)
        self.assertEqual(cfg.temperature, 0.2)
        for field_name in ("ollama_host", "model", "system_prompt"):
            with self.subTest(field=field_name), self.assertRaisesRegex(ValueError, field_name):
                ocr.Config(**{field_name: "   "})

    def test_env_strips_blank_and_image_to_markdown_guards_payload_shape(self):
        with mock.patch.dict("os.environ", {"OLLAMA_HOST": "   ", "LLAMA_OCR_MODEL": "  m:1  "}, clear=False):
            cfg = ocr.Config()
        self.assertEqual(cfg.ollama_host, "http://localhost:11434")
        self.assertEqual(cfg.model, "m:1")

        for body in (
            [],
            {"message": "bad"},
            {"message": {"content": 123}},
            {"message": {"content": []}},
            {"message": {"content": {}}},
            {"message": {"content": 0}},
            {"message": {"content": False}},
        ):
            resp = mock.Mock(status_code=200)
            resp.raise_for_status.return_value = None
            resp.json.return_value = body
            with mock.patch.object(ocr, "_encode_image", return_value="img"), \
                 mock.patch.object(ocr.requests, "post", return_value=resp):
                with self.assertRaisesRegex(RuntimeError, "unexpected"):
                    ocr.image_to_markdown("doc.png", ocr.Config())

    def test_app_controls_accept_valid_config_bounds(self):
        app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
        self.assertIn('st.slider("Temperature", 0.0, 2.0,', app_src)
        self.assertIn("min_value=1, max_value=3600", app_src)
        self.assertLess(app_src.index("try:"), app_src.index("write_bytes(uploaded.getvalue())"))
        cfg = ocr.Config(timeout=15, temperature=1.5)
        self.assertEqual(cfg.timeout, 15)
        self.assertEqual(cfg.temperature, 1.5)

    def test_cli_catches_invalid_env_and_image_to_markdown_revalidates_cfg_and_prompt(self):
        import cli

        with mock.patch.dict("os.environ", {"LLAMA_OCR_TIMEOUT": "0"}, clear=False):
            self.assertEqual(cli.main(["doc.png"]), 1)
        self.assertEqual(cli.main(["doc.png", "--host", "   "]), 1)

        cfg = ocr.Config()
        cfg.ollama_host = "   "
        with mock.patch.object(ocr, "_encode_image") as enc_mock:
            with self.assertRaisesRegex(ValueError, "ollama_host"):
                ocr.image_to_markdown("doc.png", cfg)
            enc_mock.assert_not_called()

        resp = mock.Mock(status_code=200)
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"message": {"content": "ok"}}
        with (
            mock.patch.object(ocr, "_encode_image", return_value="img"),
            mock.patch.object(ocr.requests, "post", return_value=resp) as post_mock,
        ):
            ocr.image_to_markdown("doc.png", ocr.Config(), prompt="   ")
        sent = post_mock.call_args.kwargs["json"]["messages"][1]["content"]
        self.assertEqual(sent, "Convert this page to Markdown.")


if __name__ == "__main__":
    unittest.main()
