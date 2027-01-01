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
        self.assertEqual(latex_ocr.clean_latex("```E = mc^2```"), "E = mc^2")
        self.assertEqual(latex_ocr.clean_latex("```sin(x)```"), "sin(x)")
        self.assertEqual(latex_ocr.clean_latex("```tex-math\nx^2\n```"), "x^2")
        self.assertEqual(latex_ocr.clean_latex("```latex \nx^2\n```"), "x^2")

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

    def test_config_rejects_non_positive_timeout_and_guards_ollama_payload(self):
        for bad in ("0", "-10"):
            with mock.patch.dict("os.environ", {"LATEX_OCR_TIMEOUT": bad}, clear=False):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    latex_ocr.Config()
        with mock.patch.dict("os.environ", {"LATEX_OCR_BACKEND": "   "}, clear=False):
            self.assertEqual(latex_ocr.Config().backend, "ollama")

        cfg = latex_ocr.Config(timeout=5)
        for body in ([], {"message": "bad"}, {"message": {"content": ["x"]}}, {"message": {"content": []}}, {"message": {"content": 0}}):
            resp = mock.Mock(status_code=200)
            resp.raise_for_status.return_value = None
            resp.json.return_value = body
            with mock.patch.object(latex_ocr.requests, "post", return_value=resp):
                with self.assertRaisesRegex(RuntimeError, "unexpected"):
                    latex_ocr._ocr_with_ollama("img", cfg)

    def test_openai_backend_rejects_blank_api_key(self):
        for bad_key in ("", "   "):
            cfg = latex_ocr.Config(backend="openai", api_key=bad_key)
            with self.assertRaisesRegex(RuntimeError, "No API key set"):
                latex_ocr._ocr_with_openai("img", "image/png", cfg)

    def test_config_post_init_validates_timeout_and_blank_fields(self):
        for bad_timeout in (0, -5, False, True):
            with self.assertRaisesRegex(ValueError, "timeout"):
                latex_ocr.Config(timeout=bad_timeout)
        for field_name in ("backend", "ollama_host", "ollama_model", "api_base", "api_model"):
            with self.assertRaisesRegex(ValueError, field_name):
                latex_ocr.Config(**{field_name: "   "})

    def test_openai_backend_guards_response_shape(self):
        import types

        def fake_openai_returning(response):
            return types.SimpleNamespace(
                OpenAI=lambda **kw: types.SimpleNamespace(
                    chat=types.SimpleNamespace(
                        completions=types.SimpleNamespace(
                            create=lambda **ckw: response
                        )
                    )
                )
            )

        cfg = latex_ocr.Config(backend="openai", api_key="sk-test")
        responses = [
            (types.SimpleNamespace(), ""),
            (types.SimpleNamespace(choices=[]), ""),
            (types.SimpleNamespace(choices=[types.SimpleNamespace(message=None)]), ""),
            (types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=None))]), ""),
        ]
        for resp, expected in responses:
            fake_openai = fake_openai_returning(resp)
            with mock.patch.dict(sys.modules, {"openai": fake_openai}):
                self.assertEqual(latex_ocr._ocr_with_openai("img", "image/png", cfg), expected)

        bad_resp = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=["block"]))]
        )
        fake_openai = fake_openai_returning(bad_resp)
        with (
            mock.patch.dict(sys.modules, {"openai": fake_openai}),
            self.assertRaisesRegex(RuntimeError, "unexpected message content"),
        ):
            latex_ocr._ocr_with_openai("img", "image/png", cfg)

    def test_groq_cloud_cli_writes_clean_tex_through_openai_sdk(self):
        import base64
        import importlib
        import json
        import tempfile

        from openai import OpenAI, __version__
        from PIL import Image, ImageDraw

        import cli

        # SDK v3 uses httpx2; earlier supported SDK versions use httpx.
        transport_module = "httpx2" if int(__version__.split(".")[0]) >= 3 else "httpx"
        httpx = importlib.import_module(transport_module)

        requests_seen = []

        def handle(request):
            requests_seen.append(request)
            body = json.loads(request.content)
            self.assertEqual(request.method, "POST")
            self.assertEqual(
                str(request.url), "https://api.groq.com/openai/v1/chat/completions"
            )
            self.assertEqual(request.headers["authorization"], "Bearer test-key")
            self.assertEqual(body["model"], "qwen/qwen3.8-27b")
            content = body["messages"][0]["content"]
            self.assertEqual(content[0]["type"], "text")
            self.assertEqual(content[0]["text"], latex_ocr.PROMPT)
            self.assertEqual(content[1]["type"], "image_url")
            self.assertEqual(
                content[1]["image_url"]["url"],
                "data:image/png;base64," + encoded,
            )
            return httpx.Response(
                200,
                json={
                    "id": "offline",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "$x^2$"},
                    }],
                },
            )

        env = {
            "LATEX_OCR_BACKEND": "openai",
            "OPENAI_BASE_URL": "https://api.groq.com/openai/v1",
            "OPENAI_MODEL": "qwen/qwen3.8-27b",
            "OPENAI_API_KEY": "test-key",
        }
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "equation.png"
            output = Path(directory) / "equation.tex"
            sample = Image.new("RGB", (100, 40), "white")
            ImageDraw.Draw(sample).text((4, 4), "x^2", fill="black")
            sample.save(image)
            encoded = base64.b64encode(image.read_bytes()).decode("ascii")
            with (
                httpx.Client(transport=httpx.MockTransport(handle)) as http_client,
                mock.patch.dict("os.environ", env, clear=True),
                mock.patch(
                    "openai.OpenAI",
                    side_effect=lambda **kw: OpenAI(http_client=http_client, **kw),
                ),
            ):
                self.assertEqual(cli.main([str(image), "-o", str(output)]), 0)
            self.assertEqual(output.read_text(encoding="utf-8"), "x^2\n")
        self.assertEqual(len(requests_seen), 1)

    def test_cli_catches_invalid_env_and_image_to_latex_revalidates_cfg(self):
        import cli

        with mock.patch.dict("os.environ", {"LATEX_OCR_TIMEOUT": "0"}, clear=False):
            self.assertEqual(cli.main(["eq.png"]), 1)

        cfg = latex_ocr.Config()
        cfg.ollama_host = "   "
        with mock.patch.object(latex_ocr, "_read_image_b64") as read_mock:
            with self.assertRaisesRegex(ValueError, "ollama_host"):
                latex_ocr.image_to_latex("eq.png", cfg)
            read_mock.assert_not_called()

        self.assertEqual(cli.main(["eq.png", "--host", "   "]), 1)

if __name__ == "__main__":
    unittest.main()
