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


if __name__ == "__main__":
    unittest.main()
