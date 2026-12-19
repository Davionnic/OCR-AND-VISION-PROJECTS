"""Offline tests for the Streamlit backend default.

Each case runs the app in a fresh subprocess with LATEX_OCR_BACKEND set, so the
tests need no model, no network, and no API key.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]

SCRIPT = """
from streamlit.testing.v1 import AppTest
at = AppTest.from_file("app.py").run()
assert not at.exception, at.exception
print("BACKEND=" + at.radio[0].value)
"""


def run_app(backend):
    env = dict(os.environ)
    env.pop("LATEX_OCR_BACKEND", None)
    if backend is not None:
        env["LATEX_OCR_BACKEND"] = backend
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT],
        cwd=APP_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    line = [l for l in result.stdout.splitlines() if l.startswith("BACKEND=")][-1]
    return line.split("=", 1)[1]


class BackendDefaultTests(unittest.TestCase):
    def test_defaults_to_ollama_when_not_configured(self):
        self.assertEqual(run_app(None), "ollama")

    def test_uses_openai_when_configured_in_environment(self):
        self.assertEqual(run_app("openai"), "openai")

    def test_unknown_backend_falls_back_to_ollama(self):
        self.assertEqual(run_app("something-else"), "ollama")


if __name__ == "__main__":
    unittest.main()
