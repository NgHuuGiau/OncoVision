import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from utils.env_loader import load_dotenv_file


class EnvLoaderTests(unittest.TestCase):
    def test_loads_only_missing_keys(self) -> None:
        with TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "# comment\n\nFOO=bar\nBAZ='qux'\nEXISTING=from_file\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EXISTING": "from_env"}, clear=False):
                loaded = load_dotenv_file(env_file)
                self.assertEqual(loaded, {"FOO": "bar", "BAZ": "qux"})
                self.assertEqual(os.environ["FOO"], "bar")
                self.assertEqual(os.environ["BAZ"], "qux")
                self.assertEqual(os.environ["EXISTING"], "from_env")

    def test_missing_file_returns_empty(self) -> None:
        self.assertEqual(load_dotenv_file(Path("does_not_exist.env")), {})
