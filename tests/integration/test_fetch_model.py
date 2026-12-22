import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts.fetch_model import main

REPO_ROOT = Path(__file__).resolve().parents[2]


class FetchModelTests(unittest.TestCase):
    def test_download_commands_fail_closed_without_network(self):
        script = REPO_ROOT / "scripts" / "fetch_model.py"
        source = script.read_text(encoding="utf-8")
        self.assertNotIn("huggingface_hub", source)
        self.assertNotIn("urllib.request", source)

        for arguments in (["--all"], ["--all", "--dry-run"]):
            error_output = io.StringIO()
            with patch("urllib.request.urlopen") as network_call, redirect_stderr(error_output):
                with self.assertRaises(SystemExit) as context:
                    main(arguments)
            self.assertEqual(context.exception.code, 2)
            self.assertIn("đã bị vô hiệu hóa", error_output.getvalue())
            network_call.assert_not_called()


if __name__ == "__main__":
    unittest.main()
