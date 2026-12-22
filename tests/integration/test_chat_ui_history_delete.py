from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.chat_ui.widgets import HistoryItemWidget

app = QApplication.instance() or QApplication([])


class HistoryItemWidgetTests(unittest.TestCase):
    def test_delete_button_emits_delete_requested(self) -> None:
        widget = HistoryItemWidget("Tiêu đề", "phụ đề")
        fired: list[bool] = []
        widget.delete_requested.connect(lambda: fired.append(True))

        widget.delete_button.click()

        self.assertEqual(fired, [True])
