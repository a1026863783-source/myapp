"""Unit tests for template asset validation helpers."""

import os
import tempfile
import unittest
from pathlib import Path

from utils.template_assets import (
    all_required_templates_ready,
    collect_template_status,
    expected_card_files,
    render_capture_checklist,
)


class TemplateAssetsTests(unittest.TestCase):
    def test_expected_card_files_count(self) -> None:
        self.assertEqual(len(expected_card_files()), 15)
        self.assertIn("3.png", expected_card_files())
        self.assertIn("joker_big.png", expected_card_files())
        self.assertEqual(len(expected_card_files("legacy_suit")), 54)
        self.assertIn("spade_A.png", expected_card_files("legacy_suit"))

    def test_status_missing_and_complete(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                Path("templates/cards").mkdir(parents=True, exist_ok=True)
                Path("templates/buttons").mkdir(parents=True, exist_ok=True)
                Path("templates/anchors").mkdir(parents=True, exist_ok=True)

                anchor_path = "templates/anchors/game_logo.png"
                missing_status = collect_template_status(anchor_path, "rank_only")
                self.assertFalse(all_required_templates_ready(missing_status))

                for filename in expected_card_files():
                    Path("templates/cards", filename).write_bytes(b"fake")

                for filename in [
                    "btn_play.png",
                    "btn_pass.png",
                    "btn_yaobuqi.png",
                    "btn_no_double.png",
                    "btn_double.png",
                    "btn_super_double.png",
                    "btn_call_landlord.png",
                    "btn_no_call.png",
                    "btn_rob_landlord.png",
                    "btn_no_rob.png",
                ]:
                    Path("templates/buttons", filename).write_bytes(b"fake")

                Path(anchor_path).write_bytes(b"fake")

                ready_status = collect_template_status(anchor_path, "rank_only")
                self.assertTrue(all_required_templates_ready(ready_status))
            finally:
                os.chdir(cwd)

    def test_checklist_contains_key_items(self) -> None:
        checklist = render_capture_checklist("rank_only")
        self.assertIn("`3.png`", checklist)
        self.assertIn("`btn_play.png`", checklist)
        self.assertIn("`btn_rob_landlord.png`", checklist)
        self.assertIn("`btn_yaobuqi.png`", checklist)
        self.assertIn("`btn_super_double.png`", checklist)
        self.assertIn("`templates/anchors/game_logo.png`", checklist)


if __name__ == "__main__":
    unittest.main()
