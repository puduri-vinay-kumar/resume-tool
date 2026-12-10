"""Tests for the optional OCR fallback (pdf_ocr.py and its wiring in app.py).

No OCR engine, network or real PDF is needed: OCR output is synthetic and downloads are mocked.

Run:  python -m unittest test_pdf_ocr
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import app
import pdf_ocr
from section_detector import SectionDetector


def box(x: float, y: float, w: float = 100, h: float = 20) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class BoxesToTextTests(unittest.TestCase):
    def test_orders_fragments_top_to_bottom_then_left_to_right(self):
        items = [
            [box(300, 100), "SQL", 0.99],
            [box(10, 100), "Python", 0.99],
            [box(10, 10), "SKILLS", 0.99],
        ]
        self.assertEqual(pdf_ocr.boxes_to_text(items), "SKILLS\nPython    SQL")

    def test_fragments_with_slightly_different_heights_share_a_line(self):
        items = [[box(10, 100, h=20), "Java", 0.9], [box(200, 104, h=18), "React", 0.9]]
        self.assertEqual(pdf_ocr.boxes_to_text(items), "Java    React")

    def test_low_confidence_and_blank_fragments_are_dropped(self):
        items = [[box(10, 10), "Real", 0.95], [box(10, 50), "n0ise", 0.2], [box(10, 90), "  ", 0.99]]
        self.assertEqual(pdf_ocr.boxes_to_text(items), "Real")

    def test_empty_results(self):
        self.assertEqual(pdf_ocr.boxes_to_text(None), "")
        self.assertEqual(pdf_ocr.boxes_to_text([]), "")

    def test_headings_survive_for_the_section_detector(self):
        items = [
            [box(10, 10), "TECHNICAL SKILLS", 0.99], [box(10, 50), "Python, SQL", 0.99],
            [box(10, 100), "PROJECTS", 0.99], [box(10, 140), "Shop App", 0.99],
        ]
        sections = dict(SectionDetector().detect(pdf_ocr.boxes_to_text(items)))
        self.assertEqual(sections, {"skills": "Python, SQL", "projects": "Shop App"})


class OcrFallbackTests(unittest.TestCase):
    def process(self, kind="pdf", ocr_text="SKILLS\nPython, Java\nPROJECTS\nShop App"):
        with patch.object(app, "download", return_value=b"data"), \
                patch.object(app, "detect_kind", return_value=kind), \
                patch.object(app, "_fast_pdf", return_value=("  \n", [])), \
                patch.object(app, "_ocr_pdf", return_value=ocr_text) as ocr:
            processed = app.process_resume("1", "https://example.com/r.pdf", SectionDetector())
        return processed, ocr

    def test_scanned_pdf_is_read_with_ocr_and_flagged(self):
        processed, ocr = self.process()
        ocr.assert_called_once()
        self.assertEqual(processed.row["status"], "ok")
        self.assertIn("ocr:text_from_scanned_pdf", processed.row["warnings"])
        self.assertEqual(processed.text, "SKILLS\nPython, Java\nPROJECTS\nShop App")
        self.assertIn("skills", processed.row["sections_found"])

    def test_text_pdf_never_calls_ocr(self):
        with patch.object(app, "download", return_value=b"data"), \
                patch.object(app, "detect_kind", return_value="pdf"), \
                patch.object(app, "_fast_pdf", return_value=("SKILLS\n" + "Python, SQL\n" * 60, [])), \
                patch.object(app, "_ocr_pdf") as ocr:
            processed = app.process_resume("1", "https://example.com/r.pdf", SectionDetector())
        ocr.assert_not_called()
        self.assertEqual(processed.row["status"], "ok")
        self.assertNotIn("ocr", processed.row["warnings"])

    def test_empty_non_pdf_does_not_use_ocr(self):
        with patch.object(app, "download", return_value=b"   "), \
                patch.object(app, "detect_kind", return_value="txt"), \
                patch.object(app, "_ocr_pdf") as ocr:
            processed = app.process_resume("1", "https://example.com/r.txt", SectionDetector())
        ocr.assert_not_called()
        self.assertEqual((processed.row["status"], processed.row["error_stage"]), ("error", "empty_text"))

    def test_missing_engine_keeps_the_empty_text_error_with_an_install_hint(self):
        with patch.object(pdf_ocr, "available", return_value=False):
            with self.assertRaisesRegex(app.ResumeError, "rapidocr-onnxruntime") as ctx:
                app._ocr_pdf(b"data")
        self.assertEqual(ctx.exception.stage, "empty_text")

    def test_ocr_can_be_disabled(self):
        with patch.object(app, "OCR_ENABLED", False), patch.object(pdf_ocr, "available", return_value=True):
            with self.assertRaises(app.ResumeError) as ctx:
                app._ocr_pdf(b"data")
        self.assertEqual(ctx.exception.stage, "empty_text")

    def test_ocr_that_finds_nothing_is_an_empty_text_error(self):
        with patch.object(pdf_ocr, "available", return_value=True), \
                patch.object(app, "_get_parse_pool", return_value=None), \
                patch.object(pdf_ocr, "ocr_pdf_text", return_value="  "):
            with self.assertRaises(app.ResumeError) as ctx:
                app._ocr_pdf(b"data")
        self.assertEqual(ctx.exception.stage, "empty_text")

    def test_ocr_engine_failure_is_reported_at_the_ocr_stage(self):
        with patch.object(pdf_ocr, "available", return_value=True), \
                patch.object(app, "_get_parse_pool", return_value=None), \
                patch.object(pdf_ocr, "ocr_pdf_text", side_effect=ValueError("boom")):
            with self.assertRaises(app.ResumeError) as ctx:
                app._ocr_pdf(b"data")
        self.assertEqual(ctx.exception.stage, "ocr")


if __name__ == "__main__":
    unittest.main()
