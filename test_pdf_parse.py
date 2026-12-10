"""Tests for two-column PDF reading order (pdf_parse.column_order / page_text).

Synthetic PDFs and synthetic blocks only; no real resumes.
Run:  python -m unittest test_pdf_parse
"""

from __future__ import annotations

import unittest

import pdf_parse
from section_detector import SectionDetector


def block(x0: float, y0: float, x1: float, y1: float, text: str) -> tuple:
    return (x0, y0, x1, y1, text + "\n", 0, 0)


def two_column_blocks() -> list[tuple]:
    left = [block(57, 100 + 30 * i, 300, 115 + 30 * i, f"left {i} " + "x" * 30) for i in range(5)]
    right = [block(346, 100 + 30 * i, 560, 115 + 30 * i, f"right {i} " + "y" * 30) for i in range(5)]
    header = [block(57, 30, 420, 50, "NAME " + "z" * 40)]          # spans the gutter
    return header + [b for pair in zip(right, left) for b in pair]  # deliberately shuffled


class ColumnOrderTests(unittest.TestCase):
    def test_left_column_is_read_before_the_right_one_and_the_header_stays_first(self):
        ordered = pdf_parse.column_order(two_column_blocks(), 595)
        self.assertIsNotNone(ordered)
        labels = [b[4].split()[0] + (b[4].split()[1] if b[4].split()[0] != "NAME" else "") for b in ordered]
        self.assertEqual(labels, ["NAME"] + [f"left{i}" for i in range(5)] + [f"right{i}" for i in range(5)])

    def test_single_column_page_is_left_alone(self):
        blocks = [block(57, 100 + 30 * i, 540, 115 + 30 * i, "paragraph " + "w" * 60) for i in range(8)]
        self.assertIsNone(pdf_parse.column_order(blocks, 595))

    def test_right_aligned_dates_are_not_a_column(self):
        blocks = []
        for i, width in enumerate((60, 95, 80, 110, 70, 100)):
            blocks.append(block(57, 100 + 40 * i, 330, 115 + 40 * i, "Role title " + "r" * 30))
            blocks.append(block(560 - width, 100 + 40 * i, 560, 115 + 40 * i, "d" * (width // 6)))   # right-aligned
        self.assertIsNone(pdf_parse.column_order(blocks, 595))

    def test_a_tiny_side_note_is_not_a_column(self):
        blocks = [block(57, 100 + 30 * i, 330, 115 + 30 * i, "main " + "m" * 60) for i in range(8)]
        blocks.append(block(450, 100, 480, 115, "p1"))
        self.assertIsNone(pdf_parse.column_order(blocks, 595))

    def test_too_few_blocks_means_no_decision(self):
        self.assertIsNone(pdf_parse.column_order(two_column_blocks()[:4], 595))


@unittest.skipUnless(pdf_parse.available(), "PyMuPDF is not installed")
class TwoColumnPdfTests(unittest.TestCase):
    @staticmethod
    def build(two_columns: bool) -> bytes:
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        if two_columns:
            page.insert_text((57, 40), "JANE DOE   jane@example.com   +91 99999 99999   Hyderabad India", fontsize=10)
            left = ["EXPERIENCE", "Developer at ACME Corporation 2023 - 2025",
                    "Built backend services and REST APIs for the platform",
                    "Improved performance of database queries and caching layers",
                    "Wrote automated tests and maintained the deployment pipeline",
                    "TECHNICAL SKILLS", "Python, SQL", "React, Node"]
            right = ["EDUCATION", "B.Tech Computer Science 2019 - 2023", "PERSONAL PROJECTS", "Shop App",
                     "Built with React and Node, with payments and search",
                     "Chat App", "Built with Python and websockets for realtime chat",
                     "Blog Engine", "Built with Django and PostgreSQL with a markdown editor"]
            for i, line in enumerate(left):
                page.insert_text((57, 100 + 28 * i), line, fontsize=10)
            for i, line in enumerate(right):
                page.insert_text((346, 100 + 28 * i), line, fontsize=10)
        else:
            for i in range(10):
                page.insert_text((57, 100 + 28 * i), f"Line {i} of a plain single column page", fontsize=10)
        data = doc.tobytes()
        doc.close()
        return data

    def test_sections_of_a_two_column_resume_are_separated(self):
        text, _ = pdf_parse.pdf_text_and_links(self.build(True), 5)
        sections = dict(SectionDetector().detect(text))
        self.assertEqual(set(sections), {"experience", "skills", "education", "projects"})
        self.assertIn("Python, SQL", sections["skills"])
        self.assertNotIn("Shop App", sections["skills"])
        self.assertIn("Shop App", sections["projects"])
        self.assertIn("Chat App", sections["projects"])
        self.assertNotIn("Python, SQL", sections["projects"])

    def test_single_column_text_is_unchanged(self):
        import pymupdf

        data = self.build(False)
        new, _ = pdf_parse.pdf_text_and_links(data, 5)
        doc = pymupdf.open(stream=data, filetype="pdf")
        flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
        old = "\n".join(p.get_text("text", flags=flags, sort=True) or "" for p in doc)
        self.assertEqual(new, old)


if __name__ == "__main__":
    unittest.main()
