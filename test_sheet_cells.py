"""Exports must never contain a cell longer than a spreadsheet can hold (synthetic data only)."""

import csv
import io
import json
import unittest

import pandas as pd

import app
import sheet_cells
import xlsx_export


def evidence(count):
    return [{"technology": f"Tech{i}", "type": "source_import", "path": f"src/file_{i}.py",
             "strength": ["weak", "strong", "medium"][i % 3], "repository": "alice/demo",
             "repository_url": "https://github.com/alice/demo", "cache_refreshed_at": "2026-12-01T00:00:00+00:00"}
            for i in range(count)]


HUGE = json.dumps(evidence(600))


class FitCellTests(unittest.TestCase):
    def test_short_values_are_untouched(self):
        self.assertEqual(sheet_cells.fit_cell("Python; Java"), "Python; Java")
        self.assertEqual(sheet_cells.fit_cell(None), "")
        self.assertEqual(sheet_cells.fit_cell(HUGE[:100], limit=1000), HUGE[:100])

    def test_long_json_list_stays_valid_json_within_the_limit(self):
        self.assertGreater(len(HUGE), sheet_cells.MAX_CELL_CHARS)
        fitted = sheet_cells.fit_cell(HUGE)
        self.assertLessEqual(len(fitted), sheet_cells.MAX_CELL_CHARS)
        items = json.loads(fitted)
        self.assertIn("truncated", items[-1])
        self.assertIn("left out", items[-1]["truncated"])

    def test_strongest_evidence_is_kept_first(self):
        items = json.loads(sheet_cells.fit_cell(HUGE))
        kept = [i["strength"] for i in items[:-1]]
        self.assertEqual(kept, sorted(kept, key={"strong": 0, "medium": 1, "weak": 2}.get))
        self.assertEqual(kept[0], "strong")

    def test_long_plain_text_is_cut_with_a_visible_marker(self):
        fitted = sheet_cells.fit_cell("x" * 50_000)
        self.assertLessEqual(len(fitted), sheet_cells.MAX_CELL_CHARS)
        self.assertIn("truncated: 50,000 characters", fitted)


def frame():
    return pd.DataFrame([{"phone": "9876543210", "resume_link": "https://example.com/a.pdf", "num_external_projects": "2",
                          "github_evidence_details": HUGE, "github_tech_stack": "Python; Java"}])


class ExportTests(unittest.TestCase):
    def test_csv_export_has_no_oversized_cell_and_keeps_the_layout(self):
        payload = app.table_csv_bytes(frame(), ["phone", "num_external_projects", "github_evidence_details", "github_tech_stack"])
        rows = list(csv.reader(io.StringIO(payload.decode("utf-8-sig"))))
        self.assertEqual(len(rows), 2)                                  # header + one record, not split across rows
        self.assertTrue(all(len(cell) <= sheet_cells.MAX_CELL_CHARS for row in rows for cell in row))
        self.assertEqual(rows[1][0], "9876543210")
        self.assertEqual(rows[1][3], "Python; Java")
        json.loads(rows[1][2])                                          # the evidence cell is still valid JSON

    def test_xlsx_export_writes_oversized_cells_as_valid_json(self):
        import xlsxwriter  # noqa: F401  (the export needs it)
        import zipfile
        data = xlsx_export.dataframe_to_xlsx(frame(), ["phone", "github_evidence_details"])
        with zipfile.ZipFile(io.BytesIO(data)) as book:
            shared = book.read("xl/sharedStrings.xml").decode("utf-8")
        self.assertIn("left out to fit the spreadsheet cell limit", shared)

    def test_original_frame_is_not_modified(self):
        original = frame()
        app.table_csv_bytes(original, ["github_evidence_details"])
        self.assertEqual(original.loc[0, "github_evidence_details"], HUGE)


if __name__ == "__main__":
    unittest.main()
