"""Finished resumes are saved, so an interrupted run does not start again (no network)."""
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import app
import progress_store
from project_extractor import ProjectExtractor
from section_detector import SectionDetector
from technology_matcher import TechnologyMatcher

TEXT = b"Asha Rao\nSKILLS\nPython, Django\nPROJECTS\nExpense Tracker\nBuilt with Django and PostgreSQL.\n"
ENTRIES = [("9000000001", "https://example.com/1.txt"), ("9000000002", "https://example.com/2.txt")]


class ProgressTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.downloads = []

    def run_batch(self, settings="a", reuse=True, progress_cb=None, download=None, version="1"):
        store = progress_store.ProgressStore(settings, self.folder, version=version)
        store.reuse = reuse
        matcher = TechnologyMatcher()

        def fetch(url):
            self.downloads.append(url)
            return TEXT

        with patch.object(app, "download", download or fetch):
            items = app.run_batch(ENTRIES, SectionDetector(), 2, matcher=matcher, extractor=ProjectExtractor(matcher),
                                  store=store, progress_cb=progress_cb)
        return items, store

    def test_a_second_run_reuses_the_same_results(self):
        first, _ = self.run_batch()
        second, store = self.run_batch()
        self.assertEqual(len(self.downloads), 2)
        self.assertEqual(len(store.reused), 2)
        self.assertEqual([p.row for p in second], [p.row for p in first])
        self.assertEqual(second[0].result.metadata, first[0].result.metadata)
        self.assertEqual([p.name for p in second[0].project_result.projects], ["Expense Tracker"])
        self.assertIsNone(second[0].github)

    def test_resumes_are_kept_when_the_run_is_abandoned(self):
        def disconnected(done, total):
            raise RuntimeError("tab closed")

        with self.assertRaises(RuntimeError):
            self.run_batch(progress_cb=disconnected)
        _, store = self.run_batch()
        self.assertEqual((len(self.downloads), len(store.reused)), (2, 2))

    def test_changed_settings_or_unticking_reads_again(self):
        self.run_batch()
        self.run_batch(settings="b")
        self.run_batch(reuse=False)
        self.assertEqual(len(self.downloads), 6)

    def test_an_updated_tool_keeps_the_progress_and_says_so(self):
        self.run_batch()
        _, store = self.run_batch(version="2")
        self.assertEqual((len(self.downloads), len(store.reused), len(store.older)), (2, 2, 2))

    def test_failures_are_not_saved(self):
        def broken(url):
            raise app.ResumeError("download", "HTTP 404")

        self.run_batch(download=broken)
        items, store = self.run_batch()
        self.assertEqual((store.reused, [p.row["status"] for p in items]), ([], ["ok", "ok"]))

    def test_old_files_are_deleted(self):
        self.run_batch()
        old = time.time() - (progress_store.KEEP_DAYS + 1) * 86400
        for name in os.listdir(self.folder):
            os.utime(os.path.join(self.folder, name), (old, old))
        progress_store.ProgressStore("a", self.folder)
        self.assertEqual(os.listdir(self.folder), [])


if __name__ == "__main__":
    unittest.main()
