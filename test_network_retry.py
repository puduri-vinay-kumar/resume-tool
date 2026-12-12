"""Gemini and GitHub calls lost to a network drop are made again once the first run has finished (no network)."""
import unittest
from unittest import mock

import app
import gemini_fallback
import github_enricher
from technology_matcher import TechnologyMatcher

TEXT = "Projects\nExpense Tracker\nBuilt with Python and SQL.\n"
UNREACHED = "gemini:projects_failed (SSLError after 3 attempts)"
SSL_NOTE = "someone: GitHub API request failed (SSLError)"


class FakeGemini:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0

    def generate_json(self, parts, schema):
        self.calls += 1
        if self.fail:
            raise gemini_fallback.GeminiError("SSLError after 3 attempts")
        return {"projects": [{"name": "Expense Tracker", "description": "Built with Python and SQL.",
                              "technologies": ["Python", "SQL"]}]}


def resume(warnings="", profiles=(), info=None):
    row = {c: "" for c in app.ALL_COLUMNS}
    row.update(status="ok", warnings=warnings)
    item = app.Processed(row, text=TEXT, profiles=list(profiles))
    if info is not None:
        item.github = info
        row.update(info.columns())
    return item


def github_info(status, *notes):
    return github_enricher.GitHubInfo(profiles=["someone"], status=status, notes=list(notes))


def fake_run_github(status, *notes):
    def run(batch, *args, **kwargs):
        for p in batch:
            p.github = github_info(status, *notes)
            p.row.update(p.github.columns())
        return batch
    return run


def retry(items, **kwargs):
    with mock.patch.object(github_enricher, "total_rate_limit", return_value=None):
        return app.retry_network_failures(items, pauses=(0, 0), **kwargs)


class GeminiRetryTests(unittest.TestCase):
    def setUp(self):
        self.matcher = TechnologyMatcher()

    def test_projects_are_recovered_and_the_warning_removed(self):
        item = resume(warnings=f"other:warning; {UNREACHED}")
        counts = retry([item], gemini=FakeGemini(), matcher=self.matcher)
        self.assertEqual((counts["gemini_failed"], counts["gemini_recovered"]), (1, 1))
        self.assertEqual(item.row["external_projects"], "Expense Tracker")
        self.assertNotIn("projects_failed", item.row["warnings"])
        self.assertIn("other:warning", item.row["warnings"])
        self.assertEqual(retry([item], gemini=FakeGemini(), matcher=self.matcher)["gemini_failed"], 0)

    def test_still_unreachable_is_tried_twice_and_reported(self):
        item, gemini = resume(warnings=UNREACHED), FakeGemini(fail=True)
        counts = retry([item], gemini=gemini, matcher=self.matcher)
        self.assertEqual((gemini.calls, counts["gemini_recovered"]), (2, 0))
        self.assertEqual(item.row["warnings"].count("projects_failed"), 1)
        self.assertEqual(app.retry_message(counts)[0], "warning")

    def test_other_gemini_failures_are_left_alone(self):
        gemini = FakeGemini()
        counts = retry([resume(warnings="gemini:projects_failed (HTTP 400)")], gemini=gemini, matcher=self.matcher)
        self.assertEqual((gemini.calls, counts["gemini_failed"]), (0, 0))
        self.assertIsNone(app.retry_message(counts))

    def test_unreachable_pdf_read_is_recognised(self):
        row = {"status": "error", "warnings": "gemini:pdf_read_failed (HTTP 503 after 3 attempts)"}
        self.assertTrue(app.is_transient_gemini_pdf_failure(row))
        self.assertFalse(app.is_transient_gemini_pdf_failure({**row, "status": "ok"}))


class GitHubRetryTests(unittest.TestCase):
    def test_a_failed_profile_is_analysed_again(self):
        item = resume(profiles=["someone"], info=github_info("failed", SSL_NOTE))
        with mock.patch.object(app, "run_github", side_effect=fake_run_github("done")):
            counts = retry([item], credentials=object())
        self.assertEqual((counts["github_failed"], counts["github_recovered"]), (1, 1))
        self.assertEqual(item.row["github_status"], "done")
        self.assertEqual(app.retry_message(counts)[0], "info")

    def test_unknown_user_is_not_retried(self):
        item = resume(profiles=["someone"], info=github_info("failed", "someone: GitHub user not found"))
        with mock.patch.object(app, "run_github") as run:
            counts = retry([item], credentials=object())
        run.assert_not_called()
        self.assertEqual(counts["github_failed"], 0)

    def test_a_partial_result_is_kept_when_the_retry_does_worse(self):
        item = resume(profiles=["someone"], info=github_info("done", "GitHub repository request returned HTTP 502"))
        with mock.patch.object(app, "run_github", side_effect=fake_run_github("skipped_rate_limit")):
            retry([item], credentials=object())
        self.assertEqual((item.github.status, item.row["github_status"]), ("done", "done"))


if __name__ == "__main__":
    unittest.main()
