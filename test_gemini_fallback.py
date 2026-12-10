"""Gemini project extraction and unreadable-PDF reading; verified output; no network (the client is faked)."""
import json
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import app
import gemini_fallback
from gemini_fallback import GeminiClient, GeminiError
from project_extractor import ProjectExtractor
from section_detector import SectionDetector
from technology_matcher import TechnologyMatcher

NO_PROJECT_SECTION = (
    "Asha Rao\nSKILLS\nPython, Django\nEXPERIENCE\nBuilt Library Portal using Django and PostgreSQL for a college.\n"
)
WITH_PROJECTS = "SKILLS\nPython\nPROJECTS\nExpense Tracker\nBuilt with Django and PostgreSQL.\n"


TRACKER = [{"name": "Expense Tracker", "description": "", "technologies": [], "dates": ""}]


class FakeGemini:
    def __init__(self, *, projects=None, pdf_text="", error=None):
        self.projects, self.pdf_text, self.error, self.calls = projects or [], pdf_text, error, 0

    # recover_projects / read_pdf_text call generate_json
    def generate_json(self, parts, schema):
        self.calls += 1
        if self.error:
            raise GeminiError(self.error)
        return {"projects": self.projects} if "projects" in schema["properties"] else {"text": self.pdf_text}


def run(text, gemini, kind="txt", **patches):
    matcher = TechnologyMatcher()
    with ExitStack() as stack:
        stack.enter_context(patch.object(app, "download", return_value=text.encode()))
        stack.enter_context(patch.object(app, "detect_kind", return_value=kind))
        for name, value in patches.items():
            stack.enter_context(patch.object(app, name, value))
        return app.process_resume("1", "https://example.com/r", SectionDetector(), matcher,
                                  ProjectExtractor(matcher), gemini=gemini)


class ProjectRecoveryTests(unittest.TestCase):
    def test_zero_projects_are_recovered_verified_and_flagged(self):
        fake = FakeGemini(projects=[
            {"name": "Library Portal", "description": "College library system.",
             "technologies": ["Django", "PostgreSQL", "Zorbo"], "dates": ""},
            {"name": "Invented Rocket Game", "description": "Not in the resume.", "technologies": ["Unity"], "dates": ""},
        ])
        item = run(NO_PROJECT_SECTION, fake)
        row = item.row
        self.assertEqual(row["num_projects"], 1)                       # the invented one was dropped
        self.assertEqual(row["project_names"], "Library Portal")
        self.assertEqual(row["gemini_assist"], "projects")
        self.assertIn("gemini_projects", row["warnings"])
        project = json.loads(row["projects_json"])["projects"][0]
        self.assertEqual(set(project["technologies"]), {"Django", "PostgreSQL"})   # from the dictionary, not the model
        self.assertEqual(project["unrecognized_technologies"], ["Zorbo"])
        self.assertEqual(item.project_result.projects[0].title_style, "gemini")
        self.assertEqual(item.text[project["name_start"]:project["name_end"]], "Library Portal")
        self.assertEqual(set(row["tech_projects"].split("; ")), {"Django", "PostgreSQL"})   # filters read this column
        self.assertEqual(row["tech_experience"], "Django; PostgreSQL")                      # section columns untouched

    def test_gemini_replaces_the_rule_result(self):
        fake = FakeGemini(projects=[{"name": "Expense Tracker", "description": "", "technologies": ["Django"],
                                     "dates": ""}])
        text = WITH_PROJECTS + "PERSONAL TRAITS\nAdaptability\n"
        item = run(text, fake)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(item.row["project_names"], "Expense Tracker")
        self.assertEqual(item.row["gemini_assist"], "projects")

    def test_an_empty_answer_means_no_projects(self):
        item = run(WITH_PROJECTS, FakeGemini(projects=[]))
        self.assertEqual(item.row["num_projects"], 0)

    def test_failure_keeps_the_projects_found_by_the_rules(self):
        item = run(WITH_PROJECTS, FakeGemini(error="HTTP 503 after 3 attempts"))
        self.assertEqual(item.row["project_names"], "Expense Tracker")
        self.assertEqual(item.row["gemini_assist"], "")

    def test_only_invented_names_keeps_the_rule_result(self):
        fake = FakeGemini(projects=[{"name": "Invented Rocket Game", "description": "", "technologies": [], "dates": ""}])
        item = run(WITH_PROJECTS, fake)
        self.assertEqual(item.row["project_names"], "Expense Tracker")
        self.assertIn("gemini:projects_failed", item.row["warnings"])

    def test_names_match_text_that_lost_its_spaces(self):
        fake = FakeGemini(projects=[{"name": "Weather Dashboard", "description": "", "technologies": [], "dates": ""}])
        item = run("PROJECTS\nWeatherDashboard\nBuilt with Django.\n", fake)
        project = item.project_result.projects[0]
        self.assertEqual(item.text[project.name_start:project.name_end], "WeatherDashboard")

    def test_contact_details_are_not_sent(self):
        sent = gemini_fallback.redact(
            "Asha +91 98765-43210 asha.rao@example.com https://www.linkedin.com/in/asha 2021 - 2025")
        self.assertEqual(sent, "Asha [phone] [email] [linkedin] 2021 - 2025")

    def test_gemini_failure_keeps_the_rule_result_and_adds_a_warning(self):
        item = run(NO_PROJECT_SECTION, FakeGemini(error="HTTP 503 after 3 attempts"))
        self.assertEqual(item.row["status"], "ok")
        self.assertEqual(item.row["num_projects"], 0)
        self.assertIn("gemini:projects_failed", item.row["warnings"])

    def test_without_a_client_nothing_changes(self):
        item = run(NO_PROJECT_SECTION, None)
        self.assertEqual((item.row["num_projects"], item.row["gemini_assist"]), (0, ""))

    def test_training_company_projects_from_gemini_are_dropped(self):
        fake = FakeGemini(projects=[{"name": "Nxt Trendz", "description": "", "technologies": [], "dates": ""}])
        item = run(NO_PROJECT_SECTION + "Nxt Trendz clone built in React.\n", fake)
        self.assertEqual(item.row["num_projects"], 0)
        self.assertEqual(item.row["internal_projects"], "Nxt Trendz")


class UnreadablePdfTests(unittest.TestCase):
    def test_gemini_reads_a_pdf_when_ocr_cannot(self):
        fake = FakeGemini(pdf_text=WITH_PROJECTS, projects=TRACKER)
        err = app.ResumeError("empty_text", "No extractable text")
        item = run("x", fake, kind="pdf", _fast_pdf=MagicMock(return_value=("  ", [])), _ocr_pdf=MagicMock(side_effect=err))
        self.assertEqual(item.row["status"], "ok")
        self.assertIn("gemini:text_from_unreadable_pdf", item.row["warnings"])
        self.assertEqual(item.row["gemini_assist"], "text+projects")
        self.assertEqual(item.row["project_names"], "Expense Tracker")

    def test_corrupt_pdf_goes_to_gemini_too(self):
        err = app.ResumeError("parse", "PDF could not be read")
        fake = FakeGemini(pdf_text=WITH_PROJECTS, projects=TRACKER)
        item = run("x", fake, kind="pdf", _fast_pdf=MagicMock(side_effect=err))
        self.assertEqual(item.row["status"], "ok")
        self.assertEqual(item.row["gemini_assist"], "text+projects")

    def test_ocr_is_tried_before_gemini(self):
        fake = FakeGemini(pdf_text="should not be used", projects=TRACKER)
        item = run("x", fake, kind="pdf", _fast_pdf=MagicMock(return_value=("", [])),
                   _ocr_pdf=MagicMock(return_value=WITH_PROJECTS))
        self.assertEqual(fake.calls, 1)                                      # projects only, no PDF read
        self.assertEqual(item.row["gemini_assist"], "projects")

    def test_failed_gemini_keeps_the_original_error(self):
        err = app.ResumeError("empty_text", "No extractable text")
        item = run("x", FakeGemini(error="HTTP 429 after 3 attempts"), kind="pdf",
                   _fast_pdf=MagicMock(return_value=("", [])), _ocr_pdf=MagicMock(side_effect=err))
        self.assertEqual((item.row["status"], item.row["error_stage"]), ("error", "empty_text"))
        self.assertIn("gemini:pdf_read_failed", item.row["warnings"])


class ClientTests(unittest.TestCase):
    def response(self, status, payload=None):
        r = MagicMock(status_code=status)
        r.json.return_value = payload
        return r

    def ok(self, obj):
        return self.response(200, {"candidates": [{"content": {"parts": [{"text": json.dumps(obj)}]}}]})

    def test_parses_structured_output_and_sends_the_key_in_a_header_only(self):
        client = GeminiClient("secret-key")
        with patch.object(gemini_fallback.requests, "post", return_value=self.ok({"a": 1})) as post:
            self.assertEqual(client.generate_json([{"text": "x"}], {}), {"a": 1})
        self.assertEqual(post.call_args.kwargs["headers"]["x-goog-api-key"], "secret-key")
        self.assertNotIn("secret-key", post.call_args.args[0])

    def test_retries_transient_errors_then_gives_up(self):
        client = GeminiClient("k")
        with patch.object(gemini_fallback.requests, "post", return_value=self.response(503)) as post, \
                patch.object(gemini_fallback.time, "sleep"):
            with self.assertRaisesRegex(GeminiError, "HTTP 503 after 3 attempts"):
                client.generate_json([], {})
        self.assertEqual(post.call_count, 3)

    def test_permanent_errors_are_not_retried(self):
        client = GeminiClient("k")
        with patch.object(gemini_fallback.requests, "post", return_value=self.response(400)) as post:
            with self.assertRaisesRegex(GeminiError, "HTTP 400"):
                client.generate_json([], {})
        self.assertEqual(post.call_count, 1)

    def test_call_cap_protects_spend(self):
        client = GeminiClient("k", max_calls=1)
        with patch.object(gemini_fallback.requests, "post", return_value=self.ok({})):
            client.generate_json([], {})
            with self.assertRaisesRegex(GeminiError, "call limit"):
                client.generate_json([], {})

    def test_client_exists_only_when_a_key_is_configured(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            self.assertIsNone(gemini_fallback.from_environment({}))
            self.assertIsNotNone(gemini_fallback.from_environment({"GEMINI_API_KEY": "abc"}))


if __name__ == "__main__":
    unittest.main()
