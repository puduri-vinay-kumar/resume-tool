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
    def __init__(self, *, projects=None, experience=None, skills=(), pdf_text="", error=None):
        self.projects, self.pdf_text, self.error, self.calls = projects or [], pdf_text, error, 0
        self.experience, self.skills = experience, list(skills)

    # recover_projects / read_pdf_text call generate_json
    def generate_json(self, parts, schema):
        self.calls += 1
        if self.error:
            raise GeminiError(self.error)
        if "projects" not in schema["properties"]:
            return {"text": self.pdf_text}
        answer = {"projects": self.projects, "skills": self.skills}
        return answer if self.experience is None else {**answer, "experience": self.experience}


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
        self.assertEqual(row["num_external_projects"], 1)                       # the invented one was dropped
        self.assertEqual(row["external_projects"], "Library Portal")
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
        self.assertEqual(item.row["external_projects"], "Expense Tracker")
        self.assertEqual(item.row["gemini_assist"], "projects")

    def test_tools_named_further_down_a_project_are_kept(self):
        text = ("PROJECTS\nExpense Tracker\n- Built with Django.\n- Tracks monthly spending.\n"
                "- Tested with Cypress.\n\nWeather Dashboard\n- Built with React.\n")
        fake = FakeGemini(projects=[
            {"name": name, "description": "", "technologies": [], "dates": ""}
            for name in ("Expense Tracker", "Weather Dashboard")])
        tracker, weather = run(text, fake).project_result.projects
        self.assertIn("Cypress", tracker.technologies)
        self.assertNotIn("Cypress", weather.technologies)
        self.assertIn("React", weather.technologies)

    def test_an_empty_answer_means_no_projects(self):
        item = run(WITH_PROJECTS, FakeGemini(projects=[]))
        self.assertEqual(item.row["num_external_projects"], 0)

    def test_failure_keeps_the_projects_found_by_the_rules(self):
        item = run(WITH_PROJECTS, FakeGemini(error="HTTP 503 after 3 attempts"))
        self.assertEqual(item.row["external_projects"], "Expense Tracker")
        self.assertEqual(item.row["gemini_assist"], "")

    def test_only_invented_names_keeps_the_rule_result(self):
        fake = FakeGemini(projects=[{"name": "Invented Rocket Game", "description": "", "technologies": [], "dates": ""}])
        item = run(WITH_PROJECTS, fake)
        self.assertEqual(item.row["external_projects"], "Expense Tracker")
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
        self.assertEqual(item.row["num_external_projects"], 0)
        self.assertIn("gemini:projects_failed", item.row["warnings"])

    def test_without_a_client_nothing_changes(self):
        item = run(NO_PROJECT_SECTION, None)
        self.assertEqual((item.row["num_external_projects"], item.row["gemini_assist"]), (0, ""))

    def test_training_company_projects_from_gemini_are_dropped(self):
        fake = FakeGemini(projects=[{"name": "Nxt Trendz", "description": "", "technologies": [], "dates": ""}])
        item = run(NO_PROJECT_SECTION + "Nxt Trendz clone built in React.\n", fake)
        self.assertEqual(item.row["num_external_projects"], 0)
        self.assertEqual(item.row["internal_projects"], "Nxt Trendz")


JOBS = ("SKILLS\nPython\nEXPERIENCE\nPython Developer Intern\nAcme Labs\nJan 2025 - Jun 2025\n"
        "- Built APIs using Django and PostgreSQL.\n")


def job(**changes):
    return {"role": "Python Developer Intern", "company": "Acme Labs", "is_internship": True,
            "dates": "Jan 2025 - Jun 2025", "description": "Built APIs using Django and PostgreSQL.",
            "technologies": ["Django", "PostgreSQL", "Kubernetes"], **changes}


class ExperienceTests(unittest.TestCase):
    def test_experience_comes_from_the_same_call_and_is_verified(self):
        fake = FakeGemini(experience=[job(), job(role="Chief Wizard", company="Imaginary Corp")])
        row = run(JOBS, fake).row
        self.assertEqual(fake.calls, 1)
        self.assertEqual((row["num_experience"], row["num_internships"]), (0, 1))   # the invented one was dropped
        self.assertEqual(row["internship_summary"], "Python Developer Intern at Acme Labs (Jan 2025 - Jun 2025)")
        entry = json.loads(row["internship_evidence_details"])["experiences"][0]
        self.assertEqual((entry["start_date"], entry["end_date"]), ("2025-01", "2025-06"))
        self.assertEqual(set(entry["technologies"]), {"Python", "Django", "PostgreSQL"})   # no Kubernetes: not in the resume
        self.assertTrue({"Django", "PostgreSQL"} <= set(row["tech_internships"].split("; ")))
        self.assertEqual(json.loads(row["experience_evidence_details"])["experiences"], [])

    def test_an_empty_list_means_no_experience(self):
        row = run(JOBS, FakeGemini(experience=[])).row
        self.assertEqual((row["num_experience"], row["num_internships"]), (0, 0))

    def test_jobs_are_counted_apart_from_internships_and_courses_are_ignored(self):
        text = JOBS + "Software Engineer\nBeta Corp\nData Analytics MasterClass\nGamma Institute\n"
        fake = FakeGemini(experience=[
            job(), job(role="Software Engineer", company="Beta Corp", is_internship=False),
            job(role="Data Analytics MasterClass", company="Gamma Institute"),
        ])
        row = run(text, fake).row
        self.assertEqual((row["num_experience"], row["num_internships"]), (1, 1))
        self.assertTrue(row["experience_summary"].startswith("Software Engineer at Beta Corp"))
        self.assertNotIn("MasterClass", row["experience_summary"] + row["internship_summary"])

    def test_the_rule_result_is_kept_without_a_usable_answer(self):
        rules = run(JOBS, None).row
        self.assertEqual((rules["num_experience"], rules["num_internships"]), (0, 1))
        for fake in (FakeGemini(error="HTTP 503 after 3 attempts"), FakeGemini(),
                     FakeGemini(experience=[job(role="Chief Wizard", company="Imaginary Corp")])):
            self.assertEqual(run(JOBS, fake).row["internship_summary"], rules["internship_summary"])


class SkillTests(unittest.TestCase):
    def test_skills_missed_by_the_rules_are_added_if_written_in_the_resume(self):
        text = "SUMMARY                 SKILLS\nStudent developer      Django    PostgreSQL\n"
        row = run(text, FakeGemini(skills=["Django", "PostgreSQL", "Kubernetes"])).row
        self.assertTrue({"Django", "PostgreSQL"} <= set(row["tech_skills"].split("; ")))
        self.assertNotIn("Kubernetes", row["tech_skills"])                 # not in the resume


class UnreadablePdfTests(unittest.TestCase):
    def test_gemini_reads_a_pdf_when_ocr_cannot(self):
        fake = FakeGemini(pdf_text=WITH_PROJECTS, projects=TRACKER)
        err = app.ResumeError("empty_text", "No extractable text")
        item = run("x", fake, kind="pdf", _fast_pdf=MagicMock(return_value=("  ", [])), _ocr_pdf=MagicMock(side_effect=err))
        self.assertEqual(item.row["status"], "ok")
        self.assertIn("gemini:text_from_unreadable_pdf", item.row["warnings"])
        self.assertEqual(item.row["gemini_assist"], "text+projects")
        self.assertEqual(item.row["external_projects"], "Expense Tracker")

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
