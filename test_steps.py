"""Running resume analysis, GitHub analysis and ranking independently (no network)."""
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import pandas as pd
from streamlit.testing.v1 import AppTest

import app
import assessment_sheet
import gemini_fallback
import github_enricher
import jd_ranker
from technology_matcher import TechnologyMatcher

# The real app with downloads and GitHub replaced; records which steps ran.
SCRIPT = '''
import builtins, app, assessment_sheet, gemini_fallback, github_enricher
assessment_sheet.settings = lambda secrets=None: None      # never read the real sheet
builtins.EVENTS = []
def download(url):
    builtins.EVENTS.append("resume")
    return b"Ravi Kumar\\nGitHub: https://github.com/ravikumar-dev42\\nSkills\\nPython, SQL\\n"
def run_github(items, *args, **kwargs):
    for p in items:
        if p.profiles:
            builtins.EVENTS.append("github " + p.profiles[0])
        p.github = github_enricher.GitHubInfo(
            profiles=p.profiles, status="done" if p.profiles else "no_github_profile", tech_stack=["Python"])
        p.row.update(p.github.columns())
    return items
app.download, app.run_github = download, run_github
github_enricher.total_rate_limit = lambda c: None
gemini_fallback.from_environment = lambda secrets=None: None
app._github_tokens = lambda secrets, manual: {"test": "token"}
app.main()
'''


def open_app():
    return AppTest.from_string(SCRIPT, default_timeout=120).run()


def tick(at, label):
    return next(c for c in at.checkbox if c.label == label)


def events():
    import builtins
    return builtins.EVENTS


def run_button(at):
    return next(b for b in at.button if b.label == "Run")


class StepTests(unittest.TestCase):
    def setUp(self):
        # the script replaces these in the imported modules: put them back for the other tests
        for module, name in ((app, "download"), (app, "run_github"), (app, "_github_tokens"),
                             (gemini_fallback, "from_environment"), (github_enricher, "total_rate_limit"),
                             (assessment_sheet, "settings")):
            self.addCleanup(setattr, module, name, getattr(module, name))
        # progress saved by a test run must not be the user's, nor carry over between tests
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.outputs = os.path.join(folder.name, "outputs")
        env = patch.dict(os.environ, {"RESUME_PROGRESS_DIR": folder.name, "RESUME_OUTPUT_DIR": self.outputs})
        env.start()
        self.addCleanup(env.stop)

    def test_the_placement_step_is_off_unless_ticked(self):
        self.assertFalse(tick(open_app(), "Map placement data").value)

    def paste_resume(self, at):
        at.text_area(key="pasted").input("9876501234, https://example.com/r.txt").run()

    def test_resume_analysis_alone(self):
        at = open_app()
        tick(at, "GitHub analysis").uncheck().run()
        self.paste_resume(at)
        run_button(at).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(events(), ["resume"])

    def test_both_steps_together(self):
        at = open_app()
        self.paste_resume(at)
        run_button(at).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(events(), ["resume", "github ravikumar-dev42"])

    def test_each_run_saves_its_results(self):
        at = open_app()
        self.paste_resume(at)
        run_button(at).click().run()
        self.assertEqual(sorted(os.path.splitext(f)[1] for f in os.listdir(self.outputs)), [".csv", ".xlsx"])
        saved = next(f for f in os.listdir(self.outputs) if f.endswith(".csv"))
        frame = pd.read_csv(os.path.join(self.outputs, saved), dtype=str)
        self.assertEqual(list(frame["phone"]), ["9876501234"])

    def test_skipping_github_reads_the_resumes_without_it(self):
        at = open_app()
        self.paste_resume(at)
        at.session_state["auto_run"] = True                 # what the skip button sets while resumes are read
        tick(at, "GitHub analysis").uncheck().run()
        self.assertFalse(at.exception)
        self.assertEqual(events(), ["resume"])
        self.assertEqual(len(at.session_state["items"]), 1)

    def test_github_alone_from_pasted_links(self):
        at = open_app()
        tick(at, "Resume analysis").uncheck().run()
        at.text_area(key="github_pasted").input("9876501234, https://github.com/ravikumar-dev42").run()
        run_button(at).click().run()
        self.assertFalse(at.exception)
        self.assertEqual(events(), ["github ravikumar-dev42"])
        self.assertEqual(at.session_state["items"][0].row["github_tech_stack"], "Python")

    def test_ranking_alone_needs_no_run_button(self):
        at = open_app()
        tick(at, "Resume analysis").uncheck().run()
        tick(at, "GitHub analysis").uncheck().run()
        tick(at, "Rank candidates").check().run()
        self.assertFalse(at.exception)
        self.assertNotIn("Run", [b.label for b in at.button])
        self.assertTrue(any("Upload a results CSV" in i.value for i in at.info))

    def test_ranking_shows_only_the_top_n(self):
        at = open_app()
        tick(at, "GitHub analysis").uncheck().run()
        tick(at, "Rank candidates").check().run()
        at.text_area(key="pasted").input(
            "\n".join(f"98765012{i:02d}, https://example.com/{i}.txt" for i in range(5))).run()
        run_button(at).click().run()
        at.text_area(key="run_must").input("Python").run()
        at.number_input(key="run_wanted").set_value(2).run()
        self.assertFalse(at.exception)
        ranking = next(d.value for d in at.dataframe if "must_have_matched" in d.value.columns)
        self.assertEqual(len(ranking), 2)


class PlacementStepTests(unittest.TestCase):
    SCRIPT = '''
import app, assessment_sheet, pandas as pd, streamlit as st
assessment_sheet.settings = lambda secrets=None: ("id", "key")
assessment_sheet.load = lambda *a: {"9000000001": {"levels": {"Frontend": ("L4", "Strong Hire")}, "bucket": "Bucket - A"}}
app.render_map_step(st, pd.DataFrame([{"phone": "9000000001"}, {"phone": "9000000002"}]))
'''

    def setUp(self):
        for name in ("settings", "load"):
            self.addCleanup(setattr, assessment_sheet, name, getattr(assessment_sheet, name))

    def test_placement_data_is_added_without_ranking(self):
        at = AppTest.from_string(self.SCRIPT, default_timeout=120).run()
        self.assertEqual(list(at.exception), [])
        table = at.dataframe[0].value
        self.assertEqual(list(table["competency_levels"]), ["Frontend L4 (Strong Hire)", ""])
        self.assertEqual(list(table["bucket"]), ["Bucket - A", ""])


class PauseTests(unittest.TestCase):
    def test_an_interrupted_run_starts_no_more_resumes(self):
        read, release = [], threading.Event()

        def download(url):
            read.append(url)
            if len(read) > 1:
                release.wait(5)
            return b"Asha\nSKILLS\nPython\n"

        def paused(done, total):
            release.set()
            raise KeyboardInterrupt

        entries = [("", f"https://example.com/{i}.txt") for i in range(6)]
        with patch.object(app, "download", download), self.assertRaises(KeyboardInterrupt):
            app.run_batch(entries, app.SectionDetector(), 1, progress_cb=paused)
        self.assertLess(len(read), len(entries))

    def test_an_unfinished_run_offers_to_resume(self):
        at = AppTest.from_string("import app\napp.main()\n", default_timeout=120)
        at.session_state["run_unfinished"] = True
        at.session_state["run_done"] = (3, 10)
        at.run()
        self.assertEqual(list(at.exception), [])
        self.assertIn("Resume", [b.label for b in at.button])
        self.assertTrue(any("Paused after 3 of 10" in w.value for w in at.warning))


class ResumeCategoryTests(unittest.TestCase):
    def test_projects_are_categorised_and_counted(self):
        projects = [SimpleNamespace(technologies=t) for t in (
            ["MongoDB", "React", "Node.js"], ["MongoDB", "React", "Node.js", "LLM"],
            ["Python", "Machine Learning", "Pandas"], ["Java"])]
        self.assertEqual(app.count_resume_categories(projects),
                         "MERN (2); AI/ML (1); GenAI / LLM (1); Other (1)")
        self.assertEqual(app.count_resume_categories([]), "")
        self.assertEqual(app.resume_categories(["Power BI"]), ["Data Analysis"])


class GitHubInputTests(unittest.TestCase):
    def test_lines_with_or_without_phone(self):
        entries = app.parse_github_lines("9876501234, github.com/asha\nhttps://github.com/ravi/repo\nnot a link")
        items = app.github_items(entries)
        self.assertEqual([i.profiles for i in items], [["asha"], ["ravi"], []])
        self.assertEqual([i.row["status"] for i in items], ["ok", "ok", "error"])
        self.assertEqual(items[0].row["phone"], "9876501234")

    def test_a_results_file_keeps_its_resume_columns(self):
        frame = pd.DataFrame([{"phone": "1", "github_profile": "https://github.com/asha", "tech_skills": "SQL",
                               "external_projects": "Expense Tracker"}])
        item = app.items_from_results(frame)[0]
        self.assertEqual((item.profiles, item.row["status"], item.row["tech_skills"]), (["asha"], "ok", "SQL"))
        self.assertEqual(item.project_result["projects"][0]["project_name"], "Expense Tracker")


class RankingWeightTests(unittest.TestCase):
    ROWS = [{"phone": "code", "github_tech_stack": "AWS", "tech_skills": ""},
            {"phone": "certified", "tech_certifications": "AWS", "tech_skills": ""}]

    def rank(self, **changes):
        matcher = TechnologyMatcher()
        return jd_ranker.rank(self.ROWS, [("AWS",)], [], matcher, {**jd_ranker.DEFAULT_WEIGHTS, **changes})

    def test_github_counts_more_than_a_certification_by_default(self):
        self.assertEqual([r["phone"] for r in self.rank()], ["code", "certified"])

    def test_certifications_can_be_given_more_weight(self):
        self.assertEqual(self.rank(certifications=25)[0]["phone"], "certified")

    def test_github_is_ignored_when_left_out(self):
        first, second = self.rank(github=0)
        self.assertEqual((first["phone"], second["must_have_matched"], second["in_github"]),
                         ("certified", "0 of 1", ""))

    def test_github_can_be_left_out_of_the_gemini_profile(self):
        row = {"tech_skills": "SQL", "github_tech_stack": "React"}
        self.assertIn("React", jd_ranker.candidate_profile(row))
        self.assertNotIn("React", jd_ranker.candidate_profile(row, include_github=False))


if __name__ == "__main__":
    unittest.main()
