"""Role types, and running resume analysis, GitHub analysis and ranking independently (no network)."""
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

import app
import gemini_fallback
import github_enricher
import jd_ranker
from technology_matcher import TechnologyMatcher

# The real app with downloads and GitHub replaced; records which steps ran.
SCRIPT = '''
import builtins, app, gemini_fallback, github_enricher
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
                             (gemini_fallback, "from_environment"), (github_enricher, "total_rate_limit")):
            self.addCleanup(setattr, module, name, getattr(module, name))

    def paste_resume(self, at):
        at.text_area(key="pasted").input("9876501234, https://example.com/r.txt").run()

    def test_changing_the_role_leaves_the_github_choice_alone(self):
        at = open_app()
        for choice in (True, False):
            tick(at, "GitHub analysis").set_value(choice).run()
            for role in jd_ranker.ROLE_TYPES:
                at.selectbox(key="role_type").select(role).run()
                self.assertEqual(tick(at, "GitHub analysis").value, choice, role)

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


class GitHubInputTests(unittest.TestCase):
    def test_lines_with_or_without_phone(self):
        entries = app.parse_github_lines("9876501234, github.com/asha\nhttps://github.com/ravi/repo\nnot a link")
        items = app.github_items(entries)
        self.assertEqual([i.profiles for i in items], [["asha"], ["ravi"], []])
        self.assertEqual([i.row["status"] for i in items], ["ok", "ok", "error"])
        self.assertEqual(items[0].row["phone"], "9876501234")

    def test_a_results_file_keeps_its_resume_columns(self):
        frame = pd.DataFrame([{"phone": "1", "github_profile": "https://github.com/asha", "tech_skills": "SQL",
                               "project_names": "Expense Tracker"}])
        item = app.items_from_results(frame)[0]
        self.assertEqual((item.profiles, item.row["status"], item.row["tech_skills"]), (["asha"], "ok", "SQL"))
        self.assertEqual(item.project_result["projects"][0]["project_name"], "Expense Tracker")


class RoleRankingTests(unittest.TestCase):
    ROWS = [{"phone": "code", "github_tech_stack": "AWS", "tech_skills": ""},
            {"phone": "certified", "tech_certifications": "AWS", "tech_skills": ""}]

    def rank(self, role, **changes):
        matcher = TechnologyMatcher()
        return jd_ranker.rank(self.ROWS, [("AWS",)], [], matcher, {**jd_ranker.ROLE_TYPES[role], **changes})

    def test_certifications_count_more_for_cloud_roles(self):
        self.assertEqual(self.rank("Cloud (AWS / Azure / GCP)")[0]["phone"], "certified")

    def test_github_is_ignored_when_left_out(self):
        first, second = self.rank("Software / Data / AI-ML", github=0)
        self.assertEqual((first["phone"], second["must_have_matched"], second["in_github"]),
                         ("certified", "0 of 1", ""))

    def test_github_counts_for_software_roles(self):
        self.assertEqual(self.rank("Software / Data / AI-ML")[0]["phone"], "code")

    def test_github_can_be_left_out_of_the_gemini_profile(self):
        row = {"tech_skills": "SQL", "github_tech_stack": "React"}
        self.assertIn("React", jd_ranker.candidate_profile(row))
        self.assertNotIn("React", jd_ranker.candidate_profile(row, include_github=False))


if __name__ == "__main__":
    unittest.main()
