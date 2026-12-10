"""Ranking candidates against required skills (synthetic rows)."""
import json
import unittest

import app
import jd_ranker
from gemini_fallback import GeminiError
from technology_matcher import TechnologyMatcher

MATCHER = TechnologyMatcher()


def row(phone, **columns):
    return {"phone": phone, "status": "ok", **columns}


class SkillInputTests(unittest.TestCase):
    def test_commas_alternatives_and_unknown_names(self):
        groups, unknown = jd_ranker.parse_skills("python, Django or FastAPI\nZorbo", MATCHER)
        self.assertEqual(groups, [("Python",), ("Django", "FastAPI")])
        self.assertEqual(unknown, ["Zorbo"])

    def test_job_description_splits_must_have_and_good_to_have(self):
        jd = "We need a developer.\nRequirements:\n- Python and Django\n- PostgreSQL\nGood to have:\n- Docker\n"
        must, good = jd_ranker.skills_from_jd(jd, MATCHER)
        self.assertEqual(must, ["Python", "Django", "PostgreSQL"])
        self.assertEqual(good, ["Docker"])


class RankingTests(unittest.TestCase):
    MUST = [("Python",), ("Django", "FastAPI")]

    def test_more_required_skills_rank_first_then_stronger_evidence(self):
        rows = [
            row("one-skill", tech_experience="Python", tech_projects="Python", github_tech_stack="Python"),
            row("listed-only", tech_skills="Python; Django"),
            row("proven", tech_experience="Python; Django", tech_projects="Python; FastAPI"),
        ]
        ranked = jd_ranker.rank(rows, self.MUST, [], MATCHER)
        self.assertEqual([r["phone"] for r in ranked], ["proven", "listed-only", "one-skill"])
        self.assertEqual([r["rank"] for r in ranked], [1, 2, 3])
        self.assertEqual(ranked[1]["only_listed"], "Python, Django")
        self.assertEqual(ranked[2]["missing_skills"], "Django or FastAPI")

    def test_full_evidence_scores_100_and_good_to_have_counts(self):
        full = {c: "Python" for c in ("tech_experience", "tech_projects", "github_tech_stack", "tech_skills")}
        ranked = jd_ranker.rank([row("a", **full, technologies="Python; Docker")], [("Python",)], [("Docker",)], MATCHER)
        self.assertEqual(ranked[0]["score"], 100)
        self.assertEqual(ranked[0]["good_to_have"], "Docker")

    def test_unreadable_resumes_are_left_out_and_empty_cells_are_fine(self):
        rows = [{"phone": "x", "status": "error"}, row("y", tech_skills=float("nan"))]
        ranked = jd_ranker.rank(rows, self.MUST, [], MATCHER)
        self.assertEqual([(r["phone"], r["score"]) for r in ranked], [("y", 0)])

    def test_a_must_have_skill_is_required(self):
        with self.assertRaises(ValueError):
            jd_ranker.rank([], [], [], MATCHER)


class FakeGemini:
    def __init__(self, error=None):
        self.error, self.prompts = error, []

    def generate_json(self, parts, schema):
        self.prompts.append(parts[0]["text"])
        if self.error:
            raise GeminiError(self.error)
        return {"fit_score": 140, "strengths": "s", "gaps": "g", "reason": "r"}


class GeminiReviewTests(unittest.TestCase):
    ROWS = [row("9876543210", resume_link="https://example.com/a", tech_skills="Python",
                experience="Developer. Contact asha@example.com or 9876543210.",
                projects_json=json.dumps({"projects": [
                    {"project_name": "Library Portal", "description": "Books.", "technologies": ["Django"]}]}))]

    def review(self, fake):
        ranked = jd_ranker.rank(self.ROWS, [("Python",)], [], MATCHER)
        return app.review_with_gemini(fake, ranked, self.ROWS, "Python developer")[0]

    def test_review_is_added_and_contact_details_are_not_sent(self):
        fake = FakeGemini()
        reviewed = self.review(fake)
        self.assertEqual((reviewed["gemini_fit"], reviewed["gemini_reason"]), (100, "r"))
        self.assertIn("Library Portal", fake.prompts[0])
        for private in ("9876543210", "asha@example.com", "https://example.com/a"):
            self.assertNotIn(private, fake.prompts[0])

    def test_a_failed_review_keeps_the_candidate(self):
        reviewed = self.review(FakeGemini(error="HTTP 429"))
        self.assertEqual(reviewed["gemini_fit"], "")
        self.assertIn("HTTP 429", reviewed["gemini_reason"])

    def test_saved_results_use_the_project_summary(self):
        self.assertIn("Expense Tracker", jd_ranker.candidate_profile({"projects_summary": "Expense Tracker: Django"}))


class ShortlistTests(unittest.TestCase):
    def test_a_strong_candidate_ranked_lower_by_skills_reaches_the_top(self):
        reviewed = [{"rank": 1, "gemini_fit": 70}, {"rank": 2, "gemini_fit": ""}, {"rank": 3, "gemini_fit": 90},
                    {"rank": 4, "gemini_fit": 70}]
        best = app.shortlist(reviewed, 3)
        self.assertEqual([c["rank"] for c in best], [3, 1, 4])        # ties keep the skill order
        self.assertEqual([c["final_rank"] for c in best], [1, 2, 3])
        self.assertEqual(app.shortlist(reviewed, 4)[-1]["rank"], 2)   # an unreviewed candidate comes last


if __name__ == "__main__":
    unittest.main()
