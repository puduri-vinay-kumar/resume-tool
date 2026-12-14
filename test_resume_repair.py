"""Unreliable PDF text layers are read with OCR, and resume repository links identify project repositories."""
import pickle
import unittest
from unittest.mock import MagicMock, patch
from unittest import mock

import app
from project_repo_matcher import match_projects

FULL = "Skills\nPython, SQL\n" * 60


def repo(name):
    return {"repository": f"someone/{name}", "url": f"https://github.com/someone/{name}", "technologies": []}


def match(title, name, linked=False):
    links = [f"https://github.com/someone/{name}"] if linked else []
    project = {"project_name": title, "description": "", "technologies": [], "links": []}
    return match_projects([project], [repo(name)], resume_links=links)[0]


class PdfTextRepairTests(unittest.TestCase):
    def repair(self, text, ocr):
        with mock.patch.object(app, "_ocr_pdf", return_value=ocr) as run:
            return app._repair_pdf_text(b"pdf", text), run.called

    def test_normal_text_is_kept_without_running_ocr(self):
        (text, warning), ran = self.repair(FULL + "Py\u200bthon", "other")
        self.assertEqual((text, warning, ran), (FULL + "Python", "", False))

    def test_a_scrambled_text_layer_is_replaced(self):
        (text, warning), _ = self.repair(FULL + "\u200b\u200c\u200d" * 300, FULL)
        self.assertEqual((text, warning), (FULL, "ocr:text_layer_was_scrambled"))

    def test_a_resume_that_is_mostly_a_picture_is_read(self):
        (text, warning), _ = self.repair("Certifications\nPython basics", FULL)
        self.assertEqual((text, warning), (FULL, "ocr:text_was_mostly_in_images"))

    def test_a_short_resume_is_kept_when_ocr_finds_no_more(self):
        (text, warning), _ = self.repair("Skills\nPython", "Skills Python")
        self.assertEqual((text, warning), ("Skills\nPython", ""))

    def test_text_is_kept_when_ocr_is_unavailable(self):
        with mock.patch.object(app, "_ocr_pdf", side_effect=app.ResumeError("ocr", "no")):
            self.assertEqual(app._repair_pdf_text(b"pdf", "Py\u200bthon"), ("Python", ""))


class SideColumnSkillTests(unittest.TestCase):
    def test_the_whole_one_per_line_list_is_taken_up_to_the_next_heading(self):
        text = "SUMMARY\nDeveloper\nSKILLS\nPython\nSQL\nDSA\nReact.js\nEDUCATION\nB.Tech Java\n"
        self.assertEqual(app._skills_block(text).split(), ["Python", "SQL", "DSA", "React.js"])

    def test_no_skills_heading_gives_nothing(self):
        self.assertEqual(app._skills_block("I have good communication skills\nPython\n"), "")


class ProjectRepositoryTests(unittest.TestCase):
    def test_subtitle_does_not_hide_the_repository(self):
        result = match("SkillMarket – Skill & Career Analysis Platform", "Skill-Market")
        self.assertEqual(result["repository_name"], "someone/Skill-Market")
        self.assertNotEqual(result["confidence"], "no_match")

    def test_a_linked_repository_needs_only_a_distinctive_word(self):
        title = "Aegis DataOps – Data Engineering Platform"
        self.assertEqual(match(title, "aegis-ai-fullstack")["confidence"], "no_match")
        self.assertEqual(match(title, "aegis-ai-fullstack", linked=True)["confidence"], "high")

    def test_a_link_does_not_attach_an_unrelated_project(self):
        self.assertEqual(match("AI Mock Interview Platform", "AI-Resume-Analyzer", linked=True)["confidence"], "no_match")

    def test_shared_generic_words_are_not_enough_even_when_linked(self):
        self.assertEqual(match("Zomato Insights Dashboard", "Covid-19-Dashboard", linked=True)["confidence"], "no_match")

    def test_links_are_collected_from_hyperlinks_and_text(self):
        found = app._repository_links("code: github.com/a/one.", ["https://github.com/a/two.git", "https://github.com/a"])
        self.assertEqual(found, ["https://github.com/a/two.git", "https://github.com/a/one"])


class ReloadedCodeTests(unittest.TestCase):
    def test_pdf_reading_survives_a_worker_that_rejects_the_function(self):
        pool = MagicMock()
        pool.submit.return_value.result.side_effect = pickle.PicklingError("it's not the same object")
        with patch.object(app, "_get_parse_pool", return_value=pool):
            self.assertEqual(app._in_worker(str.upper, "resume"), "RESUME")
        self.assertFalse(app._parse_pool_broken)

if __name__ == "__main__":
    unittest.main()
