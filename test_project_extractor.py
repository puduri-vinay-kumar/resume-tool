"""Project splitting on layouts seen in real resumes (synthetic text, no personal data)."""

import unittest

from project_extractor import ProjectExtractor
from technology_matcher import TechnologyMatcher


class ProjectLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ext = ProjectExtractor(TechnologyMatcher())

    def names(self, text):
        return [p.name for p in self.ext.extract(text).projects]

    def test_right_aligned_technology_column(self):
        text = ("Hotel Booking System                          Java 21, Spring Boot, MySQL\n"
                "  • Built room search and booking APIs.\n"
                "Online Quiz Platform                           Spring Boot, React.js, PostgreSQL\n"
                "  • Built timed quizzes with a leaderboard.\n")
        result = self.ext.extract(text)
        self.assertEqual([p.name for p in result.projects], ["Hotel Booking System", "Online Quiz Platform"])
        self.assertIn("MySQL", result.projects[0].technologies)
        self.assertNotIn("MySQL", result.projects[1].technologies)
        self.assertIn("PostgreSQL", result.projects[1].technologies)

    def test_pipe_titles_indented_less_than_bullets(self):
        # The section's first title loses its indent when the section text is trimmed.
        text = ("Career Portal | React.js, Node.js, MongoDB                 2026\n"
                "       • Developed a job portal for seekers and recruiters.\n"
                "  Shopping-App | React.js, CSS                              2026\n"
                "       • Developed a shopping cart.\n"
                "  E-commerce App | React.js, Express.js                     2025\n"
                "       • Implemented catalog and orders.\n")
        self.assertEqual(self.names(text), ["Career Portal", "Shopping-App", "E-commerce App"])

    def test_symbol_font_bullets_are_bullets(self):
        text = ("CarHub — React.js, Node.js, MySQL\n"
                " Built a car service booking platform.\n"
                " To login use this Username: demo, Password: demo.\n"
                "Jobby Portal — React.js, REST API\n"
                " Built job search with filters.\n")
        self.assertEqual(self.names(text), ["CarHub", "Jobby Portal"])

    def test_wrapped_title_and_wrapped_description(self):
        text = ("AI CRM (Python, FastAPI, LangGraph, React, Redux\n"
                "Toolkit)                                          GitHub\n"
                "  • Built a FastAPI backend that logs interactions and keeps separate task boards with login and\n"
                "separate boards for every team member.\n"
                "Luna Assistant (Python, Ollama, Electron)\n"
                "  • Built a local assistant.\n")
        self.assertEqual(self.names(text), ["AI CRM", "Luna Assistant"])

    def test_link_words_removed_from_names(self):
        text = ("MindVault [GitHub] [Live]\n"
                "  • Built a notes app with search.\n\n"
                "ERP System(GitHub: https://github.com/example/erp)\n"
                "  • Built inventory and billing modules.\n\n"
                "Chat Application with RAG GitHub          Python, FastAPI, ChromaDB\n"
                "  • Built a document chatbot.\n")
        self.assertEqual(self.names(text), ["MindVault", "ERP System", "Chat Application with RAG"])

    def test_link_only_and_highlight_lines_are_not_projects(self):
        text = ("Movie Production AI\n"
                "Live Demo\n"
                "  • Built a script analysis tool.\n"
                "Highlights\n"
                "  • Reduced latency by 40%.\n")
        self.assertEqual(self.names(text), ["Movie Production AI"])

    def test_one_line_projects_with_their_own_links(self):
        text = ("Additional Projects\n"
                "● Airline Booking System — Python, MySQL — GitHub\n"
                "● Super App — Personalized Dashboard — React, Node.js — GitHub | Live Demo\n")
        result = self.ext.extract(text)
        self.assertEqual([p.name for p in result.projects],
                         ["Airline Booking System", "Super App — Personalized Dashboard"])
        self.assertIn("MySQL", result.projects[0].technologies)
        self.assertIn("Node.js", result.projects[1].technologies)

    def test_technology_line_is_not_a_project(self):
        text = ("StayNexus [GitHub]\n"
                " Spring Boot | REST APIs | PostgreSQL | JWT\n"
                " – Architected a rental backend with 10+ REST APIs.\n"
                "Expense Tracker\n"
                " WebSocket                                                 2024–25\n"
                " – Built live expense sync.\n")
        self.assertEqual(self.names(text), ["StayNexus", "Expense Tracker"])

    def test_technologies_glued_to_the_name(self):
        text = ("AI-Powered Quiz Generator React.js, FastAPI, Python, PostgreSQL\n"
                "  • Generates quizzes from PDFs.\n\n"
                "Student Management System (Core Java, MySQL, JDBC)\n"
                "  • CRUD for student records.\n")
        self.assertEqual(self.names(text), ["AI-Powered Quiz Generator", "Student Management System"])

    def test_following_section_headings_are_not_projects(self):
        text = ("Hotel Booking System | Java, Spring Boot\n"
                "  • Built room search APIs.\n"
                "Online Quiz Platform | React.js, PostgreSQL\n"
                "  • Built timed quizzes.\n"
                "INTERESTS, HOBBIES\n"
                "  Cricket, Chess, Travelling\n"
                "EDUCATION\n"
                "  B.Tech Computer Science, CGPA 8.2\n")
        result = self.ext.extract(text)
        self.assertEqual([p.name for p in result.projects], ["Hotel Booking System", "Online Quiz Platform"])
        self.assertNotIn("Chess", result.projects[1].description)

    def test_role_and_technology_labels_stay_with_their_project(self):
        text = ("E-Commerce Web Platform\n"
                "Developer\n"
                "  • Built the catalogue and checkout.\n"
                "Technologies / Tools Used\n"
                "  React.js, Node.js, MongoDB\n\n"
                "Online Code Judge\n"
                "Developer\n"
                "  • Built a sandboxed judge.\n"
                "Technologies / Tools Used\n"
                "  Spring Boot, Docker\n")
        result = self.ext.extract(text)
        self.assertEqual([p.name for p in result.projects], ["E-Commerce Web Platform", "Online Code Judge"])
        self.assertIn("MongoDB", result.projects[0].technologies)
        self.assertIn("Docker", result.projects[1].technologies)

    def test_stray_labels_dates_and_grades_are_dropped(self):
        text = ("CGPA\n"
                "Real Estate Web Application | React.js, Node.js\n"
                "  • Built property listings.\n"
                "Live Demo\n"
                "Feb\n"
                "Weather App | JavaScript, HTML\n"
                "  • Built a forecast page.\n")
        self.assertEqual(self.names(text), ["Real Estate Web Application", "Weather App"])

    def test_a_bare_technology_list_is_not_a_project_title(self):
        text = ("AI Code Reviewer\n"
                "React.js, Node.js, Express.js, MongoDB, JWT Authentication, REST APIs\n"
                "  • Reviews pull requests with an LLM.\n"
                "Land Classification\n"
                "Python, Scikit-learn, OpenCV, NumPy, Pandas, QGIS, PCA\n"
                "  • Classified satellite imagery.\n")
        self.assertEqual(self.names(text), ["AI Code Reviewer", "Land Classification"])

    def test_real_titles_that_start_with_label_words_are_kept(self):
        text = ("Developer Portfolio — HTML5\n"
                "  • Built a personal site.\n"
                "Skills Tracker | React.js, Firebase\n"
                "  • Tracks learning goals.\n")
        self.assertEqual(self.names(text), ["Developer Portfolio", "Skills Tracker"])


if __name__ == "__main__":
    unittest.main()
