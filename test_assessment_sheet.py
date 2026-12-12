"""Assessment results from the placement sheet: reading the three tabs and adding them to a ranking (no network)."""
import unittest

import assessment_sheet as sheet

COMPETENCY = [
    ["User ID", "Student  Mobile Number", "C1  Programming with Problem Solving (DSA)", "", "", "",
     "C2  Frontend Development", "", "", "", "C2  Frontend Development interview date"],
    ["", "", "Overall Score (out of 100)", "Verdict Band", "Clearance Status", "Levels",
     "Overall Score (out of 100)", "Verdict Band", "Clearance Status", "Levels"],
    ["u1", "9000000001", "80", "Strong Hire", "Cleared", "L4", "60", "Low Hire", "Cleared", "L2"],
    ["u2", "9000000002", "", "", "", "", "90", "Strong Hire", "Cleared", "L4"],
    ["u3", "9000000003", "20", "Reject", "Not Cleared", "Below L2"],
]
MAIN = [
    ["User ID", "Student  Mobile Number", "TR1 Status", "TR2 Status"],
    ["u1", "+91 90000 00001", "Cleared", "-"],
    ["u2", "9000000002", "Cleared", "Not cleared"],
]
OLD = [
    ["User ID", "Mobile Number", "Bucket", "overall_candidate_score", "Coding Exam user score"],
    ["u4", "9000000004", "Bucket - B", "55.5", "7"],
    ["u1", "9000000001", "Bucket - A", "91.2", "#N/A"],
]


def result(phone, matched=2, score=50.0):
    return {"rank": 0, "phone": phone, "score": score, "must_have_matched": f"{matched} of 2"}


class ParseTests(unittest.TestCase):
    def setUp(self):
        self.people = sheet.parse(COMPETENCY, MAIN, OLD)

    def test_each_tab_adds_to_the_same_person(self):
        record = self.people["9000000001"]
        self.assertEqual(record["levels"], {"DSA": ("L4", "Strong Hire"), "Frontend": ("L2", "Low Hire")})
        self.assertEqual(record["tr"], {"TR1": "Cleared"})                  # "-" means no result
        self.assertEqual((record["bucket"], record["score"]), ("Bucket - A", ""))

    def test_the_score_is_the_coding_exam_one_not_the_overall_one(self):
        self.assertEqual(self.people["9000000004"]["score"], "7")

    def test_the_subheading_row_and_blank_areas_are_not_results(self):
        self.assertEqual(list(self.people["9000000002"]["levels"]), ["Frontend"])
        self.assertEqual(self.people["9000000003"]["levels"], {"DSA": ("Below L2", "Reject")})

    def test_a_renamed_column_is_reported(self):
        with self.assertRaisesRegex(sheet.SheetError, "bucket"):
            sheet.parse(COMPETENCY, MAIN, [["Mobile Number", "Group"]])

    def test_phone_formats(self):
        for value in ("9000000001", "+91 90000-00001", '="9000000001"', "919000000001.0"):
            self.assertEqual(sheet.phone_key(value), "9000000001", value)
        self.assertEqual(sheet.phone_key("12345"), "")


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self.people = sheet.parse(COMPETENCY, MAIN, OLD)

    def order(self, results, skills):
        return [r["phone"] for r in sheet.apply(results, self.people, sheet.areas_for(skills))]

    def test_the_level_in_the_area_the_job_needs_breaks_ties(self):
        results = [result("9000000009", score=70), result("9000000001"), result("9000000002")]
        self.assertEqual(self.order(results, [("React",)]), ["9000000002", "9000000001", "9000000009"])
        self.assertEqual(self.order(results, [("Data Structures and Algorithms",)])[0], "9000000001")

    def test_more_must_have_skills_still_come_first(self):
        results = [result("9000000009", matched=2), result("9000000002", matched=1)]
        self.assertEqual(self.order(results, [("React",)]), ["9000000009", "9000000002"])

    def test_levels_do_not_count_for_other_jobs(self):
        results = [result("9000000009", score=70), result("9000000002")]
        self.assertEqual(sheet.areas_for([("Selenium",)]), [])
        self.assertEqual(self.order(results, [("Selenium",)]), ["9000000009", "9000000002"])

    def test_columns_and_ranks(self):
        first, second = sheet.apply([result("9000000002"), result("9000000009")], self.people, ["Frontend"])
        self.assertEqual((first["rank"], first["competency_levels"], first["tr_status"]),
                         (1, "Frontend L4 (Strong Hire)", "TR1 Cleared, TR2 Not Cleared"))
        self.assertEqual([second[c] for c in sheet.COLUMNS], ["", "", "", ""])


if __name__ == "__main__":
    unittest.main()
