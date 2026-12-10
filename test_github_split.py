"""Resumes are split by GitHub link while they are read; only the with-link group enters the GitHub analysis."""
import threading
import time
import unittest
from unittest.mock import patch

import app
import github_enricher


def item(profiles, status="ok"):
    row = {c: "" for c in app.ALL_COLUMNS}
    row.update(status=status)
    return app.Processed(row=row, profiles=profiles)


class GithubSplitTests(unittest.TestCase):
    def test_split_and_message(self):
        a, b, c = item(["asha"]), item([]), item([], status="error")
        with_link, without = app.split_by_github_link([a, b, c])
        self.assertEqual((with_link, without), ([a], [b]))
        self.assertEqual(app.github_group_message([a, b, c]),
                         "1 resume(s) with a GitHub link (GitHub analysis runs on these only), 1 without, 1 unreadable")

    def test_only_resumes_with_a_link_reach_the_github_pipeline(self):
        a, b = item(["asha"]), item([])
        seen = []

        def fake(profile_lists, *args, **kwargs):
            seen.extend(profile_lists)
            return [github_enricher.GitHubInfo(profiles=list(pl), status="done", repos_count=3) for pl in profile_lists]

        with patch.object(github_enricher, "analyze_profiles", side_effect=fake):
            app.run_github([b, a])
        self.assertEqual(seen, [["asha"]])                          # the no-link resume never entered the pipeline
        self.assertEqual((a.row["github_status"], a.row["repos_count"]), ("done", 3))
        self.assertEqual(b.row["github_status"], "no_github_profile")
        self.assertIn("No GitHub profile found", b.row["github_notes"])
        self.assertEqual(b.github.status, "no_github_profile")

    def test_no_link_at_all_skips_the_pipeline_entirely(self):
        b = item([])
        with patch.object(github_enricher, "analyze_profiles") as analyse:
            app.run_github([b])
        analyse.assert_not_called()
        self.assertEqual(b.row["github_status"], "no_github_profile")

    def test_group_column_is_set_when_a_resume_is_read(self):
        text = "SKILLS\nPython\nGitHub: https://github.com/ashacoder\n"
        with patch.object(app, "download", return_value=text.encode()):
            with_link = app.process_resume("1", "https://example.com/r.txt", app.SectionDetector())
        self.assertEqual(with_link.row["github_group"], app.GITHUB_WITH_LINK)
        text = "SKILLS\nPython\n"
        with patch.object(app, "download", return_value=text.encode()):
            without = app.process_resume("1", "https://example.com/r.txt", app.SectionDetector())
        self.assertEqual(without.row["github_group"], app.GITHUB_WITHOUT_LINK)


class GithubPipelineTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(github_enricher, "total_rate_limit", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_github_runs_while_later_resumes_are_still_being_read(self):
        entries = [(str(i), f"link{i}") for i in range(6)]
        started: list[float] = []
        reading_done: list[float] = []

        def fake_process(phone, link, *args, **kwargs):
            time.sleep(0.15)                                        # a slow download
            return item(["user" + phone] if int(phone) % 2 == 0 else [])

        def fake_github(batch, *args, **kwargs):
            started.append(time.perf_counter())
            time.sleep(0.05)
            for p in batch:
                p.github = github_enricher.GitHubInfo(profiles=p.profiles, status="done", repos_count=1)
                p.row["github_status"] = "done"
            return batch

        pipeline = app.GitHubPipeline(None, {}, batch_size=1)
        with patch.object(app, "process_resume", side_effect=fake_process), patch.object(app, "run_github", fake_github):
            items = app.run_batch(entries, None, workers=1, on_item=pipeline.add)
            reading_done.append(time.perf_counter())
            pipeline.close()
            pipeline.wait()
        self.assertEqual((pipeline.submitted, pipeline.completed), (3, 3))     # only the 3 resumes with a link
        self.assertGreaterEqual(len(started), 3)
        self.assertLess(started[0], reading_done[0] - 0.3)          # the first batch began long before reading ended
        self.assertEqual([p.row["github_status"] for p in items if p.profiles], ["done"] * 3)

    def test_partial_last_batch_is_flushed_and_resumes_without_a_link_are_ignored(self):
        batches = []
        pipeline = app.GitHubPipeline(None, {}, batch_size=10)
        with patch.object(app, "run_github", lambda batch, *a, **k: batches.append(list(batch))):
            for i in range(3):
                pipeline.add(item(["u%d" % i]))
            pipeline.add(item([]))
            pipeline.add(item(["x"], status="error"))
            pipeline.close()
            pipeline.wait()
        self.assertEqual([len(b) for b in batches], [3])
        self.assertEqual((pipeline.submitted, pipeline.completed), (3, 3))

    def test_a_failing_batch_marks_its_rows_and_the_pipeline_keeps_going(self):
        calls = []

        def fake_github(batch, *args, **kwargs):
            calls.append(len(batch))
            if len(calls) == 1:
                raise RuntimeError("boom")
            for p in batch:
                p.github = github_enricher.GitHubInfo(profiles=p.profiles, status="done")

        first, second = item(["a"]), item(["b"])
        pipeline = app.GitHubPipeline(None, {}, batch_size=1)
        with patch.object(app, "run_github", fake_github):
            pipeline.add(first)
            pipeline.add(second)
            pipeline.close()
            pipeline.wait()
        self.assertEqual(first.row["github_status"], "failed")
        self.assertIn("boom", first.row["github_notes"])
        self.assertEqual(second.github.status, "done")
        self.assertEqual(len(pipeline.errors), 1)

    def test_finish_without_link_fills_the_no_profile_result(self):
        a, b = item([]), item(["x"])
        app.finish_without_link([a, b])
        self.assertEqual(a.row["github_status"], "no_github_profile")
        self.assertIsNone(b.github)                                 # resumes with a link are left to the pipeline

    def test_run_batch_reports_every_finished_resume(self):
        seen = []
        with patch.object(app, "process_resume", side_effect=lambda *a, **k: item([])):
            app.run_batch([("1", "a"), ("2", "b")], None, workers=2, on_item=seen.append)
        self.assertEqual(len(seen), 2)


if __name__ == "__main__":
    unittest.main()
