"""GitHub profile detection from resume text, and the fallback to the next candidate (synthetic data only)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import analyzer
import app
import github_enricher
from github_profile import find_profile_candidates


def usernames(text, links=(), name=""):
    return find_profile_candidates(text, links, name).usernames


class ProfileDetectionTests(unittest.TestCase):
    def test_location_after_the_github_label_is_not_a_username(self):
        text = "Jane Doe\nGitHub: Mumbai, Maharashtra | jane@example.com\nSummary\nBuilder of things.\n"
        self.assertNotIn("Mumbai", usernames(text))

    def test_year_after_the_github_label_is_not_a_username(self):
        text = "Jane Doe\nGitHub: 2026 | Portfolio\nSummary\nBuilder of things.\n"
        search = find_profile_candidates(text)
        self.assertNotIn("2026", search.usernames)

    def test_numeric_profile_url_is_rejected_with_a_reason(self):
        search = find_profile_candidates("see https://github.com/2026 for code")
        self.assertEqual(search.usernames, [])
        self.assertIn("2026", [raw for raw, _ in search.rejected])

    def test_real_profile_wins_over_a_year(self):
        text = ("Prem Jaiswal\nGitHub: 2026\nProjects\nChat app https://github.com/premjaiswal/chat-app\n")
        self.assertEqual(usernames(text, name="Prem Jaiswal"), ["premjaiswal"])

    def test_normal_usernames_are_still_found(self):
        self.assertEqual(usernames("GitHub: jane-doe99\nSummary\nx"), ["jane-doe99"])
        self.assertEqual(usernames("https://github.com/asha-rao92"), ["asha-rao92"])
        self.assertEqual(usernames("Code: github.com/a1b2c3d4"), ["a1b2c3d4"])

    def test_a_username_that_is_a_city_still_works_as_a_profile_link(self):
        # A hyperlink or URL is explicit evidence; only free text after "GitHub:" is guessed at.
        self.assertEqual(usernames("Profile: https://github.com/Mumbai"), ["Mumbai"])


def info(user, status="done", repos=0, notes=()):
    return github_enricher.GitHubInfo(profiles=[user], status=status, repos_count=repos, notes=list(notes),
                                      tech_stack=["Python"] if repos else [])


class EmptyAccountFallbackTests(unittest.TestCase):
    def run_profiles(self, rounds, profiles):
        calls = []

        def fake_round(profile_lists, *args, **kwargs):
            calls.append([pl[0] for pl in profile_lists])
            return [rounds[pl[0]] for pl in profile_lists]

        with patch.object(github_enricher, "_analyze_round", side_effect=fake_round):
            return github_enricher.analyze_profiles([profiles]), calls

    def test_account_without_repositories_falls_back_to_the_next_candidate(self):
        infos, calls = self.run_profiles({"2026": info("2026", repos=0), "premjaiswal": info("premjaiswal", repos=12)},
                                         ["2026", "premjaiswal"])
        self.assertEqual(calls, [["2026"], ["premjaiswal"]])
        self.assertEqual(infos[0].profiles, ["premjaiswal"])
        self.assertEqual(infos[0].repos_count, 12)
        self.assertIn("has no public repositories", infos[0].notes[0])

    def test_first_account_is_kept_when_the_next_one_is_no_better(self):
        infos, _ = self.run_profiles({"a": info("a", repos=0), "b": info("b", status="failed", repos=None,
                                                                         notes=["b: not found"])}, ["a", "b"])
        self.assertEqual(infos[0].profiles, ["a"])
        self.assertEqual(infos[0].status, "done")

    def test_account_with_repositories_is_not_replaced(self):
        infos, calls = self.run_profiles({"a": info("a", repos=3), "b": info("b", repos=9)}, ["a", "b"])
        self.assertEqual(calls, [["a"]])
        self.assertEqual(infos[0].profiles, ["a"])

    def test_missing_account_still_falls_back(self):
        infos, _ = self.run_profiles({"ghost": info("ghost", status="failed", repos=None, notes=["ghost: not found"]),
                                      "real": info("real", repos=4)}, ["ghost", "real"])
        self.assertEqual(infos[0].profiles, ["real"])
        self.assertIn("was not found on GitHub", infos[0].notes[0])



def quota_reply(status, remaining=0, limit=5000, reset=0):
    reply = MagicMock()
    reply.status_code = status
    reply.json.return_value = {"resources": {"core": {"limit": limit, "remaining": remaining, "reset": reset}}}
    return reply


class TotalRateLimitTests(unittest.TestCase):
    def test_quota_is_the_sum_of_every_usable_token(self):
        replies = {"Bearer a": quota_reply(200, 10, reset=1000), "Bearer b": quota_reply(200, 4000, reset=2000),
                   "Bearer c": quota_reply(401)}
        credentials = analyzer.GitHubCredentials(("a", "b", "c"))
        with patch.object(github_enricher.requests, "get",
                          side_effect=lambda url, **kw: replies[kw["headers"]["Authorization"]]):
            rate = github_enricher.total_rate_limit(credentials)
        self.assertEqual((rate.limit, rate.remaining, rate.reset, rate.authenticated), (10000, 4010, 1000, True))
        self.assertGreater(rate.budget(), 4000)        # the first token alone would allow only a handful of profiles

    def test_exhausted_first_token_does_not_block_the_batch(self):
        replies = {"Bearer a": quota_reply(200, 0, reset=1000), "Bearer b": quota_reply(200, 5000, reset=2000)}
        credentials = analyzer.GitHubCredentials(("a", "b"))
        with patch.object(github_enricher.requests, "get",
                          side_effect=lambda url, **kw: replies[kw["headers"]["Authorization"]]):
            self.assertEqual(github_enricher.total_rate_limit(credentials).remaining, 5000)

    def test_unreadable_quota_is_none(self):
        credentials = analyzer.GitHubCredentials(("a", "b"))
        with patch.object(github_enricher.requests, "get", side_effect=OSError("offline")):
            self.assertIsNone(github_enricher.total_rate_limit(credentials))

    def test_a_single_token_uses_the_ordinary_check(self):
        credentials = analyzer.GitHubCredentials(("only",))
        sentinel = github_enricher.RateLimit(5000, 42, 7, True)
        with patch.object(github_enricher, "rate_limit_status", return_value=sentinel) as check:
            self.assertIs(github_enricher.total_rate_limit(credentials), sentinel)
        check.assert_called_once()


class SkippedGitHubTests(unittest.TestCase):
    def test_rows_with_a_profile_get_a_visible_reason(self):
        with_profile = SimpleNamespace(profiles=["alice"], row={"status": "ok", "github_status": "", "github_notes": ""})
        without = SimpleNamespace(profiles=[], row={"status": "ok", "github_status": "", "github_notes": ""})
        unread = SimpleNamespace(profiles=["bob"], row={"status": "error", "github_status": "", "github_notes": ""})
        app.mark_github_skipped([with_profile, without, unread], "GitHub analysis not run: paused")
        self.assertEqual(with_profile.row["github_status"], "skipped")
        self.assertIn("paused", with_profile.row["github_notes"])
        self.assertEqual(without.row["github_status"], "")
        self.assertEqual(unread.row["github_status"], "")

if __name__ == "__main__":
    unittest.main()
