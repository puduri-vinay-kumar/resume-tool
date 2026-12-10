import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import requests

import analyzer
import app
import github_enricher


REPO = {"id": 21, "full_name": "alice/demo", "name": "demo", "default_branch": "release/main",
        "size": 10, "language": "Python", "html_url": "https://github.com/alice/demo"}
API_URL = "https://api.github.com/repos/alice/demo/git"


def response(content, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = content if isinstance(content, bytes) else json.dumps(content).encode("utf-8")
    return result


def blob(path, sha, size=25):
    return {"path": path, "sha": sha, "size": size, "mode": "100644", "type": "blob"}


class GitHubAPIScanTests(unittest.TestCase):
    def test_app_detects_evidence_without_git_and_reuses_cache_in_clone_mode(self):
        tree = {"truncated": False, "tree": [
            blob(".github/workflows/test.yml", "workflow"),
            blob("app.py", "source"),
            blob("requirements.txt", "manifest"),
            blob("node_modules/package.json", "ignored"),
            blob("large.py", "large", size=analyzer.MAX_CODE_SIZE + 1),
        ]}
        responses = {f"{API_URL}/trees/release%2Fmain": response(tree),
                     f"{API_URL}/blobs/manifest": response(b"fastapi==1.0\n"),
                     f"{API_URL}/blobs/source": response(b"from fastapi import FastAPI\n")}
        item = app.Processed({"status": "ok"}, profiles=["alice"])

        with tempfile.TemporaryDirectory() as folder:
            cache = analyzer.Cache(str(Path(folder) / "cache.json"))
            with patch.object(analyzer, "Cache", return_value=cache), \
                 patch.object(analyzer, "list_repositories", return_value=[REPO]), \
                 patch.object(analyzer, "git") as git, \
                 patch.object(requests.Session, "get", side_effect=lambda url, **_: responses[url]) as get:
                app.run_github([item], token="test-token", scan_method="api")
                self.assertIsNotNone(item.github)
                self.assertEqual(item.github.analysis_metrics["api_requests"], 3)
                self.assertEqual(item.github.analysis_metrics["git_clones_avoided"], 1)
                self.assertEqual(get.call_count, 3)
                self.assertEqual(get.call_args_list[0].kwargs["params"], {"recursive": "1"})
                for call in get.call_args_list:
                    self.assertEqual(call.kwargs["headers"]["Authorization"], "Bearer test-token")
                self.assertEqual(get.call_args.kwargs["headers"]["Accept"], "application/vnd.github.raw+json")

                self.assertEqual(set(item.github.tech_stack), {"FastAPI", "GitHub Actions", "Python"})
                evidence = json.loads(item.row["github_evidence_details"])
                self.assertEqual(
                    {(entry["path"], entry["type"], entry["strength"]) for entry in evidence
                     if entry["technology"] == "FastAPI"},
                    {("requirements.txt", "dependency_manifest", "strong"), ("app.py", "source_import", "strong")},
                )
                clone_mode = github_enricher.analyze_profiles([["alice"]])[0]
                self.assertEqual(clone_mode.cached_repos, 1)
                self.assertEqual(clone_mode.tech_stack, item.github.tech_stack)
                self.assertEqual(get.call_count, 3)
                git.assert_not_called()

    def test_truncated_tree_uses_nonrecursive_subtrees(self):
        responses = [
            response({"sha": "root", "truncated": True, "tree": []}),
            response({"truncated": False, "tree": [{"path": "backend", "type": "tree", "sha": "backend"}]}),
            response({"truncated": False, "tree": [blob("requirements.txt", "requirements")]}),
            response(b"django\n"),
        ]
        with patch.object(requests.Session, "get", side_effect=responses) as get:
            result = analyzer.analyze_repository(REPO, api=analyzer._GitHubRepositoryAPI("test-token"))

        self.assertNotIn("error", result)
        self.assertIn("Django", result["technologies"])
        self.assertTrue(any(entry["path"] == "backend/requirements.txt" for entry in result["technology_evidence"]))
        self.assertEqual([call.args[0] for call in get.call_args_list], [
            f"{API_URL}/trees/release%2Fmain", f"{API_URL}/trees/root", f"{API_URL}/trees/backend",
            f"{API_URL}/blobs/requirements",
        ])
        self.assertIsNone(get.call_args_list[1].kwargs["params"])

    def test_quota_failure_stops_requests_and_is_reported_without_caching(self):
        limited = response({"message": "You have exceeded a secondary rate limit"}, status=403)
        second = {**REPO, "id": 22, "name": "other", "full_name": "alice/other"}
        credentials = analyzer.GitHubCredentials(("test-token",), max_parallel_requests=1)
        with tempfile.TemporaryDirectory() as folder:
            cache = analyzer.Cache(str(Path(folder) / "cache.json"))
            with patch.object(analyzer, "Cache", return_value=cache), \
                 patch.object(analyzer, "list_repositories", return_value=[REPO, second]), \
                 patch.object(requests.Session, "get", return_value=limited) as get:
                infos = github_enricher.analyze_profiles([["alice"]], credentials, scan_method="api")

        self.assertEqual(get.call_count, 1)
        self.assertFalse(cache.data)
        self.assertEqual(infos[0].analysis_failures, 2)
        self.assertEqual(github_enricher.summarize(infos)["repository_rate_limited"], 1)

    def test_api_method_requires_a_token(self):
        with self.assertRaisesRegex(analyzer.GitHubError, "requires a token"):
            analyzer.run_report([], None, scan_method="api")

    def test_hybrid_switches_after_tree_read_and_leaves_api_available_for_listings(self):
        repo = {**REPO, "clone_url": "https://github.com/alice/demo.git"}
        tree = response({"truncated": False, "tree": [blob("requirements.txt", "manifest")]})
        tree.headers.update({"X-RateLimit-Resource": "core", "X-RateLimit-Remaining": "100",
                             "X-RateLimit-Reset": str(int(time.time()) + 600)})
        credentials = analyzer.GitHubCredentials(("test-token",), max_parallel_requests=1)
        sources = [("requirements.txt", "django\n"), ("manage.py", "import django\n")]

        def git(args, **_kwargs):
            return b"requirements.txt\0manage.py\0" if args[0] == "ls-tree" else b""

        with tempfile.TemporaryDirectory() as folder:
            cache = analyzer.Cache(str(Path(folder) / "cache.json"))
            with (patch.object(analyzer, "CLONE_ROOT", folder),
                  patch.object(analyzer, "Cache", return_value=cache),
                  patch.object(analyzer.shutil, "which", return_value="git"),
                  patch.object(analyzer, "git", side_effect=git) as mocked_git,
                  patch.object(analyzer, "_checkout_contents", return_value=(pair for pair in sources)),
                  patch.object(requests, "get", return_value=response([repo])) as listings,
                  patch.object(requests.Session, "get", return_value=tree) as repo_requests):
                info = github_enricher.analyze_profiles([["alice"]], credentials, scan_method="hybrid")[0]
                self.assertEqual(info.status, "done")
                self.assertIn("Django", info.tech_stack)
                self.assertEqual(info.analysis_metrics["git_fallback_scans"], 1)
                self.assertEqual(info.analysis_metrics["git_clones_avoided"], 0)
                self.assertEqual(info.analysis_failures, 0)
                repo_requests.assert_called_once()
                self.assertEqual([call.args[0][0] for call in mocked_git.call_args_list].count("clone"), 1)
                self.assertIsNotNone(cache.get(repo))
                self.assertEqual(analyzer.list_repositories("alice", credentials), [repo])
                self.assertEqual(listings.call_count, 2)

    def test_hybrid_reports_secondary_rate_limit_without_cloning(self):
        limited = response({"message": "You have exceeded a secondary rate limit"}, status=403)
        api = analyzer._GitHubRepositoryAPI("test-token", git_fallback=True)
        with (patch.object(requests.Session, "get", return_value=limited),
              patch.object(analyzer, "git") as git):
            result = analyzer.analyze_repository(REPO, api=api)
        git.assert_not_called()
        self.assertIn("rate limit reached", result["error"])


class GitHubCredentialsTests(unittest.TestCase):
    def test_reserve_uses_conservative_core_headers_for_the_current_window(self):
        credentials = analyzer.GitHubCredentials(("test-token",), max_parallel_requests=1)
        reset = int(time.time()) + 600

        def quota(remaining, window, resource="core"):
            reply = response({})
            reply.headers.update({"X-RateLimit-Resource": resource, "X-RateLimit-Remaining": str(remaining),
                                  "X-RateLimit-Reset": str(window)})
            return reply

        replies = [quota(100, reset), quota(999, reset), quota(999, reset + 300, "graphql"),
                   quota(999, reset + 600), quota(998, reset + 600)]
        with patch.object(requests, "get", side_effect=replies) as get:
            for _ in range(3):
                credentials.get(API_URL)
            with self.assertRaises(analyzer._RepositoryQuotaReserved):
                credentials.get(API_URL, reserve_core=True)
            self.assertEqual(get.call_count, 3)
            credentials.get(API_URL)
            credentials.get(API_URL, reserve_core=True)
        self.assertEqual(get.call_count, 5)

    def test_parallel_limit_is_shared_by_listing_and_file_requests(self):
        credentials = analyzer.GitHubCredentials(("test-token",), max_parallel_requests=2)
        start = threading.Barrier(5, timeout=5)
        active_lock = threading.Lock()
        two_active = threading.Event()
        over_limit = threading.Event()
        release = threading.Event()
        active = 0

        def request(_url, **_kwargs):
            nonlocal active
            with active_lock:
                active += 1
                if active == 2:
                    two_active.set()
                if active > 2:
                    over_limit.set()
            try:
                self.assertTrue(release.wait(5))
                return response({})
            finally:
                with active_lock:
                    active -= 1

        def run_request(index):
            with requests.Session() as session:
                start.wait()
                return credentials.get(f"{API_URL}/{index}", session=session if index % 2 else None)

        with patch.object(requests, "get", side_effect=request), \
             patch.object(requests.Session, "get", side_effect=request), \
             ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(run_request, index) for index in range(4)]
            try:
                start.wait()
                self.assertTrue(two_active.wait(5))
                self.assertFalse(over_limit.wait(0.1))
            finally:
                release.set()
            self.assertEqual([future.result().status_code for future in futures], [200] * 4)

    def test_streamlit_tokens_are_trimmed_deduplicated_and_prioritized(self):
        secrets = {"GITHUB_TOKENS": [" primary ", "", "backup", "typed", 5], "GITHUB_TOKEN": "legacy"}
        with patch.dict(os.environ, {"GITHUB_TOKEN": "environment"}):
            self.assertEqual(list(app._github_tokens(secrets, " typed ").items()), [
                ("typed", "the sidebar GitHub token"),
                ("primary", "GITHUB_TOKENS entry #1"),
                ("backup", "GITHUB_TOKENS entry #3"),
                ("legacy", "GITHUB_TOKEN in Streamlit secrets"),
                ("environment", "the GITHUB_TOKEN environment variable"),
            ])

    def test_credentials_rotate_during_preflight_and_repository_reads(self):
        credentials = analyzer.GitHubCredentials(
            ("expired", "primary", "backup"),
            token_sources={"expired": "GITHUB_TOKENS entry #1", "primary": "GITHUB_TOKENS entry #2"},
        )
        analyzer.configure_logging()
        quota = response({"resources": {"core": {"limit": 5000, "remaining": 4500, "reset": 1234}}})
        # A repository needs implementation files to count as a project; manage.py is Django's entry point.
        tree = response({"truncated": False, "tree": [blob("requirements.txt", "manifest"), blob("manage.py", "entry")]})

        with tempfile.TemporaryDirectory() as folder:
            cache = analyzer.Cache(str(Path(folder) / "cache.json"))
            with patch.object(analyzer, "Cache", return_value=cache), \
                 self.assertLogs(analyzer.logger, level="WARNING") as logs, \
                 patch.object(requests, "get", side_effect=[response({}, 401), quota, response([REPO])]) as listing, \
                 patch.object(requests.Session, "get", side_effect=[response({}, 401), tree, response(b"django\n"),
                                                                    response(b"django\n")]) as scan:
                rate = github_enricher.rate_limit_status(credentials)
                info = github_enricher.analyze_profiles([["alice"]], credentials, scan_method="api")[0]

        self.assertEqual(rate.remaining, 4500)
        self.assertEqual(info.status, "done")
        self.assertIn("Django", info.tech_stack)
        self.assertEqual([call.kwargs["headers"]["Authorization"] for call in listing.call_args_list],
                         ["Bearer expired", "Bearer primary", "Bearer primary"])
        self.assertEqual([call.kwargs["headers"]["Authorization"] for call in scan.call_args_list],
                         ["Bearer primary", "Bearer backup", "Bearer backup", "Bearer backup"])
        self.assertEqual(logs.output, [
            "WARNING:analyzer:GitHub rejected GITHUB_TOKENS entry #1 (HTTP 401)",
            "WARNING:analyzer:GitHub rejected GITHUB_TOKENS entry #2 (HTTP 401)",
        ])

    def test_retry_after_pauses_only_when_every_token_is_limited(self):
        credentials = analyzer.GitHubCredentials(("primary", "backup"))
        limited = response({}, 429)
        limited.headers["Retry-After"] = "120"
        started = time.time()
        analyzer.configure_logging()
        with patch.object(requests, "get", return_value=limited) as get, \
             self.assertLogs(analyzer.logger, level="WARNING") as logs:
            self.assertIsNone(github_enricher.rate_limit_status(credentials))
            with self.assertRaisesRegex(analyzer.GitHubError, "rate limit reached"):
                analyzer.list_repositories("alice", credentials)

        self.assertGreaterEqual(credentials.retry_at, started + 120)
        # The first token was limited, so the second was tried; once both were limited nothing more was sent.
        self.assertEqual([call.kwargs["headers"]["Authorization"] for call in get.call_args_list],
                         ["Bearer primary", "Bearer backup"])
        self.assertEqual(len(logs.output), 2)
        self.assertIn("GitHub rate-limited GitHub token #1 (HTTP 429); switching to GitHub token #2", logs.output[0])
        self.assertIn("GitHub rate-limited GitHub token #2 (HTTP 429). Requests paused until", logs.output[1])
        self.assertTrue(all("primary" not in line and "backup" not in line for line in logs.output))

    def test_rate_limited_token_hands_over_to_the_next_token(self):
        credentials = analyzer.GitHubCredentials(("primary", "backup"))
        exhausted = response({}, 403)
        exhausted.headers.update({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(time.time()) + 900)})
        with patch.object(requests, "get", side_effect=[exhausted, response({"ok": 1}), response({"ok": 2})]) as get:
            first = credentials.get("https://api.github.com/user")
            second = credentials.get("https://api.github.com/user")

        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual([call.kwargs["headers"]["Authorization"] for call in get.call_args_list],
                         ["Bearer primary", "Bearer backup", "Bearer backup"])
        self.assertEqual(credentials.retry_at, 0.0)           # nothing paused: a token was still available
        self.assertFalse(credentials.blocked)

    def test_a_limited_token_is_used_again_after_its_reset(self):
        credentials = analyzer.GitHubCredentials(("primary", "backup"))
        exhausted = response({}, 403)
        exhausted.headers.update({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(time.time()) + 900)})
        backup_limited = response({}, 429)
        backup_limited.headers["Retry-After"] = "900"
        with patch.object(requests, "get", side_effect=[exhausted, response({}), backup_limited, response({})]) as get:
            credentials.get("https://api.github.com/user")        # primary limited -> backup
            credentials._limited_until[0] = 0.0                    # primary's window has reset
            credentials.get("https://api.github.com/user")        # backup limited -> back to primary

        self.assertEqual([call.kwargs["headers"]["Authorization"] for call in get.call_args_list],
                         ["Bearer primary", "Bearer backup", "Bearer backup", "Bearer primary"])

    def test_rejected_tokens_are_skipped_for_good_even_when_rotating(self):
        credentials = analyzer.GitHubCredentials(("dead", "primary", "backup"))
        exhausted = response({}, 403)
        exhausted.headers.update({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(time.time()) + 900)})
        sequence = [response({}, 401), exhausted, response({}), response({})]
        with patch.object(requests, "get", side_effect=sequence) as get:
            credentials.get("https://api.github.com/user")        # dead -> primary (limited) -> backup
            credentials._limited_until.clear()                     # every window has reset
            credentials.get("https://api.github.com/user")

        used = [call.kwargs["headers"]["Authorization"] for call in get.call_args_list]
        self.assertEqual(used, ["Bearer dead", "Bearer primary", "Bearer backup", "Bearer backup"])
        self.assertNotIn("Bearer dead", used[1:])

    def test_primary_limit_uses_the_reset_time(self):
        credentials = analyzer.GitHubCredentials(("primary", "backup"))
        limited = response({}, 403)
        reset = int(time.time()) + 250
        limited.headers.update({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(reset)})
        with patch.object(requests, "get", return_value=limited):
            with self.assertRaisesRegex(analyzer.GitHubError, "rate limit reached"):
                analyzer.list_repositories("alice", credentials)

        self.assertEqual(credentials.retry_at, reset)


if __name__ == "__main__":
    unittest.main()
