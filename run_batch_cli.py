"""Run a resume CSV from the command line in small chunks (low memory, no browser).

    python run_batch_cli.py input.csv output.csv [--chunk 100] [--workers 4] [--phone-col phone] [--link-col resume_link]
                            [--github] [--scan-method hybrid|api|clone]

Each chunk is processed, appended to ``output.csv`` and freed, so a 1000-row file never sits in memory at once
(with ``--github`` the GitHub analysis of one chunk overlaps the reading of the next). Rerun the same command to resume: rows whose
resume_link is already in the output are skipped. Diagnostic columns (status, error_stage,
error) are always written so failures can be re-run from the output file.

``--github`` also analyses each resume's GitHub account (repos_count, github_tech_stack, project_categories,
evidence columns) with the same code as the Streamlit UI. Tokens come from .streamlit/secrets.toml
(GITHUB_TOKENS / GITHUB_TOKEN) or the GITHUB_TOKEN environment variable. The default scan method uses the GitHub
API and needs a token; without one use ``--scan-method clone`` (needs Git).
Repository results are cached in tech-cache.json, so reruns are cheap.
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

import app
import sheet_cells
from section_detector import SectionDetector
from technology_matcher import TechnologyMatcher
from project_extractor import ProjectExtractor
import github_enricher


def github_credentials(parallel: int) -> Any:
    """Credentials from Streamlit secrets / GITHUB_TOKEN (never printed), as the UI builds them."""
    import streamlit as st

    app._apply_shared_cache_secret(st.secrets)
    tokens = app._github_tokens(st.secrets, "")
    return github_enricher.GitHubCredentials(tuple(tokens), token_sources=tokens, max_parallel_requests=parallel), tokens


def analyse_github(items: list, credentials: Any, args: argparse.Namespace) -> str:
    """Run the UI's GitHub analysis for one chunk. Returns a one-line summary; never raises."""
    if not any(p.profiles for p in items):
        return "no GitHub profiles in this chunk"
    rate = github_enricher.total_rate_limit(credentials)
    budget = rate.budget() if rate is not None else None
    needed = len({u.lower() for p in items for u in (p.profiles if args.all_profiles else p.profiles[:1])})
    note = ""
    if budget is not None and needed > budget:
        note = f" | WARNING only {budget} of {needed} profiles fit the API quota (resets {rate.reset_text()})"
    try:
        app.run_github(items, credentials, skip_forks=True, max_profiles=budget, rate=rate,
                       all_profiles=args.all_profiles, max_repos=args.max_repos,
                       initial_repo_budget=args.initial_repos, scan_method=args.scan_method)
    except Exception as exc:  # noqa: BLE001 - one chunk's GitHub failure must not stop the batch
        return f"GitHub analysis failed for this chunk: {type(exc).__name__}: {str(exc)[:120]}"
    done = sum(1 for p in items if p.row.get("github_status") == "done")
    return f"{done} analysed of {sum(1 for p in items if p.profiles)} with a profile{note}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--workers", type=int, default=app.DEFAULT_DOWNLOAD_WORKERS)
    ap.add_argument("--phone-col", default="phone")
    ap.add_argument("--link-col", default="resume_link")
    ap.add_argument("--github", action="store_true", help="also analyse each resume's GitHub repositories")
    ap.add_argument("--scan-method", choices=("api", "hybrid", "clone"), default="hybrid",
                    help="hybrid (default): GitHub API, switching to Git clone when the quota runs low")
    ap.add_argument("--github-parallel", type=int, default=github_enricher.DEFAULT_PARALLEL_GITHUB_REQUESTS)
    ap.add_argument("--max-repos", type=int, default=github_enricher.MAX_REPOS_PER_ACCOUNT)
    ap.add_argument("--initial-repos", type=int, default=15, help="repositories analysed first per candidate")
    ap.add_argument("--all-profiles", action="store_true", help="merge every GitHub account found, not just the best")
    ap.add_argument("--gemini", action="store_true",
                    help="use Gemini to find projects and read unreadable PDFs (needs GEMINI_API_KEY)")
    args = ap.parse_args()

    gemini = None
    if args.gemini:
        import streamlit as st
        import gemini_fallback
        gemini = gemini_fallback.from_environment(st.secrets)
        if gemini is None:
            sys.exit("--gemini needs GEMINI_API_KEY (environment or .streamlit/secrets.toml).")
        print(f"Gemini ON (model {gemini.model}, max {gemini.max_calls} calls)")

    src = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    for col in (args.phone_col, args.link_col):
        if col not in src.columns:
            sys.exit(f"Column {col!r} not found. Columns: {list(src.columns)}")
    entries = [(str(p).strip(), str(l).strip()) for p, l in zip(src[args.phone_col], src[args.link_col])]

    out = Path(args.output)
    done: set[str] = set()
    if out.exists():
        done = set(pd.read_csv(out, dtype=str, keep_default_na=False)["resume_link"])
        entries = [e for e in entries if e[1] not in done]
        print(f"Resuming: {len(done)} rows already in {out}, {len(entries)} left")

    credentials = None
    if args.github:
        credentials, tokens = github_credentials(args.github_parallel)
        print(f"GitHub analysis ON: {len(tokens)} token(s), scan method {args.scan_method}")
        if args.scan_method == "clone" and not github_enricher.git_available():
            sys.exit("--scan-method clone needs the `git` command on PATH (or use --scan-method api with a token).")
        if args.scan_method != "clone" and not tokens:
            sys.exit("--scan-method api/hybrid needs a GitHub token (secrets.toml or GITHUB_TOKEN).")

    shared = TechnologyMatcher()
    matcher, extractor, detector = shared, ProjectExtractor(shared), SectionDetector()
    t0 = time.perf_counter()
    ok = 0

    def write_chunk(pending: tuple) -> None:
        """Wait for the chunk's GitHub analysis (it ran while the next chunk was being read), then append its rows."""
        nonlocal ok
        future, items, upto = pending
        gh_summary = future.result() if future is not None else ""
        counts = app.retry_network_failures(
            items, gemini=gemini, matcher=shared, credentials=credentials,
            github_kwargs=dict(skip_forks=True, all_profiles=args.all_profiles, max_repos=args.max_repos,
                               initial_repo_budget=args.initial_repos, scan_method=args.scan_method),
            on_status=None)
        if retried := app.retry_message(counts):
            print("  " + retried[1], flush=True)
        df = app.to_dataframe(items)
        cols = app.output_columns(df, include_diagnostics=True)
        buf = io.StringIO()
        sheet_cells.fit_frame(df, cols).to_csv(buf, index=False, header=not out.exists(), quoting=csv.QUOTE_NONNUMERIC)
        with out.open("a", encoding="utf-8-sig", newline="") as f:
            f.write(buf.getvalue())
        ok += int((df["status"] == "ok").sum())
        print(f"{upto}/{len(entries)}  ok so far: {ok}  elapsed {time.perf_counter() - t0:.0f}s"
              + (f"  | GitHub: {gh_summary}" if gh_summary else ""), flush=True)

    # One background worker runs the GitHub analysis of chunk N while chunk N+1 is downloaded and parsed.
    # At most two chunks are held in memory; a chunk is written (and so counted as done) only after its GitHub step.
    pool = ThreadPoolExecutor(max_workers=1)
    pending: tuple | None = None
    try:
        for start in range(0, len(entries), args.chunk):
            part = entries[start:start + args.chunk]
            items = app.run_batch(part, detector, args.workers, matcher=matcher, extractor=extractor, gemini=gemini)
            print("  " + app.github_group_message(items), flush=True)
            if pending is not None:
                write_chunk(pending)
            future = pool.submit(analyse_github, items, credentials, args) if credentials is not None else None
            pending = (future, items, start + len(part))
        if pending is not None:
            write_chunk(pending)
    finally:
        pool.shutdown(wait=True)
    print(f"Done. Output: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
