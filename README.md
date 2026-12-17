# Resume Tool

Shortlists candidates from their resumes: reads skills, projects and experience,
checks their GitHub code, ranks them against a job description and, optionally,
adds results from the placement team's sheet. Matching is rule-based and uses
local dictionaries; Gemini is an optional helper.

## What you can do

Tick any of these; each works on its own or together.

| Step | What it does |
| --- | --- |
| **Resume analysis** | Skills, projects (with categories such as `MERN (2); AI/ML (1)`), jobs and internships, from a list of `phone, resume link` |
| **GitHub analysis** | Technologies and project types found in the candidate's code; also runs from pasted GitHub links or a results CSV |
| **Rank candidates** | Top N for a job description or a list of skills, with an optional Gemini shortlist |
| **Map placement data** | Competency level, TR status, bucket and coding exam score, matched by phone number |

Results download as CSV, XLSX or JSON.

## Install and run

### Windows, one click

1. Install Python 3.12 from https://www.python.org/downloads/ and tick **Add python.exe to PATH**.
2. Download this repository (or unzip the package you were sent).
3. Double-click `setup.bat`. It installs everything and adds a **Resume Tool** desktop shortcut.
4. Double-click the shortcut.

Step-by-step instructions: [SETUP_GUIDE.txt](SETUP_GUIDE.txt).

### Docker

Needs Docker (Docker Desktop needs a paid licence in larger companies; check before installing).

```powershell
docker build -t resume-tool .
docker run --rm -p 127.0.0.1:8501:8501 -v "${PWD}/.streamlit:/app/.streamlit:ro" -v resume-cache:/data resume-tool
```

Open http://localhost:8501. Keys are read from `.streamlit/secrets.toml` on your
machine and are never built into the image. For placement data, add this before
`resume-tool` at the end of the command:

```powershell
-v "${HOME}/.resume-tool/sheet-key.json:/home/app/.resume-tool/sheet-key.json:ro"
```

`127.0.0.1:` keeps the app private to your computer. Removing it lets others on
your network open it, and the app has **no password**.

### Manual (any system)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Optional, for scanned PDFs: `pip install rapidocr-onnxruntime`.

## Keys

Copy `secrets.toml.example` to `.streamlit/secrets.toml` and fill in what you need.

| Setting | Used for | Without it |
| --- | --- | --- |
| `GEMINI_API_KEY` | Better project and experience extraction, shortlist | Rule-based extraction, no Gemini shortlist |
| `GITHUB_TOKENS` | GitHub analysis | Stops after a few candidates |
| `TECH_CACHE_URL` | Sharing analysed repositories with teammates | Each computer keeps its own cache |
| `ASSESSMENT_SHEET_ID` + `sheet-key.json` | Placement data | The step is unavailable |

**Never commit keys, resumes or results.** They contain passwords and candidates' personal details.

## Features in detail

**Gemini (optional).** Set `GEMINI_API_KEY` (environment or Streamlit
secrets; use a paid-tier key) and tick the sidebar box, or pass `--gemini` to
`run_batch_cli.py`. Gemini then (1) finds the projects, jobs, internships and listed skills of
every resume, which is more accurate than the rules on unusual layouts, and
(2) reads PDFs that cannot be read even with OCR. For (1), phone numbers, email
addresses and LinkedIn links are removed before the text is sent; unreadable PDFs
are sent as files. Each project name, and each job's company or role, must appear
in the resume, and technologies still come from the dictionary. If a call fails,
the rule-based results are kept. Rows
that used Gemini are listed in the `gemini_assist` column. `GEMINI_MODEL`
(default `gemini-3.5-flash-lite`) and `GEMINI_MAX_CALLS` (spend cap, default
500) tune it.

**Project categories.** Resume analysis fills `resume_project_categories`, for
example `MERN (2); AI/ML (1); GenAI / LLM (1)`, from the skills each project
names (not its title). A project can count in more than one category.

**Saved progress.** Each finished resume is saved on the computer running the
app (`~/.resume-tool/progress`, deleted after 7 days; it holds candidate
details). If the tab is closed or goes to sleep, run the same list again: saved
resumes are reused and only the rest are read, also after the tool is updated. GitHub analysis is repeated, but
quickly, from the repository cache. Untick *Continue from saved progress* to
read everything again.

**Pause and resume.** Press *Pause* during a run; it stops after the resumes
being read at that moment (during GitHub analysis, after the current batch).
Press *Resume* to continue. Clicking anything else on the page also pauses.
If the app was closed, paste the same list and press *Run* instead.

**Results while it runs.** The rows finished so far are shown during a run and
can be downloaded without stopping it. Every run is also saved to `outputs/` in
the tool's folder as `results_<date>_<time>.csv` (and `.xlsx` once the run ends or
pauses). These files hold phone numbers and are never deleted automatically.
*Skip GitHub analysis* drops that step mid-run and keeps the resume results.

**Shortlist for a job.** Enter the must-have skills to rank every candidate for
free and see the top N. Optionally, Gemini (`GEMINI_REVIEW_MODEL`, default
`gemini-3.8-flash`) reads your top N, or more of them if you choose, and returns
the best N with reasons.

**Placement sheet (optional).** Tick *Map placement data* to add each
candidate's competency levels, technical round status, bucket and coding exam score, matched by phone number
from the placement team's Google Sheet. Share the sheet (view only) with a
Google service account, save its JSON key as `~/.resume-tool/sheet-key.json`
(outside this folder) and set `ASSESSMENT_SHEET_ID` in the Streamlit secrets.
It works on its own (on any CSV with phone numbers) or with ranking, where,
among candidates with the same number of must-have skills, a higher level in the
area the job needs ranks first. The app never changes the sheet.

**Shared cache (Postgres / Neon).** Set `TECH_CACHE_URL` (environment variable,
`.env`, or Streamlit secrets) to a Postgres connection string and everyone using
it shares one cache: each run first looks up its repositories in the database
(one query), analyses only the missing ones, and adds them on save. The shared
table (`tech_cache`) is add-only, so nobody's rows are pruned. If the database
is unreachable the run falls back to the local file and does not fail. The
connection string contains a password: keep it in secrets, never in the code.

### Training-company projects

`dictionaries/internal_projects.txt` lists projects assigned by the training
company (one per line; text in brackets is an alternative name). They are not the
candidate's own work: resume projects with these titles are removed from
`external_projects`, `projects_json` and ranking, technologies written
only inside them are removed from `tech_projects` / `technologies`, and the
removed titles are listed in the `internal_projects` column, next to `external_projects`
(the candidate's own), each with its count. GitHub repositories
with these names are skipped as `internal_training_project`. Matching ignores
case, punctuation, plural "s", words such as App/Page/Website and a trailing
description ("Nxt Trendz – E-commerce App | React" matches "Nxt Trendz"), but a
listed name inside a longer title ("AI Chatbot with RAG") does not match.

## GitHub analysis

Under **GitHub → Repository scan method**, choose **Git clone** or **GitHub API
(token)**. The GitHub API is the default and needs a token; Git clone needs Git installed. API mode fetches the default branch
file tree and the selected manifests and source files through GitHub's API.
API mode reads the file tree with one REST request and the selected files in
batches of up to 40 per GraphQL request, so a repository usually costs 2 requests.
If GitHub refuses GraphQL (for example its separate quota is exhausted), the run
falls back to one REST request per file. Clone mode runs 8 blobless clones at once.

**Use Git clone when API quota is low** is enabled by default in API mode. When
Git is installed, the scanner uses response headers to reserve 100 REST requests
for profile and repository listings, plus headroom for concurrent requests. It
switches repository file reads to Git as the reserve approaches. Both transports
share the cache, and fallback clones use the same eight-clone limit. Clear the
checkbox to use the API for every repository scan.

Use **Parallel GitHub API requests** in the sidebar to set the per-batch limit.
The default is 20, and the range is 1–32. This applies to repository listing in
both modes and to downloading files in API mode.

Configure one or more credentials in `.streamlit/secrets.toml` or in the deployed
app's Streamlit Secrets settings.

```toml
GITHUB_TOKENS = ["replace-with-primary-token", "replace-with-backup-token"]
```

A token entered in the sidebar takes priority, followed by `GITHUB_TOKENS`, a
single `GITHUB_TOKEN` in Streamlit secrets, and the `GITHUB_TOKEN` environment
variable. The app switches credentials when GitHub returns HTTP 401. If GitHub
rate-limits API requests, the app saves the completed scans and reports the retry time.
Tokens from the same GitHub account share a quota. [Streamlit secrets documentation](https://docs.streamlit.io/develop/concepts/connections/secrets-management) [GitHub rate limits](https://docs.github.com/en/rest/using-the-rest-api/rate-limits-for-the-rest-api)

Both modes use the same technology detectors and check the same cache before scanning.
Uncached, nonempty repositories are ordered from repository name, description,
topics, primary language and recent push metadata. These are scheduling hints,
not verified technologies. The initial scan budget defaults to 15 repositories
per candidate; the sidebar can change it or enable exhaustive analysis. Shared
repositories are scanned once. Deferred repositories remain unanalysed and are
reported separately from failed analysis. A caller of `analyzer.run_report` may
provide `needs_more_evidence(person, analysed_repositories)` to request further
deferred repositories after the initial pass, without copying screening rules
into the GitHub extractor.

### What a repository scan detects

Technologies come from the implementation, never from the README or the
description: dependency manifests (`package.json`, `requirements.txt`,
`pyproject.toml`, `pom.xml`, `*.csproj`, Docker/compose image references),
imports in Python and JavaScript/TypeScript/Vue/Svelte source, config files that
exist only when a tool is set up (`angular.json`, `next.config.js`, `manage.py`,
...), server code (`app.listen`, `http.createServer`, Express routers) and file
extensions. `node_modules`, `vendor`, build output, lock files, minified and
generated files are ignored. Names are normalised through
`dictionaries/technology_aliases.json` (`NodeJS` -> `Node.js`).

Each repository result records `technology_usage` per technology: `direct`
(imported, configured or implemented), `declared` (dependency only) or
`inferred` (GitHub's language label only). Peer dependencies and the entries of
`pip freeze` / `conda env export` dumps are `indirect_technologies` and are left
out of `technologies` unless the source imports them. Evidence is `strong` when
two independent sources agree (for example a dependency and an import).

Project categories need implementation evidence (`implementation` in the result):
**Frontend** requires React, Angular, Vue.js, Svelte, Next.js or Nuxt.js to be
imported, configured or backed by component files; a backend stack requires its
framework in source code (or a dependency plus server files); **Full Stack** /
MERN / MEAN require both. Languages alone never produce a category, and
**Static Website** requires HTML files and no framework.

Repositories that are not projects are kept in the results with `excluded` and
`exclusion_reason`, and left out of the tech stack, categories and evidence:
the profile README repository (never scanned), empty repositories, repositories
without source code, single-file scripts without libraries, DSA/coding-practice
collections, tutorials/assignments, and near-identical copies of another of the
candidate's repositories (`duplicate_of:<repo>`, compared by source blob hashes).
Practice- or tutorial-like names only move a repository to the end of the scan
order; they exclude it only when the scan finds no application implementation
and no libraries, so a "dsa-visualizer" built with React still counts. Stars,
commits and contributors are never used. Private, deleted (HTTP 404) or blocked
repositories are reported as failures and are not cached.

The repository cache is a local SQLite database (`tech-cache.db`; an old
`tech-cache.json` is imported once). It is saved even when a run is interrupted,
and saving drops entries from older detection versions and superseded pushes.
`TECH_CACHE_PATH` moves the file.

The sidebar's maximum *listed* repositories is an earlier API paging cap. Raise
it if relevant repositories may be outside the newest listed pages. A deferred
repository can still contain a technology absent from analyzed repositories.

Logs use INFO by default, with console and rotating `logs/github_extractor.log`
output. Set `GITHUB_EXTRACTOR_LOG_LEVEL=DEBUG` before launching Streamlit for
repository scoring and cache details. Logs use hashed candidate identifiers and
omit token values, phone numbers and resume content. Authentication and rate-limit
warnings identify the token by its configuration source, such as
`GITHUB_TOKENS entry #2`. Batch summaries distinguish
cache reuse, metadata deferral, empty repositories, failures, and clone avoidance.

## Architecture
```
resume text ──► SectionDetector ──► {"projects": "...", ...} + offsets
                                         │ projects text
                  TechnologyMatcher ◄────┤ (injected into)
                                         ▼
                                  ProjectExtractor ──► per-project technologies + evidence
```
Dependencies point one way: `project_extractor` takes a matcher instance; neither
`section_detector` nor `technology_matcher` imports anything from the others.

## Running the tests

```powershell
python -m unittest test_section_detector test_project_extractor test_technology_inference test_candidate_ranker test_csv_export test_evidence_features test_github_api_scan test_repository_filter test_repository_analysis test_internal_projects test_github_profile test_resume_download test_sheet_cells test_network_retry test_resume_repair test_steps test_assessment_sheet test_progress_store
```

## section_detector notes
* Heading = whole normalised line equals a known alias (never substring matching).
* Bullet lines are never headings. "Technologies", "Tech Stack", "Tools" are intentionally not
  aliases, since `Technologies: Python, Django` is a normal project line.
* Boundary-only headings (Hobbies, Languages, References, ...) end the previous section but are
  not returned. Inline form (`Languages: Python, Java`) is not treated as a heading.
* Extend with `SectionDetector(extra_aliases={"skills": ["tech arsenal"]})`.
