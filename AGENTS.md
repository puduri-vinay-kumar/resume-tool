# Repository guide for AI agents

## Purpose

This is a no-LLM resume-processing tool. It extracts text from candidate
resumes, detects resume sections, identifies technologies from local
dictionaries, splits the Projects section into individual projects, optionally
enriches candidates from GitHub, and exports/filter results in a Streamlit UI.

The code intentionally favours deterministic, explainable rules over model
inference. Preserve evidence, offsets, warnings, and review flags when making
changes to extraction logic.

## Layout

The current code is **flat at the repository root**; there is no `app/`
directory.

| Path | Role |
| --- | --- |
| `app.py` | Streamlit entry point and end-to-end resume batch pipeline. |
| (steps) | In the app, resume analysis, GitHub analysis (also from pasted GitHub links or a results CSV) and ranking run together or on their own. Tested in `test_steps.py`. |
| `section_detector.py` | Rule-based section headings and offset-aware results. |
| `technology_matcher.py` | Dictionary-driven matching, ambiguity checks, and evidence spans. |
| `project_extractor.py` | Project boundary detection and per-project technology attribution. |
| `resume.py`, `pdf_parse.py` | Downloading and PDF/DOCX/text extraction helpers. |
| `pdf_ocr.py` | Optional OCR (RapidOCR) for scanned PDFs with no text layer, and for PDFs whose text layer is nearly empty or full of invisible characters (`app._repair_pdf_text`, tested in `test_resume_repair.py`). Input-layer fallback only: matching, section detection and project extraction stay rule-based. Tested in `test_pdf_ocr.py`. |
| `jd_ranker.py` | Ranks extracted candidates against must-have / good-to-have skills (typed or picked from a JD) using experience, project, GitHub and listed-skill evidence. Shows the top N. `DEFAULT_WEIGHTS` sets how much each kind of evidence counts (editable in the UI); the user chooses whether GitHub is analysed and counted. The app can then have Gemini (`gemini-3.8-flash`, `GEMINI_REVIEW_MODEL`) read the top N (or more, to find profiles ranked lower). Tested in `test_jd_ranker.py`. |
| `assessment_sheet.py` | Optional, read-only: reads competency levels, TR status, bucket and coding exam score from the placement Google Sheet (service account), matches candidates by phone. It is its own step ("Map placement data", off by default): alone it adds columns to the results or any CSV with phones; with ranking they appear there and a higher level in the area the JD needs breaks ties between equal skill matches. On when `ASSESSMENT_SHEET_ID` and the key file are present. Tested in `test_assessment_sheet.py` (no network). |
| `progress_store.py` | Saves each finished resume (keyed by phone, link, run settings and a hash of the code) under `~/.resume-tool/progress` for 7 days, so an interrupted UI run continues. Only complete results are saved. Tested in `test_progress_store.py`. |
| `gemini_fallback.py` | Optional Gemini (REST) project, job, internship and listed-skill extraction for every resume (one call), and reading of unreadable PDFs. Tested in `test_gemini_fallback.py` (no network). |
| `run_batch_cli.py` | Chunked, resumable command-line batch runner (low memory; no Streamlit). |
| `github_profile.py`, `github_enricher.py`, `analyzer.py` | GitHub-profile discovery and repository technology analysis. |
| `profile_filter.py`, `filter_panel.py` | DataFrame filtering and Streamlit filter controls. |
| `xlsx_export.py` | Formatted XLSX export (detail/JSON columns are not wrapped). |
| `sheet_cells.py` | Caps every exported cell at 32,000 characters (Excel's limit is 32,767): long JSON evidence lists stay valid JSON, strongest entries first. Used by the CSV/XLSX exports, the on-screen table and `run_batch_cli.py`; the app's `.json` download is untruncated. Tested in `test_sheet_cells.py`. |
| `dictionaries/` | Technology master list and alias mapping; edit these rather than hard-coding ordinary technology additions. `internal_projects.txt` lists projects assigned by the training company. |
| `project_repo_matcher.py` | Matches resume projects to analysed GitHub repositories by project link, repository links elsewhere in the resume, and name (subtitles ignored). |
| `internal_projects.py` | Matches resume project titles and repository names against `internal_projects.txt`; matches are removed from projects, project technologies and the GitHub stack. |
| `test_section_detector.py` | Table-driven `unittest` coverage for section detection. |
| `test_project_extractor.py` | Project splitting on real-world PDF layouts (synthetic text). |
| `test_technology_inference.py` | Hiring vocabulary coverage, context-sensitive terms, and inferred (`implies`) skills. |
| `test_repository_analysis.py` | GitHub repository technology extraction, stack classification, exclusion and duplicate rules on synthetic repositories. |
| `test_github_split.py` | Resumes are split by GitHub link (`github_group`); only the with-link group enters the GitHub analysis. |
| `test_*.py` (others) | Ranker, CSV export, evidence, GitHub scan and repository filter tests. |

## Run and verify

Create/use the local virtual environment and install dependencies:

```powershell
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The core extractor modules use only the Python standard library. The UI and
exports additionally use the packages listed in `requirements.txt`.

Run the tests from the repository root:

```powershell
python -m unittest test_section_detector test_project_extractor test_technology_inference test_candidate_ranker test_csv_export test_evidence_features test_github_api_scan test_repository_filter test_repository_analysis test_internal_projects test_github_profile test_resume_download test_sheet_cells test_network_retry test_resume_repair test_steps test_assessment_sheet test_progress_store
python test_section_detector.py   # section-detector report with precision/recall and timing
```

`test_section_detector.py` skips its end-to-end case when the optional
`sample_resumes/sample_resume.txt` is absent (sample resumes contain personal
data and are not committed).

Important: `README.md` and some comments still refer to an old `app/`
directory and `tests/` package. The repository stores the modules and tests at
its root. Keep documentation and tests aligned with the flat layout whenever
touching this area.

Inferred skills live in the `implies` map of
`dictionaries/technologies_master.json` (e.g. PyTorch -> Deep Learning ->
Machine Learning). Keep rules narrow: a rule that fires for most candidates
(as Postman -> API Testing did) makes filters useless.

## Engineering conventions

- Use Python type hints and keep public APIs documented through module
  docstrings and `__all__` where present.
- Do not introduce an LLM/ML dependency for core matching or extraction. The one sanctioned exception is the
  optional `gemini_fallback.py` (owner-approved): it is off unless `GEMINI_API_KEY` is set and the sidebar/`--gemini`
  option is on. When on, it finds the projects, jobs and internships of every resume (contact details redacted; the rule result is kept if
  the call fails) and reads unreadable PDFs. Its output is verified against the resume text and tagged in
  `gemini_assist`. Core modules
  must not import it. Technologies stay dictionary-matched. Use a paid-tier key; keep it in env/secrets only.
- `SectionResult`, `ProjectExtractionResult`, and matching data classes expose
  richer metadata than their simple dictionary forms. Maintain backwards-
  compatible dictionary behaviour.
- Character offsets must continue to refer to the original, unmodified resume
  text.
- Prefer changing `dictionaries/technologies_master.json` and
  `dictionaries/technology_aliases.json` for vocabulary/alias changes. Verify
  ambiguous short terms (for example `C`, `R`, `Go`) remain context-sensitive.
- `ProjectExtractor` receives a `TechnologyMatcher` instance; avoid reversing
  this dependency or importing higher-level UI modules into core modules.
- Gemini and GitHub calls that fail because the service cannot be reached are re-tried after the run
  (`app.retry_network_failures`, used by the UI and the CLI; tested in `test_network_retry.py`). Rate limits,
  unknown users and private repositories are not re-tried.
- Preserve error-stage reporting and nonfatal per-resume failures in batch
  processing; one bad file should not abort a candidate batch.

## Data, security, and generated files

- Resume inputs and exports can contain phone numbers and other personal data.
  Do not commit raw resumes, exports, caches, tokens, or debug samples with
  personal information.
- GitHub enrichment needs network access and may use `GITHUB_TOKEN`; keep it
  in environment/Streamlit secrets, never in source or commits.
- `tech-cache.json` is a large runtime cache and is ignored. Do not modify or
  commit it as part of routine code changes.
- PDF/DOCX parsing accepts untrusted files; retain size/page limits and error
  handling when modifying parsers.

## Before handing off a change

1. Run the narrowest relevant test or a small, synthetic local example.
2. For extraction changes, check both extracted values and metadata/evidence
   offsets.
3. For UI or export changes, launch `streamlit run app.py` when dependencies
   are available and validate the affected flow.
4. State any behaviour intentionally changed and any unrun verification.
