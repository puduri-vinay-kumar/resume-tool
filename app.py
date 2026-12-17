"""Streamlit harness for testing section_detector + technology_matcher + project_extractor on real resumes.

    streamlit run app.py

Input : phone number + resume link (pasted list or CSV upload)
Output: output.csv - one row per resume with these core columns:
        phone, resume_link, num_external_projects, external_projects, num_internal_projects, internal_projects, tech_skills,
        tech_projects, tech_experience, tech_internships, tech_certifications,
        tech_achievements, github_profile, repos_count, github_tech_stack,
        project_categories, technologies.
        (tech_<section> = unique technologies found in that section; the four
        github_* / project_* columns come from the resume's GitHub profile and
        its repositories - see github_enricher.py; the optional sidebar box
        "Add diagnostic columns" appends status, error, review flags,
        per-project technologies, GitHub status/notes and warnings.)
        Results can be downloaded as CSV or formatted XLSX.

Technology matching runs on the whole extracted text; each match is then
attributed to a section by its character offset. Project extraction runs on
the detected Projects section only and matches technologies per project.

All the logic lives in plain functions above ``main()`` so it can be tested
(and reused) without Streamlit. Supported files: PDF, DOCX, TXT.
Scanned/image PDFs are read with OCR when RapidOCR is installed (pdf_ocr.py). Not supported: legacy .doc, HTML pages.
"""

from __future__ import annotations

import csv
import io
import hashlib
import json
import os
import pickle
import queue
import re
import sys
import time
import zipfile
import threading
import contextlib
import random
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import parse_qs, urlparse

import pandas as pd
import requests
import analyzer
import assessment_sheet
import candidate_ranker
import experience_extractor
import internal_projects
import jd_ranker
import project_repo_matcher

sys.path.insert(0, str(Path(__file__).resolve().parent / "app"))

# Every module this file imports. A missing one gets a clear startup error.
# are missing and where they belong instead.
REQUIRED_MODULES = (
    "section_detector", "technology_matcher", "project_extractor", "github_profile", "github_enricher", "analyzer",
    "resume", "xlsx_export", "sheet_cells", "pdf_parse", "pdf_ocr", "candidate_ranker", "experience_extractor",
    "project_repo_matcher", "gemini_fallback", "jd_ranker", "progress_store",
)
_here = Path(__file__).resolve().parent
_missing = [f"{name}.py" for name in REQUIRED_MODULES
            if not (_here / "app" / f"{name}.py").exists() and not (_here / f"{name}.py").exists()]
if _missing:
    raise ImportError(
        "app.py cannot start: these files are missing: " + ", ".join(_missing)
        + f". Put them in the folder '{_here / 'app'}' (next to the other modules) and run again. "
          "The latest resume_extractor.zip contains all of them."
    )
import gemini_fallback  # noqa: E402
import github_enricher  # noqa: E402
import pdf_ocr  # noqa: E402
import pdf_parse  # noqa: E402
import progress_store  # noqa: E402
import sheet_cells  # noqa: E402
import xlsx_export  # noqa: E402
import section_detector  # noqa: E402
import project_extractor  # noqa: E402
import technology_matcher  # noqa: E402
from project_extractor import ProjectExtractionResult, ProjectExtractor  # noqa: E402
from section_detector import SectionDetector, SectionResult  # noqa: E402
from technology_matcher import (  # noqa: E402
    DictionaryError, EngineUnavailable, TechMatch, TechnologyMatcher,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

MAX_BYTES = 15 * 1024 * 1024          # refuse downloads larger than this
MAX_PDF_PAGES = 20                    # resumes are short; cap pathological files
# Scanned PDFs (no text layer) are read with OCR when rapidocr-onnxruntime is installed; RESUME_OCR=0 disables it.
OCR_ENABLED = os.environ.get("RESUME_OCR", "1") != "0"
OCR_MAX_PAGES = 4                     # OCR is slow; a resume is 1-2 pages
SPARSE_TEXT_CHARS = 600               # a PDF with less text than this may keep the rest in images
HIDDEN_CHAR_LIMIT = 500               # this many invisible characters means the text layer is deliberately scrambled
# PDFs are parsed in separate processes (parsing is CPU work; threads cannot run it in parallel).
# Each worker holds its own PDF library (~100 MB+), so the default is small; raise it with
# RESUME_PARSE_PROCESSES on a machine with plenty of free RAM.
PARSE_PROCESSES = max(1, min(int(os.environ.get("RESUME_PARSE_PROCESSES", 2)), (os.cpu_count() or 2) - 1))
REQUEST_TIMEOUT = (10, 30)            # (connect, read) seconds
DOWNLOAD_ATTEMPTS = 4
DEFAULT_DOWNLOAD_WORKERS = 4
# Google drops connections from an IP that downloads too fast: cap concurrent Google requests, share one
# cooldown between workers, and re-run transient failures once at low concurrency after the batch.
GOOGLE_MAX_CONCURRENT = 3
GOOGLE_COOLDOWN_BASE = 4.0            # seconds; doubles per consecutive throttle incident
GOOGLE_COOLDOWN_MAX = 60.0
RETRY_PASS_PAUSE = 45.0               # seconds to let the throttle clear before the second pass
RETRY_PASS_WORKERS = 2
NETWORK_RETRY_PAUSES = (20.0, 60.0)   # waits before the first and second re-try of Gemini / GitHub network failures
_google_slots = threading.BoundedSemaphore(GOOGLE_MAX_CONCURRENT)
_google_lock = threading.Lock()
_google_cooldown_until = 0.0
_google_cooldown_step = 0
USER_AGENT = "Mozilla/5.0 (compatible; ResumeSectionTester/1.0)"

SECTION_KEYS = [
    "summary", "skills", "projects", "experience",
    "internships", "education", "certifications", "achievements",
]
BASE_COLUMNS = [
    "phone", "resume_link", "status", "error_stage", "error", "file_type",
    "text_chars", "num_sections", "sections_found",
    "num_technologies", "technologies", "num_external_projects", "external_projects", "resume_project_categories", "projects_needs_review", "warnings",
]
# Technologies per section; "preamble" = text before the first heading,
# "other" = headings we recognise but do not export (Hobbies, Languages, ...).
TECH_SECTION_KEYS = SECTION_KEYS + ["preamble", "other"]
TECH_COLUMNS = [f"tech_{k}" for k in TECH_SECTION_KEYS]
# internal_projects: resume projects assigned by the training company, removed from every project/technology column;
# external_projects are the rest (the candidate's own)
# gemini_assist: "text" and/or "projects" when the optional Gemini fallback helped with this resume (empty otherwise)
PROJECT_COLUMNS = ["projects_summary", "unrecognized_technologies", "inferred_technologies",
                   "num_internal_projects", "internal_projects",
                   "gemini_assist", "num_experience", "experience_summary", "num_internships", "internship_summary"]
EVIDENCE_COLUMNS = [
    "github_evidence_details", "verified_project_repositories", "project_repo_match_confidence",
    "experience_evidence_details", "internship_evidence_details", "recent_repositories_count",
    "active_repositories_count", "older_repositories_count", "inactive_repositories_count",
    "unknown_repositories_count", "most_recent_github_activity", "repository_activity_details",
    "evidence_review_flags",
]
# github_profile, repos_count, github_tech_stack, project_categories, github_status, github_notes
GITHUB_COLUMNS = github_enricher.GITHUB_COLUMNS
# how sure we are that github_profile is the candidate's own account, and every candidate with its evidence
PROFILE_SEARCH_COLUMNS = ["github_group", "github_confidence", "github_candidates"]
# github_group: resumes are split while they are read; only "with_github_link" resumes go to the GitHub analysis
GITHUB_WITH_LINK, GITHUB_WITHOUT_LINK = "with_github_link", "without_github_link"
TAIL_COLUMNS = [
    "preamble", "sections_metadata", "technology_matches", "projects_json",
    "download_s", "parse_s", "detect_ms", "tech_ms", "project_ms",
]
ALL_COLUMNS = (BASE_COLUMNS + SECTION_KEYS + TECH_COLUMNS + PROJECT_COLUMNS + GITHUB_COLUMNS
               + PROFILE_SEARCH_COLUMNS + TAIL_COLUMNS + EVIDENCE_COLUMNS)

# The columns of the downloadable output.csv, in this order.
OUTPUT_COLUMNS = [
    "phone", "resume_link", "num_external_projects", "external_projects", "num_internal_projects", "internal_projects",
    "resume_project_categories",
    "num_experience", "experience_summary",
    "num_internships", "internship_summary",
    "tech_skills", "tech_projects", "tech_experience", "tech_internships",
    "tech_certifications", "tech_achievements",
    "github_profile", "repos_count", "github_tech_stack", "project_categories",
]
# Optional extras (sidebar checkbox) that explain failures and uncertainty.
DIAGNOSTIC_COLUMNS = [
    "status", "error_stage", "error", "projects_needs_review", "projects_summary",
    "unrecognized_technologies", "inferred_technologies", "gemini_assist", "github_group", "github_confidence", "github_candidates", "github_status",
    "github_notes", "warnings",
]


class ResumeError(Exception):
    """A per-resume failure; ``stage`` says where it happened."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


# --------------------------------------------------------------------------- #
# Input parsing
# --------------------------------------------------------------------------- #

_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def _digit_count(cell: str) -> int:
    return sum(ch.isdigit() for ch in cell)


def _looks_like_phone(cell: str) -> bool:
    """Mostly digits and at least 7 of them ("98765 43210", "+91-98765-43210", even "0l8897228905")."""
    compact = cell.replace(" ", "")
    return bool(compact) and _digit_count(compact) >= 7 and _digit_count(compact) / len(compact) >= 0.6


def phone_warning(phone: str) -> str:
    """A warning code when ``phone`` cannot be an Indian mobile number, else "" (the phone itself is never altered).

    Leading ``0`` / ``91`` / ``+91`` prefixes and spaces are fine; what is left must be 10 digits.
    """
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if not digits:
        return "phone:missing"
    return "" if len(digits) == 10 else f"phone:unexpected_length({len(digits)} digits)"


def parse_pasted(text: str) -> list[tuple[str, str]]:
    """Parse lines like ``+91 98765 43210, https://...`` into (phone, link).

    The URL is located by pattern, so separators (comma/tab/pipe/semicolon) don't matter. The
    remaining cells are searched for the phone number, so extra columns (a name, "NA", ...) are
    ignored instead of being glued onto the phone. If no cell looks like a phone number the first
    remaining cell is used. A line with no URL keeps an empty link, so the row still appears in the
    output (as a failure) instead of vanishing.
    """
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = _URL_RE.search(line)
        link = m.group(0).rstrip(",;)\"'") if m else ""
        rest = (line[: m.start()] + "\t" + line[m.end():]) if m else line
        cells = [c.strip() for c in re.split(r"[\t,;|]+", rest) if c.strip()]
        phone = next((c for c in cells if _looks_like_phone(c)), cells[0] if cells else "")
        entries.append((phone, link))
    return entries


def guess_column(columns: Iterable[str], keywords: Iterable[str], exclude: str | None = None) -> int:
    cols = list(columns)
    for kw in keywords:
        for i, c in enumerate(cols):
            if c != exclude and kw in c.lower():
                return i
    return 0


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #

_DRIVE_ID = re.compile(r"/file/d/([\w-]+)")
_DOCS_ID = re.compile(r"docs\.google\.com/document/d/([\w-]+)")
_TLS_REASON = re.compile(r"\[SSL: ([A-Z0-9_]+)\]")
_RETRYABLE_TLS_REASONS = {"UNEXPECTED_EOF_WHILE_READING", "EOF_OCCURRED_IN_VIOLATION_OF_PROTOCOL"}


def normalize_url(url: str) -> str:
    """Turn common share links into direct-download links.

    Google Drive file links, Google Docs links and Dropbox ``?dl=0`` links are
    rewritten; everything else is returned unchanged (with a scheme added to
    bare ``www.`` links). Raises ResumeError for empty or non-http(s) links.
    """
    url = (url or "").strip()
    if not url:
        raise ResumeError("input", "Missing resume link")
    if url.lower().startswith("www."):
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ResumeError("input", f"Unsupported or malformed link: {url[:80]}")

    host = parsed.netloc.lower()
    if host.endswith("drive.google.com"):
        m = _DRIVE_ID.search(parsed.path)
        file_id = m.group(1) if m else parse_qs(parsed.query).get("id", [None])[0]
        if file_id:
            return f"https://drive.google.com/uc?export=download&id={file_id}"
    if host.endswith("docs.google.com"):
        m = _DOCS_ID.search(url)
        if m:
            return f"https://docs.google.com/document/d/{m.group(1)}/export?format=pdf"
    if host.endswith("dropbox.com"):
        q = parse_qs(parsed.query)
        q["dl"] = ["1"]
        flat = "&".join(f"{k}={v[0]}" for k, v in q.items())
        return parsed._replace(query=flat).geturl()
    return url


def _download_error(error: requests.exceptions.RequestException, url: str) -> tuple[str, bool]:
    """Report the transport failure and whether another GET could recover it."""
    if isinstance(error, requests.exceptions.HTTPError):
        status = error.response.status_code
        return f"HTTP {status}", status in (429, 500, 502, 503, 504)
    if isinstance(error, requests.exceptions.SSLError):
        detail = str(error)
        match = _TLS_REASON.search(detail)
        reason = match.group(1) if match else ""
        if not reason and "EOF occurred in violation of protocol" in detail:
            reason = "EOF_OCCURRED_IN_VIOLATION_OF_PROTOCOL"
        host = urlparse(error.request.url if error.request is not None else url).hostname
        return f"TLS error from {host}: {reason or 'handshake failed'}", reason in _RETRYABLE_TLS_REASONS
    if isinstance(error, requests.exceptions.Timeout):
        return "Request timed out", True
    retryable = isinstance(error, (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError))
    return f"{type(error).__name__}: {str(error)[:150]}", retryable


def download(url: str) -> bytes:
    """Fetch a resume, including native Google Docs shared through Drive."""
    try:
        return _download_with_retries(url)
    except ResumeError as drive_error:
        parsed = urlparse(url)
        if str(drive_error) != "HTTP 404" or parsed.hostname != "drive.google.com" or parsed.path != "/uc":
            raise
        file_id = parse_qs(parsed.query).get("id", [""])[0]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", file_id):
            raise
        # A Drive share link can point to a native Google Doc, which has no binary download.
        try:
            return _download_with_retries(f"https://docs.google.com/document/d/{file_id}/export?format=pdf")
        except ResumeError as export_error:
            if str(export_error) in {"HTTP 403", "HTTP 404"}:
                raise drive_error from None
            raise


def _is_google_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "google.com" or host.endswith(".google.com")


def _note_throttle() -> float:
    """Record a dropped connection from Google; every worker backs off until the shared cooldown ends.

    Google throttles an IP that opens many Drive downloads in a burst by cutting TLS connections
    (UNEXPECTED_EOF_WHILE_READING). Retrying within a second only feeds the throttle, so repeated
    failures escalate the shared cooldown (capped at GOOGLE_COOLDOWN_MAX).
    """
    global _google_cooldown_until, _google_cooldown_step
    now = time.monotonic()
    with _google_lock:
        # failures arriving while a cooldown is already running are the same incident
        if now >= _google_cooldown_until:
            _google_cooldown_step = min(_google_cooldown_step + 1, 8)
            delay = min(GOOGLE_COOLDOWN_BASE * 2 ** (_google_cooldown_step - 1), GOOGLE_COOLDOWN_MAX)
            _google_cooldown_until = now + delay
        return _google_cooldown_until - now


def _note_google_success() -> None:
    global _google_cooldown_step
    with _google_lock:
        _google_cooldown_step = 0


def _download_with_retries(url: str) -> bytes:
    """Fetch ``url`` with timeouts, bounded retries and a hard size cap."""
    google = _is_google_host(url)
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with _google_slots if google else contextlib.nullcontext():
                with requests.get(
                    url, stream=True, timeout=REQUEST_TIMEOUT,
                    headers={"User-Agent": USER_AGENT}, allow_redirects=True,
                ) as resp:
                    resp.raise_for_status()
                    declared = resp.headers.get("Content-Length")
                    if declared and declared.isdigit() and int(declared) > MAX_BYTES:
                        raise ResumeError("download", f"File too large ({int(declared):,} bytes)")
                    buf = bytearray()
                    for chunk in resp.iter_content(65536):
                        buf += chunk
                        if len(buf) > MAX_BYTES:
                            raise ResumeError("download", f"File exceeds {MAX_BYTES:,} bytes")
            if google:
                _note_google_success()
            return bytes(buf)
        except requests.exceptions.RequestException as error:
            message, retryable = _download_error(error, url)
            if not retryable or attempt == DOWNLOAD_ATTEMPTS:
                attempts = f" (after {attempt} attempts)" if attempt > 1 else ""
                raise ResumeError("download", message + attempts) from None
            delay = 0.5 * 2 ** (attempt - 1)
            if google:
                delay = max(delay, _note_throttle()) + random.uniform(0, 1)  # jitter de-synchronises workers
            time.sleep(delay)


# --------------------------------------------------------------------------- #
# Text extraction
# --------------------------------------------------------------------------- #

def detect_kind(data: bytes) -> str:
    """Identify the file from its bytes (URLs rarely have reliable extensions)."""
    if not data:
        return "empty"
    head = data[:2048]
    if b"%PDF-" in head:
        return "pdf"
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                return "docx" if "word/document.xml" in z.namelist() else "zip"
        except zipfile.BadZipFile:
            return "unknown"
    if data[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        return "doc"
    if head.lstrip().startswith(b"{\\rtf"):
        return "rtf"
    if b"<html" in head.lower() or head.lstrip().lower().startswith(b"<!doctype html"):
        return "html"
    if b"\x00" not in head:
        return "txt"
    return "unknown"


_parse_pool: ProcessPoolExecutor | None = None
_parse_pool_lock = threading.Lock()
_parse_pool_broken = False


def _get_parse_pool() -> ProcessPoolExecutor | None:
    """One pool for the whole Streamlit server (module globals survive reruns); None = parse in-thread."""
    global _parse_pool
    if _parse_pool_broken:
        return None
    with _parse_pool_lock:
        if _parse_pool is None:
            _parse_pool = ProcessPoolExecutor(max_workers=PARSE_PROCESSES)
        return _parse_pool


def _in_worker(function: Callable, *args):
    """``function(*args)`` in a worker process when possible, else in this thread."""
    global _parse_pool_broken
    pool = _get_parse_pool()
    if pool is not None:
        try:
            return pool.submit(function, *args).result()
        except (BrokenProcessPool, OSError, RuntimeError):
            _parse_pool_broken = True          # worker processes cannot start here: parse in-thread from now on
        except pickle.PicklingError:
            pass        # the code was reloaded under a running app, so the workers will not take the old function
    return function(*args)


def _fast_pdf(data: bytes) -> tuple[str, list[str]] | None:
    """Text + hyperlinks in one PyMuPDF pass, in a worker process when possible.

    None when PyMuPDF is not installed (the caller uses pdfplumber / pypdf instead).
    Raises ResumeError("parse") when the PDF cannot be read.
    """
    if not pdf_parse.available():
        return None
    try:
        return _in_worker(pdf_parse.pdf_text_and_links, data, MAX_PDF_PAGES)
    except ValueError as e:
        raise ResumeError("parse", f"PDF could not be read: {e}") from None


_SKILLS_HEADING = re.compile(r"^[ \t]*(?:(?:technical|key|core)[ \t]+)?skills[ \t]*:?[ \t]*$", re.IGNORECASE | re.MULTILINE)
# Only full section headings end the list: a one-per-line skill list has short capitalised lines ("DSA", "SQL")
# that the general section detector takes for headings.
_AFTER_SKILLS = re.compile(
    r"^[ \t]*(?:education|(?:work |professional )?experience|internships?|projects|certifications?|achievements|"
    r"(?:professional )?summary|profile|languages known|hobbies|interests|soft skills|declaration)[ \t]*:?[ \t]*$",
    re.IGNORECASE | re.MULTILINE)


def _skills_block(text: str) -> str:
    """The lines under a Skills heading, up to the next section heading ("" without a Skills heading)."""
    heading = _SKILLS_HEADING.search(text)
    if not heading:
        return ""
    rest = text[heading.end():heading.end() + 1500]
    end = _AFTER_SKILLS.search(rest)
    return rest[:end.start()] if end else rest


def _side_column_skills(data: bytes, matcher: TechnologyMatcher) -> list[str]:
    """Skills for a PDF whose Skills heading the page layout hid (a side column): looked for again in the PDF's own
    text order. Empty if that finds nothing."""
    if not pdf_parse.available():
        return []
    try:
        text = _in_worker(pdf_parse.pdf_stored_text, data, MAX_PDF_PAGES)
    except (ValueError, BrokenProcessPool, OSError, RuntimeError):
        return []
    block = _skills_block(_INVISIBLE.sub("", text))
    return _unique(m.name for m in matcher.find_all("Skills: " + ", ".join(filter(None, map(str.strip, block.splitlines())))))


def _ocr_pdf(data: bytes) -> str:
    """OCR a scanned PDF (in a worker process when possible). Raises ResumeError if it cannot yield text."""
    if not OCR_ENABLED or not pdf_ocr.available():
        raise ResumeError(
            "empty_text",
            "No extractable text (scanned/image-only file; install rapidocr-onnxruntime to enable OCR)",
        )
    try:
        text = _in_worker(pdf_ocr.ocr_pdf_text, data, OCR_MAX_PAGES)
    except ValueError as e:
        raise ResumeError("ocr", f"OCR failed: {e}") from None
    text = text.replace("\x00", "")
    if not text.strip():
        raise ResumeError("empty_text", "No extractable text (scanned file; OCR found no text)")
    return text


_INVISIBLE = re.compile("[\u200b-\u200d\u2060\ufeff]")      # zero-width characters, which split words apart


def _repair_pdf_text(data: bytes, text: str) -> tuple[str, str]:
    """``(text, warning)``: the page images are read with OCR when the PDF's text layer cannot be trusted.

    That is when it holds hardly any text (the rest of the resume is a picture) or is full of invisible characters
    ("ATS protection" templates also hide junk words in it). Otherwise, or if OCR does no better, the text layer is
    kept with the invisible characters removed.
    """
    scrambled = len(_INVISIBLE.findall(text)) >= HIDDEN_CHAR_LIMIT
    text = _INVISIBLE.sub("", text)
    if not scrambled and len(text.strip()) >= SPARSE_TEXT_CHARS:
        return text, ""
    try:
        seen = _ocr_pdf(data)
    except ResumeError:
        return text, ""
    if scrambled and len(seen.strip()) >= SPARSE_TEXT_CHARS:
        return seen, "ocr:text_layer_was_scrambled"
    if len(seen.strip()) >= 2 * len(text.strip()):
        return seen, "ocr:text_was_mostly_in_images"
    return text, ""


def _pdf_text(data: bytes) -> str:
    text = ""
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages[:MAX_PDF_PAGES])
    except Exception:  # fall through to pypdf
        text = ""
    if text.strip():
        return text
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        return "\n".join((p.extract_text() or "") for p in reader.pages[:MAX_PDF_PAGES])
    except Exception as e:
        raise ResumeError("parse", f"PDF could not be read: {type(e).__name__}: {str(e)[:120]}") from None


def _docx_text(data: bytes) -> str:
    """Body text in document order, including table cells (common in resumes)."""
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = Document(io.BytesIO(data))
    except Exception as e:
        raise ResumeError("parse", f"DOCX could not be read: {type(e).__name__}: {str(e)[:120]}") from None

    lines: list[str] = []
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            lines.append(Paragraph(child, doc).text)
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                seen: set[int] = set()
                for cell in row.cells:
                    if id(cell._tc) in seen:        # merged cells repeat
                        continue
                    seen.add(id(cell._tc))
                    lines.extend(p.text for p in cell.paragraphs)
    return "\n".join(lines)


def _plain_text(data: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


_UNSUPPORTED = {
    "html": "Link returned a web page, not a file (is the link public / a direct link?)",
    "doc": "Legacy .doc is not supported (save as .docx or PDF)",
    "rtf": "RTF is not supported",
    "zip": "ZIP archive is not a resume file",
    "empty": "Downloaded file is empty",
    "unknown": "Unrecognised file type",
}


def extract_text(data: bytes, kind: str) -> str:
    if kind in _UNSUPPORTED:
        raise ResumeError("format", _UNSUPPORTED[kind])
    text = {"pdf": _pdf_text, "docx": _docx_text, "txt": _plain_text}[kind](data)
    text = text.replace("\x00", "")
    if not text.strip():
        raise ResumeError(
            "empty_text",
            "No extractable text (scanned/image-only file; install rapidocr-onnxruntime to enable OCR)",
        )
    return text


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #

class Processed:
    """Outcome for one resume: CSV row, extracted text, detector + matcher results."""

    # Plain class (not @dataclass) so this entry script has no dependence on
    # how Streamlit registers the script module.
    def __init__(
        self,
        row: dict,
        text: str = "",
        result: SectionResult | None = None,
        match_rows: list[dict] | None = None,
        project_result: ProjectExtractionResult | None = None,
        profiles: list[str] | None = None,
        profile_search: github_enricher.ProfileSearch | None = None,
        repo_links: list[str] | None = None,
    ) -> None:
        self.row = row
        self.text = text
        self.result = result
        self.match_rows = match_rows or []
        self.project_result = project_result
        self.profiles = profiles or []                       # candidate usernames, the candidate's own account first
        self.profile_search = profile_search                 # scores and reasons behind that order
        self.repo_links = repo_links or []                   # GitHub repository URLs written or hyperlinked in it
        self.github: github_enricher.GitHubInfo | None = None   # filled by run_github()


def section_for_offset(result: SectionResult, pos: int) -> str:
    """Which section does character offset ``pos`` of the resume text fall in?"""
    for s in result.metadata:
        if s.start <= pos < s.end:
            return s.key if s.target else "other"
    if result.metadata and pos < result.metadata[0].heading_start:
        return "preamble"
    return "other"


def match_technologies(
    text: str, result: SectionResult, matcher: TechnologyMatcher
) -> tuple[list[TechMatch], list[dict]]:
    """All technology mentions in ``text`` plus flat, JSON-able rows (with section).

    Includes skills implied by a written technology (``match_type="inferred"``,
    e.g. "Deep Learning" from "PyTorch") so skill columns and filters see them.
    """
    return technology_rows(matcher.find_all(text, include_inferred=True), result)


def technology_rows(matches: list[TechMatch], result: SectionResult) -> tuple[list[TechMatch], list[dict]]:
    """``(matches, JSON-able rows with their section)`` for already found matches."""
    rows = []
    for m in matches:
        d = m.to_dict()
        d.pop("occurrences", None)
        d.pop("all_evidence", None)
        d["section"] = section_for_offset(result, m.start)
        rows.append(d)
    return matches, rows


def _unique(names: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(names))


def parse_extra_technologies(text: str) -> dict[str, list[str]]:
    """Parse the sidebar box: ``Category: Name1, Name2`` or just ``Name`` (-> "Other")."""
    extra: dict[str, list[str]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        category, sep, names = line.partition(":")
        if not sep:
            category, names = "Other", line
        for name in names.split(","):
            if name.strip():
                extra.setdefault(category.strip() or "Other", []).append(name.strip())
    return extra


def fill_technology_columns(row: dict, matches: list[TechMatch], match_rows: list[dict]) -> None:
    """technologies, num_technologies, inferred_technologies, tech_<section> and technology_matches."""
    names = _unique(m.name for m in matches)
    row["technologies"] = "; ".join(names)
    row["num_technologies"] = len(names)
    sources: dict[str, list[str]] = {}
    for m in matches:
        if m.match_type == "inferred" and m.inferred_from not in sources.setdefault(m.name, []):
            sources[m.name].append(m.inferred_from)
    row["inferred_technologies"] = "; ".join(
        f"{name} (from {', '.join(froms)})" for name, froms in sources.items()
    )
    for key in TECH_SECTION_KEYS:
        row[f"tech_{key}"] = "; ".join(
            _unique(r["name"] for r in match_rows if r["section"] == key)
        )
    row["technology_matches"] = json.dumps(match_rows, ensure_ascii=False)


def drop_internal_projects(
    project_result: ProjectExtractionResult, text: str, section_text: str
) -> tuple[ProjectExtractionResult, list[str], list[tuple[int, int]]]:
    """Remove projects assigned by the training company (``internal_projects.find_internal``).

    Returns the remaining projects, the removed project names and the removed blocks' offsets in ``text``
    (so technologies written only inside them can be dropped too).
    """
    kept, removed, spans = [], [], []
    for project in project_result.projects:
        if internal_projects.find_internal(project.name):
            removed.append(project.name)
            block = section_text[project.start:project.end]
            at = text.find(block) if block.strip() else -1
            if at >= 0:
                spans.append((at, at + len(block)))
        else:
            kept.append(project)
    if not removed:
        return project_result, [], []
    return ProjectExtractionResult(kept, project_result.warnings, project_result.preamble), removed, spans


def summarize_projects(pr: ProjectExtractionResult) -> str:
    """One readable cell: 'Name: Tech1, Tech2 [REVIEW: reason] || Name2: ...'."""
    parts = []
    for p in pr.projects:
        label = p.name or "(untitled)"
        techs = ", ".join(p.technologies) or "-"
        flag = f" [REVIEW: {', '.join(p.review_reasons)}]" if p.needs_review else ""
        parts.append(f"{label}: {techs}{flag}")
    return " || ".join(parts)


# Skills a resume names by concept, where repository analysis looks for the library instead.
_GENAI_SKILLS = {"LLM", "Generative AI", "Gemini", "OpenAI API", "GPT", "ChatGPT", "Claude", "Llama", "Mistral",
                 "DeepSeek", "Qwen", "Prompt Engineering", "Azure OpenAI", "Amazon Bedrock"}
_CONCEPT_CATEGORIES = (({"RAG"}, "RAG"), ({"AI Agents", "Multi-Agent Systems"}, "Agentic AI"),
                       ({"Machine Learning", "Deep Learning"}, "AI/ML"), ({"NLP"}, "NLP"),
                       ({"Computer Vision"}, "Computer Vision"), ({"MERN Stack"}, "MERN"), ({"MEAN Stack"}, "MEAN"),
                       (_GENAI_SKILLS, "GenAI / LLM"))


_REPORTING_SKILLS = {"Power BI", "Tableau", "Looker", "Microsoft Excel", "Data Visualization"}


def resume_categories(technologies: list[str]) -> list[str]:
    """Categories of one resume project: the GitHub ``project_categories`` rules applied to the skills it names, with
    Machine Learning and Deep Learning counted together as AI/ML."""
    t = set(technologies)
    if "Node.js" in t:                          # resumes often leave Express out of "MongoDB, React, Node.js"
        t.add("Express.js")
    found = {"AI/ML" if c in ("Machine Learning", "Deep Learning") else c for c in analyzer.categorize(sorted(t))}
    concepts = {name for skills, name in _CONCEPT_CATEGORIES if t & skills}
    if concepts:
        found -= {"Data Analysis", "Static Website"}   # only for projects nothing else describes
    if concepts & {"MERN", "MEAN"}:
        found -= {"Node.js Full Stack", "Node.js Backend", "Frontend"}
    if found | concepts:
        return sorted(found | concepts)
    return ["Data Analysis"] if t & _REPORTING_SKILLS else ["Other"]


def count_resume_categories(projects) -> str:
    """``"MERN (2); GenAI / LLM (1)"`` over the resume's projects; a project can be in more than one category."""
    counts = Counter(c for p in projects for c in resume_categories(p.technologies))
    return analyzer.format_categories(sorted(counts.items(), key=lambda item: (item[0] == "Other", -item[1], item[0])))


def fill_project_columns(row: dict, project_result: ProjectExtractionResult) -> None:
    """num_external_projects, external_projects, num_internal_projects, resume_project_categories, projects_needs_review, projects_summary, unrecognized_technologies, projects_json."""
    row["num_external_projects"] = len(project_result.projects)
    row["external_projects"] = "; ".join(p.name or "(untitled)" for p in project_result.projects)
    row["num_internal_projects"] = len([n for n in str(row.get("internal_projects", "")).split("; ") if n])
    row["resume_project_categories"] = count_resume_categories(project_result.projects)
    row["projects_needs_review"] = project_result.needs_review
    row["projects_summary"] = summarize_projects(project_result)
    row["unrecognized_technologies"] = "; ".join(
        dict.fromkeys(u for p in project_result.projects for u in p.unrecognized_technologies)
    )
    row["projects_json"] = json.dumps(project_result, ensure_ascii=False)
    extra = [f"projects:{w}" for w in project_result.warnings]
    row["warnings"] = "; ".join(filter(None, [row["warnings"], *extra]))


def _mark_gemini(row: dict, what: str) -> None:
    used = [u for u in str(row.get("gemini_assist", "")).split("+") if u]
    if what not in used:
        used.append(what)
    row["gemini_assist"] = "+".join(used)


def _gemini_pdf_text(gemini, data: bytes, warnings: list[str], row: dict) -> str:
    """Text of an unreadable PDF from Gemini, or "" (no client, or the call failed: never an extra error)."""
    if gemini is None:
        return ""
    try:
        text = gemini_fallback.read_pdf_text(gemini, data)
    except gemini_fallback.GeminiError as exc:
        warnings.append(f"gemini:pdf_read_failed ({exc})")
        row["warnings"] = "; ".join(filter(None, [row["warnings"], warnings[-1]]))   # kept when the resume then fails
        return ""
    if not text.strip():
        return ""
    warnings.append("gemini:text_from_unreadable_pdf")
    _mark_gemini(row, "text")
    return text


_INTERNSHIP_ROLE = re.compile(r"\bintern(?:ship)?\b", re.IGNORECASE)
_COURSE_ROLE = re.compile(r"master ?class|boot ?camp|workshop|webinar|\bcourse\b|certification|virtual experience",
                          re.IGNORECASE)


def fill_experience_columns(row: dict) -> None:
    """num_experience / experience_summary for jobs and num_internships / internship_summary for internships, one
    "Role at Company (dates)" each, from the experience and internship detail columns. An entry is an internship if
    it was listed as one or its role says so; courses and workshops are counted as neither."""
    jobs, internships = [], []
    for column in ("experience_evidence_details", "internship_evidence_details"):
        try:
            entries = json.loads(row.get(column) or "{}").get("experiences", [])
        except (ValueError, AttributeError):
            entries = []
        for entry in entries:
            role = str(entry.get("role") or "")
            title = " at ".join(filter(None, [role, entry.get("company")]))
            if not title or _COURSE_ROLE.search(role):
                continue
            dates = entry.get("dates") or " - ".join(filter(None, [entry.get("start_date"), entry.get("end_date")]))
            internship = column.startswith("internship") or _INTERNSHIP_ROLE.search(role)
            (internships if internship else jobs).append(title + (f" ({dates})" if dates else ""))
    row["num_experience"], row["experience_summary"] = len(jobs), "; ".join(jobs)
    row["num_internships"], row["internship_summary"] = len(internships), "; ".join(internships)


def _apply_gemini_experience(row: dict, found: list[dict], matcher: TechnologyMatcher, in_resume: set[str]) -> None:
    """Replace the rule-based job and internship details with Gemini's; add their technologies to the columns that
    filters and ranking read."""
    for section, column, internship in (("experience", "experience_evidence_details", False),
                                        ("internships", "internship_evidence_details", True)):
        entries = []
        for item in (e for e in found if e["is_internship"] is internship):
            blob = "\n".join([item["role"], item["description"], ", ".join(item["technologies"])])
            evidence = {m.name: m.evidence for m in matcher.find_all(blob) if m.name in in_resume}
            start, end = experience_extractor.parse_dates(item["dates"])
            entries.append({
                "company": item["company"] or None, "role": item["role"] or None, "start_date": start,
                "end_date": end, "dates": item["dates"], "description": item["description"],
                "technologies": list(evidence),
                "evidence": [{"technology": t, "sentence": s, "strength": "medium"} for t, s in evidence.items()],
                "attribution_confidence": "medium",
            })
        row[column] = json.dumps({"experiences": entries, "section": section, "warnings": [],
                                  "attribution_status": "available" if entries else "empty"}, ensure_ascii=False)
        row[f"tech_{section}"] = "; ".join(_unique(
            [*filter(None, str(row.get(f"tech_{section}", "")).split("; ")),
             *(t for e in entries for t in e["technologies"])]))
    # the rule-based doubts describe entries that have been replaced
    row["evidence_review_flags"] = "; ".join(
        f for f in str(row.get("evidence_review_flags", "")).split("; ")
        if f and f != "No reliable job boundaries" and not f.endswith("company or date unavailable"))
    fill_experience_columns(row)


def _rule_technologies(name: str, others: list[str], previous: ProjectExtractionResult | None) -> list[str]:
    """Technologies the rules found for the project called ``name``. Gemini only summarises a project, so a tool named
    further down would otherwise be lost. Nothing is taken unless exactly one rule-based project has this title and
    its text does not also hold one of the ``others`` (two projects the rules ran together)."""
    def key(value: str) -> str:
        return "".join(c for c in value.lower() if c.isalnum())

    wanted = key(name)
    found = [p for p in (previous.projects if previous else [])
             if wanted and key(p.name) and (key(p.name).startswith(wanted) or wanted.startswith(key(p.name)))]
    if len(found) != 1 or any(key(other) in key(found[0].description) for other in others if key(other)):
        return []
    return found[0].technologies


def _gemini_projects(gemini, text: str, row: dict, previous: ProjectExtractionResult | None,
                     matcher: TechnologyMatcher) -> ProjectExtractionResult | None:
    """Projects as listed by Gemini, replacing the rule-based ``previous`` result; ``previous`` if the call fails.
    The same call lists jobs and internships, which replace the rule-based experience columns of ``row``.

    Gemini only names and describes them (each must appear in ``text``); technologies come from the local
    dictionary matcher and must also be found in the resume. Results are tagged ``gemini``.
    """
    try:
        answer = gemini_fallback.recover_resume(gemini, text)
    except gemini_fallback.GeminiError as exc:
        row["warnings"] = "; ".join(filter(None, [row["warnings"], f"gemini:projects_failed ({exc})"]))
        return previous
    in_resume = {m.name for m in matcher.find_all(text)}
    if answer["experience"] is not None:
        _apply_gemini_experience(row, answer["experience"], matcher, in_resume)
    # Skills the rules missed (misspelled heading, side column): added to those found, dictionary-matched as always.
    listed_skills = [m.name for m in matcher.find_all(", ".join(answer["skills"])) if m.name in in_resume]
    row["tech_skills"] = "; ".join(_unique(
        [*filter(None, str(row.get("tech_skills", "")).split("; ")), *listed_skills]))
    projects, removed = [], []
    for item in answer["projects"]:
        if internal_projects.find_internal(item["name"]):
            removed.append(item["name"])
            continue
        listed = item["technologies"]
        blob = "\n".join([item["name"], item["description"], ", ".join(listed)])
        others = [other["name"] for other in answer["projects"] if other is not item]
        names = _unique([*(m.name for m in matcher.find_all(blob) if m.name in in_resume),
                         *_rule_technologies(item["name"], others, previous)])
        unknown = [t for t in listed if not matcher.find_all(t)]
        start, end = gemini_fallback.locate(item["name"], text)
        projects.append(project_extractor.Project(
            name=item["name"], description=item["description"], technologies=names, technology_details=[],
            unrecognized_technologies=unknown, dates=item["dates"], links=[], title_style="gemini",
            boundary_reasons=["gemini"], needs_review=False, review_reasons=[],
            notes=["offsets_refer_to_full_text"], start=start, end=end, name_start=start, name_end=end,
        ))
    if removed:
        known = filter(None, str(row.get("internal_projects", "")).split("; "))
        unique: dict[str, str] = {}
        for name in [*known, *removed]:          # the rules and Gemini may word the same project differently
            unique.setdefault(internal_projects.find_internal(name) or name.lower(), name)
        row["internal_projects"] = "; ".join(unique.values())
    result = ProjectExtractionResult(projects, ["gemini_projects"], "")
    if previous is None and row["error_stage"] == "projects":   # the extractor had failed; Gemini recovered it
        row["warnings"] = "; ".join(filter(None, [row["warnings"], f"projects:extractor_failed ({row['error']})"]))
        row["status"], row["error_stage"], row["error"] = "ok", "", ""
    else:   # the rule-based warnings describe a result that is being replaced
        row["warnings"] = "; ".join(w for w in str(row["warnings"]).split("; ") if w and not w.startswith("projects:"))
    fill_project_columns(row, result)
    # The Projects section may be missed or cut short by the rules: add the listed projects' (dictionary-matched)
    # technologies so filters and ranking see them.
    row["tech_projects"] = "; ".join(_unique(
        [*filter(None, str(row.get("tech_projects", "")).split("; ")), *(t for p in projects for t in p.technologies)]))
    _mark_gemini(row, "projects")
    return result


def process_resume(
    phone: str,
    link: str,
    detector: SectionDetector,
    matcher: TechnologyMatcher | None = None,
    extractor: ProjectExtractor | None = None,
    blocked_accounts: tuple[str, ...] = (),
    gemini: gemini_fallback.GeminiClient | None = None,
) -> Processed:
    """download -> parse -> detect sections -> match technologies -> extract projects for ONE resume.

    Never raises. If sections were detected but a later stage failed, the row
    keeps what it has and gets status ``partial`` with error_stage ``match`` or
    ``projects``.
    """
    row: dict = {c: "" for c in ALL_COLUMNS}
    row.update(phone=phone, resume_link=link, status="error", text_chars=0, num_sections=0)
    text, result, match_rows, project_result = "", None, [], None
    profiles: list[str] = []
    profile_search: github_enricher.ProfileSearch | None = None
    repo_links: list[str] = []
    early_warnings: list[str] = []
    if warning := phone_warning(phone):
        early_warnings.append(warning)
        row["warnings"] = warning               # also kept when the resume itself cannot be read
    try:
        url = normalize_url(link)

        t0 = time.perf_counter()
        data = download(url)
        row["download_s"] = round(time.perf_counter() - t0, 3)

        t0 = time.perf_counter()
        kind = detect_kind(data)
        row["file_type"] = kind
        fast, gemini_text = None, ""
        if kind == "pdf":
            try:
                fast = _fast_pdf(data)
            except ResumeError:
                gemini_text = _gemini_pdf_text(gemini, data, early_warnings, row)   # rules first, Gemini last
                if not gemini_text:
                    raise
        try:
            if gemini_text:
                text = gemini_text
            elif fast is not None:
                text = fast[0].replace("\x00", "")
                if not text.strip():
                    raise ResumeError("empty_text", "No extractable text")
            else:
                text = extract_text(data, kind)
        except ResumeError as e:
            if e.stage != "empty_text" or kind != "pdf":
                raise
            # Image-only PDF: read it with OCR (raises ResumeError "empty_text"/"ocr" if that fails too);
            # when OCR cannot help either, Gemini (if configured) reads the PDF.
            try:
                text, fast = _ocr_pdf(data), None
                early_warnings.append("ocr:text_from_scanned_pdf")
            except ResumeError:
                text = _gemini_pdf_text(gemini, data, early_warnings, row)
                if not text:
                    raise
                fast = None
        if kind == "pdf" and not gemini_text and "ocr:text_from_scanned_pdf" not in early_warnings:
            text, repaired = _repair_pdf_text(data, text)
            if repaired:
                early_warnings.append(repaired)
        else:
            text = _INVISIBLE.sub("", text)
        row["parse_s"] = round(time.perf_counter() - t0, 3)
        row["text_chars"] = len(text)

        # GitHub profile: every GitHub account mentioned (visible URLs plus links hidden behind text such as
        # "GitHub": PDF annotations / DOCX relationships) is scored as evidence and ranked; github_profile is the
        # best one. A failure here must not fail the resume.
        try:
            # PDFs read by PyMuPDF already have their hyperlinks: no second parse.
            links = fast[1] if fast is not None else github_enricher.extract_links(data, url)
            repo_links = _repository_links(text, links)
            profile_search = github_enricher.find_profile_candidates(
                text, links, github_enricher.guess_name(text, link), extra_blocked=blocked_accounts
            )
            profiles = profile_search.usernames
            row["github_confidence"] = profile_search.confidence
            row["github_candidates"] = profile_search.describe()
        except Exception:  # noqa: BLE001
            profiles = []
            early_warnings.append("github:profile_detection_failed")
        row["github_profile"] = github_enricher.profile_url(profiles[0]) if profiles else ""
        row["github_group"] = GITHUB_WITH_LINK if profiles else GITHUB_WITHOUT_LINK   # only the first group is analysed

        t0 = time.perf_counter()
        result = detector.detect(text)
        row["detect_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        for key in SECTION_KEYS:
            row[key] = result.get(key, "")
        row["num_sections"] = len(result)
        row["sections_found"] = ", ".join(result)
        row["warnings"] = "; ".join([*result.warnings, *early_warnings])
        row["preamble"] = result.preamble
        row["sections_metadata"] = json.dumps(
            [
                {k: v for k, v in s.__dict__.items() if k != "text"}
                for s in result.metadata
            ],
            ensure_ascii=False,
        )
        row["status"] = "ok"

        if matcher is not None:
            try:
                t0 = time.perf_counter()
                matches, match_rows = match_technologies(text, result, matcher)
                row["tech_ms"] = round((time.perf_counter() - t0) * 1000, 3)
                fill_technology_columns(row, matches, match_rows)
            except Exception as e:
                row["status"], row["error_stage"] = "partial", "match"
                row["error"] = f"{type(e).__name__}: {str(e)[:150]}"
                match_rows = []

        if matcher is not None and kind == "pdf" and not row["tech_skills"]:
            row["tech_skills"] = "; ".join(_side_column_skills(data, matcher))

        if extractor is not None:
            try:
                t0 = time.perf_counter()
                project_result = extractor.extract(result.get("projects", ""))
                # Training-company projects are not the candidate's own work: drop them and the technologies
                # written only inside them (inference is redone so implied skills stay consistent).
                project_result, internal, spans = drop_internal_projects(
                    project_result, text, result.get("projects", ""))
                row["internal_projects"] = "; ".join(internal)
                if spans and matcher is not None and match_rows:
                    outside = [m for m in matches if m.match_type != "inferred"
                               and not any(a <= m.start < b for a, b in spans)]
                    matches, match_rows = technology_rows(sorted(
                        outside + matcher.infer(outside), key=lambda m: (m.start, m.match_type == "inferred")), result)
                    fill_technology_columns(row, matches, match_rows)
                row["project_ms"] = round((time.perf_counter() - t0) * 1000, 3)
                fill_project_columns(row, project_result)
            except Exception as e:
                row["status"], row["error_stage"] = "partial", "projects"
                row["error"] = f"{type(e).__name__}: {str(e)[:150]}"
                project_result = None
        if matcher is not None:
            for section_key, column in (("experience", "experience_evidence_details"),
                                        ("internships", "internship_evidence_details")):
                try:
                    detail = experience_extractor.extract_experiences(result.get(section_key, ""), matcher, section_key)
                    row[column] = json.dumps(detail, ensure_ascii=False)
                    if detail["warnings"]:
                        row["evidence_review_flags"] = "; ".join(filter(None, [row["evidence_review_flags"],
                                                      *detail["warnings"]]))
                except Exception as exc:
                    row["evidence_review_flags"] = "; ".join(filter(None, [row["evidence_review_flags"],
                                                  f"{section_key} attribution unavailable: {exc}"]))
            fill_experience_columns(row)
        # Gemini, when switched on, lists projects and experience; the rule-based results above are the fallback.
        if extractor is not None and gemini is not None and text.strip():
            project_result = _gemini_projects(gemini, text, row, project_result, matcher or extractor.matcher)
    except ResumeError as e:
        row["error_stage"], row["error"] = e.stage, str(e)
    except Exception as e:  # defensive: one bad file must not kill the batch
        row["error_stage"], row["error"] = "unexpected", f"{type(e).__name__}: {str(e)[:150]}"
    return Processed(
        row=row, text=text, result=result, match_rows=match_rows, project_result=project_result, profiles=profiles,
        profile_search=profile_search, repo_links=repo_links,
    )


_REPOSITORY_URL = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)", re.IGNORECASE)


def _repository_links(text: str, links: Iterable[str]) -> list[str]:
    """Every GitHub repository the resume points to, from its hyperlinks and from URLs typed in the text."""
    found = _REPOSITORY_URL.findall("\n".join([*links, text]))
    return _unique(f"https://github.com/{owner}/{repo.rstrip('.')}" for owner, repo in found)


def run_batch(
    entries: list[tuple[str, str]],
    detector: SectionDetector,
    workers: int = DEFAULT_DOWNLOAD_WORKERS,
    progress_cb: Callable[[int, int], None] | None = None,
    matcher: TechnologyMatcher | None = None,
    extractor: ProjectExtractor | None = None,
    blocked_accounts: tuple[str, ...] = (),
    gemini: gemini_fallback.GeminiClient | None = None,
    on_item: Callable[[Processed], None] | None = None,
    store: progress_store.ProgressStore | None = None,
) -> list[Processed]:
    """Process resumes concurrently (downloads are I/O bound); order preserved.

    ``on_item`` is called (from the calling thread) with each finished resume, e.g. ``GitHubPipeline.add``, so later
    stages can start before the whole batch is read. A resume re-run by the slow second pass is reported again.
    With ``store``, resumes finished in an earlier run are taken from it, and each new one is saved as soon as it is
    done (by its own thread, so it is kept even if the run is abandoned).
    """
    results: list[Processed | None] = [None] * len(entries)
    extra = {"gemini": gemini} if gemini is not None else {}

    def one(i: int) -> Processed:
        if store is not None and (item := load_progress(store, *entries[i])) is not None:
            return item
        item = process_resume(*entries[i], detector, matcher, extractor, blocked_accounts, **extra)
        if store is not None:
            save_progress(store, item)
        return item

    def run_pass(indexes: list[int], pass_workers: int, report: bool) -> None:
        with ThreadPoolExecutor(max_workers=max(1, pass_workers)) as pool:
            futures = {pool.submit(one, i): i for i in indexes}
            try:
                for done, fut in enumerate(as_completed(futures), 1):
                    results[futures[fut]] = fut.result()
                    if on_item is not None:
                        on_item(results[futures[fut]])
                    if report and progress_cb:
                        progress_cb(done, len(entries))
            except BaseException:       # the run was paused or abandoned: do not start the resumes still waiting
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    run_pass(list(range(len(entries))), workers, report=True)

    # Second, slower pass for connections Google cut under load, and for unreadable PDFs when Gemini could not be
    # reached; permanent failures (private, 404, scanned PDFs) are not retried.
    transient = [i for i, p in enumerate(results) if p is not None and (
        is_transient_download_failure(p.row) or (gemini is not None and is_transient_gemini_pdf_failure(p.row)))]
    if transient:
        time.sleep(RETRY_PASS_PAUSE)
        run_pass(transient, min(workers, RETRY_PASS_WORKERS), report=False)
    return results  # type: ignore[return-value]


def save_progress(store: progress_store.ProgressStore, item: Processed) -> None:
    """Keep a resume that was read completely; failures (also a failed Gemini call) are left to be tried again."""
    row = item.row
    if row["status"] in ("ok", "partial") and "gemini:projects_failed" not in str(row.get("warnings", "")):
        kept = {name: value for name, value in vars(item).items() if name != "github"}
        store.save(row["phone"], row["resume_link"], kept)


def load_progress(store: progress_store.ProgressStore, phone: str, link: str) -> Processed | None:
    """The saved result of this resume, or None."""
    saved = store.load(phone, link)
    if saved is None:
        return None
    try:
        item = Processed(**saved)
    except TypeError:
        return None
    store.reused.append(link)
    return item


def is_transient_download_failure(row: Mapping) -> bool:
    """True for download errors that exhausted their retries on a network fault (worth another try later)."""
    if row.get("error_stage") != "download":
        return False
    error = str(row.get("error", ""))
    return error.endswith("attempts)") and not error.startswith("HTTP ")


# "... after N attempts" is how GeminiClient reports a network error or a busy server that outlasted its retries.
_GEMINI_PROJECTS_UNREACHED = re.compile(r"gemini:projects_failed \([^()]*after \d+ attempts\)")
_GEMINI_PDF_UNREACHED = re.compile(r"gemini:pdf_read_failed \([^()]*after \d+ attempts\)")
_GITHUB_UNREACHED = re.compile(r"GitHub API request failed \(|returned HTTP 50[0234]\b|\b50[0234] Server Error")


def is_transient_gemini_pdf_failure(row: Mapping) -> bool:
    """True for a resume that failed only because Gemini could not be reached to read its PDF."""
    return row.get("status") == "error" and bool(_GEMINI_PDF_UNREACHED.search(str(row.get("warnings", ""))))


def split_by_github_link(items: Iterable[Processed]) -> tuple[list[Processed], list[Processed]]:
    """``(with a GitHub link, without)``, order preserved. Resumes that could not be read are in neither group."""
    readable = [p for p in items if p.row["status"] in ("ok", "partial")]
    return [p for p in readable if p.profiles], [p for p in readable if not p.profiles]


def github_group_message(items: Iterable[Processed]) -> str:
    """One line for the UI/CLI: how the resumes split and which group the GitHub analysis will use."""
    items = list(items)
    with_link, without_link = split_by_github_link(items)
    unread = len(items) - len(with_link) - len(without_link)
    return (f"{len(with_link)} resume(s) with a GitHub link (GitHub analysis runs on these only), "
            f"{len(without_link)} without" + (f", {unread} unreadable" if unread else ""))


def run_github(
    items: list[Processed],
    token: github_enricher.GitHubAuthorization = None,
    skip_forks: bool = True,
    progress_cb: Callable[[int, int], None] | None = None,
    max_profiles: int | None = None,
    rate: github_enricher.RateLimit | None = None,
    all_profiles: bool = False,
    max_repos: int | None = github_enricher.MAX_REPOS_PER_ACCOUNT,
    required_groups: tuple[tuple[str, ...], ...] = (),
    initial_repo_budget: int | None = 15,
    exhaustive: bool = False,
    screening_threshold: float = 60,
    min_matching_projects: int = 2,
    *,
    scan_method: github_enricher.RepositoryScanMethod = "clone",
) -> list[Processed]:
    """Fill repos_count, github_tech_stack, project_categories, github_status and github_notes.

    By default only the best candidate account of each resume is analysed (the others are named in github_notes);
    ``all_profiles=True`` merges the repositories of every account found. At most ``max_repos`` repositories are
    analysed per account (the most recently updated), and GitHub organisations are refused after one request.

    Only resumes that were read (status ok / partial) take part. The GitHub profile column is
    filled earlier, so it is present even when this step is skipped. ``max_profiles`` / ``rate``
    come from ``github_enricher.rate_limit_status``: profiles that do not fit in the remaining API
    quota are skipped with a clear note instead of failing halfway. Never raises.
    """
    readable = [p for p in items if p.row["status"] in ("ok", "partial")]
    # Split by GitHub link: only resumes that mention an account are analysed; the others get their result
    # ("no_github_profile") straight away without entering the GitHub pipeline.
    with_link, without_link = split_by_github_link(readable)
    targets = with_link
    needs_more_evidence = None
    if required_groups and not exhaustive:
        try:
            rank_matcher = TechnologyMatcher()
        except (DictionaryError, EngineUnavailable):
            rank_matcher = None
    else:
        rank_matcher = None
    if rank_matcher is not None:
        rank_requirements = tuple(candidate_ranker.Requirement(tuple(group)) for group in required_groups)
        rows_by_profile: dict[str, list[dict]] = {}
        for item in targets:
            for profile in item.profiles:
                rows_by_profile.setdefault(profile.casefold(), []).append(item.row)

        def needs_more_evidence(person: dict, analysed_repos: list[dict]) -> bool:
            stack = "; ".join(dict.fromkeys(
                technology for repo in analysed_repos if not repo.get("error")
                for technology in repo.get("technologies", [])
            ))
            linked_rows = [row for profile in person["profiles"]
                           for row in rows_by_profile.get(profile.casefold(), [])]
            for row in linked_rows:
                scored = candidate_ranker.score_candidate(
                    {**row, "github_tech_stack": stack, "github_status": "done"},
                    rank_requirements, rank_matcher, threshold=screening_threshold,
                    min_matching_projects=min_matching_projects,
                )
                if scored["project_threshold_met"] is not True:
                    continue  # Repository scans cannot add resume projects.
                has_experience = bool(scored["experience_matched_technologies"])
                best_priority = "P1" if has_experience else "P2"
                if not scored["technology_threshold_met"] or scored["potential_priority"] != best_priority:
                    return True
            return False

    infos = [] if not targets else github_enricher.analyze_profiles(
        [p.profiles for p in targets], token, skip_forks, progress_cb, max_profiles=max_profiles, rate=rate,
        all_profiles=all_profiles, max_repos=max_repos, required_groups=required_groups,
        initial_repo_budget=initial_repo_budget, exhaustive=exhaustive,
        needs_more_evidence=needs_more_evidence, scan_method=scan_method,
    )
    infos = [*infos, *(github_enricher.GitHubInfo(profiles=[], status="no_github_profile",
                                                  notes=["No GitHub profile found in resume"]) for _ in without_link)]
    for p, info in zip([*with_link, *without_link], infos):
        p.github = info
        p.row.update(info.columns())
        activity = github_enricher.activity_summary(info.repositories)
        p.row["recent_repositories_count"] = activity["recent_repositories_count"]
        p.row["active_repositories_count"] = activity["active_repositories_count"]
        p.row["older_repositories_count"] = activity["older_repositories_count"]
        p.row["inactive_repositories_count"] = activity["inactive_repositories_count"]
        p.row["unknown_repositories_count"] = activity["unknown_repositories_count"]
        p.row["most_recent_github_activity"] = activity["most_recent_github_activity"]
        p.row["repository_activity_details"] = json.dumps(activity["repositories"], ensure_ascii=False)
        evidence = []
        for repo in info.repositories:
            if repo.get("excluded"):
                continue  # practice, tutorial, duplicate or code-less repositories are not evidence
            recorded = repo.get("technology_evidence")
            if recorded is None:
                recorded = [{"technology": tech, "type": "legacy_detection", "path": "",
                             "strength": "unspecified"} for tech in repo.get("technologies", [])]
            for item in recorded:
                evidence.append({**item, "repository": repo.get("repository", ""), "repository_url": repo.get("url", ""),
                                 "cache_refreshed_at": repo.get("cache_refreshed_at")})
        p.row["github_evidence_details"] = json.dumps(evidence, ensure_ascii=False)
        _link_project_repositories(p)
    return items


def _link_project_repositories(p: Processed) -> None:
    """Match the resume's projects to the analysed repositories (nothing to do without both)."""
    if p.github is None or p.project_result is None:
        return
    matches = project_repo_matcher.match_projects(p.project_result["projects"], p.github.repositories,
                                                  resume_links=p.repo_links)
    p.row["verified_project_repositories"] = json.dumps(matches, ensure_ascii=False)
    p.row["project_repo_match_confidence"] = "; ".join(f"{m['project_name']}: {m['confidence']}" for m in matches)
    flag = "Ambiguous project-repository match"
    flags = [f for f in str(p.row.get("evidence_review_flags", "")).split("; ") if f and f != flag]
    if any(m["requires_review"] for m in matches):
        flags.append(flag)
    p.row["evidence_review_flags"] = "; ".join(flags)


class GitHubPipeline:
    """Runs the GitHub analysis in ONE background thread, in batches.

    ``add`` is called with every resume once all of them have been read. Resumes with a GitHub link are
    collected into batches of ``batch_size`` and analysed one batch at a time with ``run_github``, so repositories
    shared between batches come from the cache and API quota is checked live before each batch. Resumes without a
    link never enter the pipeline. Never raises: a failed batch marks its rows ``github_status = failed``.
    Streamlit calls must stay on the main thread, so progress is exposed through ``status_text`` / ``repo_progress``
    for the caller to display while it ``wait``s.
    """

    def __init__(self, credentials, run_kwargs: Mapping[str, object], batch_size: int = 15) -> None:
        self.credentials = credentials
        self.run_kwargs = dict(run_kwargs)
        self.batch_size = max(1, batch_size)
        self.submitted = 0                       # resumes with a link handed to the pipeline
        self.completed = 0                       # ... whose GitHub analysis has finished
        self.repo_progress: tuple[int, int] = (0, 0)   # (done, total) repositories of the current batch
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.last_rate = None
        self._buffer: list[Processed] = []
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._thread = threading.Thread(target=self._work, name="github-pipeline", daemon=True)
        self._thread.start()

    def add(self, item: Processed) -> None:
        if item.row["status"] not in ("ok", "partial") or not item.profiles:
            return
        self._buffer.append(item)
        with self._lock:
            self.submitted += 1
        if len(self._buffer) >= self.batch_size:
            self._flush()

    def _flush(self) -> None:
        if self._buffer:
            self._queue.put(self._buffer)
            self._buffer = []

    def close(self) -> None:
        """No more resumes are coming: hand over the last partial batch."""
        self._flush()
        self._queue.put(None)

    def cancel(self) -> None:
        """Start no more batches; the one being analysed finishes (and its repositories are cached)."""
        self._cancelled.set()

    def wait(self, on_tick: Callable[["GitHubPipeline"], None] | None = None, interval: float = 0.25) -> None:
        while self._thread.is_alive():
            if on_tick is not None:
                on_tick(self)
            self._thread.join(interval)
        if on_tick is not None:
            on_tick(self)

    def status_text(self) -> str:
        with self._lock:
            done, total = self.repo_progress
            text = f"GitHub: {self.completed} of {self.submitted} candidates analysed"
        return text + (f" ({done} of {total} repositories in this batch)" if total else "")

    def _progress(self, done: int, total: int) -> None:
        with self._lock:
            self.repo_progress = (done, total)

    def _work(self) -> None:
        while True:
            batch = self._queue.get()
            if batch is None:
                return
            if self._cancelled.is_set():
                continue
            try:
                rate = github_enricher.total_rate_limit(self.credentials)
                self.last_rate = rate
                budget = rate.budget() if rate is not None else None
                if budget is not None:
                    all_profiles = bool(self.run_kwargs.get("all_profiles"))
                    needed = len({u.lower() for p in batch for u in (p.profiles if all_profiles else p.profiles[:1])})
                    if needed > budget:
                        self.warnings.append(
                            f"The GitHub API has {rate.remaining} of {rate.limit} requests left; a batch needed {needed} "
                            f"distinct profiles, so only the first {budget} were listed. The quota resets at "
                            f"{rate.reset_text()}.")
                run_github(batch, self.credentials, progress_cb=self._progress, max_profiles=budget, rate=rate,
                           **self.run_kwargs)
            except Exception as exc:  # noqa: BLE001 - a GitHub failure must never lose the resumes
                message = f"{type(exc).__name__}: {str(exc)[:120]}"
                self.errors.append(message)
                for p in batch:
                    if p.github is None:
                        p.row["github_status"] = "failed"
                        p.row["github_notes"] = f"GitHub analysis failed: {message}"
            finally:
                with self._lock:
                    self.completed += len(batch)
                    self.repo_progress = (0, 0)


_GITHUB_URL_USER = re.compile(r"github\.com/([A-Za-z0-9][A-Za-z0-9-]{0,38})", re.IGNORECASE)


def github_username(value: object) -> str:
    """The account in a GitHub profile or repository URL; "" if there is none."""
    match = _GITHUB_URL_USER.search(str(value or ""))
    return match.group(1) if match else ""


def github_items(entries: Iterable[tuple[str, str]]) -> list[Processed]:
    """Candidates known only by ``(phone, GitHub link)``, ready for the GitHub analysis without a resume. A value
    that is not a GitHub link stays in the output as an error row."""
    items = []
    for phone, link in entries:
        user = github_username(link)
        row: dict = {c: "" for c in ALL_COLUMNS}
        row.update(phone=phone, status="ok" if user else "error")
        if user:
            row.update(github_profile=github_enricher.profile_url(user), github_group=GITHUB_WITH_LINK)
        else:
            row.update(error_stage="input", error=f"Not a GitHub link: {link[:100]}")
        items.append(Processed(row, profiles=[user] if user else []))
    return items


def parse_github_lines(text: str) -> list[tuple[str, str]]:
    """``(phone, GitHub link)`` from lines such as ``9876501234, github.com/name``; the phone is optional."""
    entries = []
    for line in text.splitlines():
        cells = [c for c in re.split(r"[\s,;|]+", line.strip()) if c]
        if not cells:
            continue
        link = next((c for c in cells if "github.com" in c.lower()), "")
        phone = next((c for c in cells if c != link and _looks_like_phone(c)), "")
        entries.append((phone, link or line.strip()))
    return entries


def items_from_results(frame: pd.DataFrame) -> list[Processed]:
    """Candidates from a resume-analysis results file, so GitHub can be analysed without reading the resumes again.
    Rows that could not be read stay as they are."""
    items = []
    for record in frame.to_dict("records"):
        row: dict = {c: "" for c in ALL_COLUMNS}
        row.update(record)
        row["status"] = row["status"] or "ok"          # a download without diagnostic columns has no status
        user = github_username(row["github_profile"])
        row["external_projects"] = row["external_projects"] or str(record.get("project_names", ""))
        row["num_external_projects"] = row["num_external_projects"] or record.get("num_projects", "")
        names = [n for n in str(row["external_projects"]).split("; ") if n]
        projects = {"projects": [{"project_name": n, "description": "", "technologies": [], "links": []} for n in names]}
        items.append(Processed(row, project_result=projects, profiles=[user] if user else []))
    return items


def render_github_input(st) -> list[Processed]:
    """Who to analyse when GitHub runs without resume analysis."""
    previous = st.session_state.get("items")
    options = (["Results of the last run"] if previous else []) + ["Paste GitHub links", "Upload CSV"]
    choice = st.radio("Which candidates?", options, horizontal=True, key="github_source")
    if choice == "Results of the last run":
        return list(previous)
    if choice == "Paste GitHub links":
        pasted = st.text_area("One per line: phone, GitHub link", height=160, key="github_pasted",
                              placeholder="9876501234, https://github.com/username")
        return github_items(parse_github_lines(pasted))
    uploaded = st.file_uploader("A resume analysis results CSV, or a CSV with phone and GitHub link columns",
                                type=["csv"], key="github_csv")
    if uploaded is None:
        return []
    try:
        frame = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return []
    if {"github_profile", "tech_skills"} <= set(frame.columns):
        return items_from_results(frame)
    if len(frame.columns) < 2:
        st.error("The CSV needs a phone column and a GitHub link column.")
        return []
    cols = list(frame.columns)
    left, right = st.columns(2)
    phone_col = left.selectbox("Phone column", cols, index=guess_column(cols, ("phone", "mobile", "number")),
                               key="github_phone_col")
    link_col = right.selectbox("GitHub link column", cols, key="github_link_col",
                               index=guess_column(cols, ("github", "link", "url"), exclude=phone_col))
    return github_items((str(a).strip(), str(b).strip()) for a, b in zip(frame[phone_col], frame[link_col]))


def render_rank_step(st, current: pd.DataFrame | None, with_placement: bool = False) -> None:
    """Ranking on its own: the results of the last run, or an uploaded results CSV."""
    st.subheader("Rank candidates")
    label = "Rank a saved results CSV instead (optional)" if current is not None else "Results CSV to rank"
    saved = st.file_uploader(label, type=["csv"], key="saved_results")
    if saved is None:
        if current is None:
            st.info("Upload a results CSV, or tick 'Resume analysis' or 'GitHub analysis' and run it first.")
        else:
            render_jd_ranking(st, current, "run", with_placement)
        return
    try:
        previous = pd.read_csv(saved, dtype=str, keep_default_na=False)
    except Exception as e:
        st.error(f"Could not read CSV: {e}")
        return
    if "tech_skills" in previous.columns or "github_tech_stack" in previous.columns:
        render_jd_ranking(st, previous, "saved", with_placement)
    else:
        st.error("This is not a results file from this tool. Upload the output CSV, not the input list.")


def finish_without_link(items: list[Processed]) -> None:
    """Give resumes that never entered the GitHub pipeline (no link) their ``no_github_profile`` result."""
    run_github([p for p in items if not p.profiles and p.github is None])


def mark_github_skipped(items: list[Processed], reason: str) -> None:
    """Say why the GitHub step did not run: rows that have a profile get ``github_status`` "skipped" and the reason,
    so a blank github_* column is never a mystery (rows without a profile are explained by the normal analysis)."""
    for p in items:
        if p.profiles and p.row["status"] in ("ok", "partial"):
            p.row["github_status"] = "skipped"
            p.row["github_notes"] = reason


def _gemini_unreached(p: Processed) -> bool:
    return (p.row["status"] in ("ok", "partial") and bool(p.text.strip())
            and bool(_GEMINI_PROJECTS_UNREACHED.search(str(p.row.get("warnings", "")))))


def _github_unreached(p: Processed) -> bool:
    if p.github is None:
        return False
    messages = [*p.github.notes, *(str(r.get("error") or "") for r in p.github.repositories)]
    return any(_GITHUB_UNREACHED.search(m) for m in messages)


def _retry_gemini_projects(items: list[Processed], gemini, matcher: TechnologyMatcher) -> None:
    def one(p: Processed) -> None:
        p.row["warnings"] = "; ".join(w for w in str(p.row["warnings"]).split("; ")
                                      if w and not _GEMINI_PROJECTS_UNREACHED.fullmatch(w))
        # a second failure adds its warning again and keeps the previous projects
        p.project_result = _gemini_projects(gemini, p.text, p.row, p.project_result, matcher)
        _link_project_repositories(p)

    with ThreadPoolExecutor(max_workers=RETRY_PASS_WORKERS) as pool:
        list(pool.map(one, items))


def _retry_github(items: list[Processed], credentials, run_kwargs: Mapping[str, object],
                  on_tick: Callable[[GitHubPipeline], None] | None) -> None:
    before = [(p, p.github, dict(p.row)) for p in items]
    pipeline = GitHubPipeline(credentials, run_kwargs)
    for p in items:
        p.github = None
        pipeline.add(p)
    pipeline.close()
    pipeline.wait(on_tick)
    for p, info, row in before:
        # Never trade a partial result for nothing (e.g. the quota ran out before the re-try).
        if p.github is None or (info.status == "done" and p.github.status != "done"):
            p.github = info
            p.row.clear()
            p.row.update(row)


def retry_network_failures(
    items: list[Processed],
    *,
    gemini: gemini_fallback.GeminiClient | None = None,
    matcher: TechnologyMatcher | None = None,
    credentials=None,
    github_kwargs: Mapping[str, object] | None = None,
    on_status: Callable[[str], None] | None = None,
    pauses: tuple[float, ...] = NETWORK_RETRY_PAUSES,
) -> dict[str, int]:
    """Run again, after a pause, the Gemini and GitHub calls that failed because the service could not be reached.

    Call it once the first run has finished (the GitHub pipeline included). Gemini is re-tried when ``gemini`` and
    ``matcher`` are given, GitHub when ``credentials`` are. Other failures (private repository, unknown user, rate
    limit) are left alone. Returns how many resumes were affected and how many of them were recovered.
    """
    use_gemini = gemini is not None and matcher is not None

    def pending() -> tuple[list[Processed], list[Processed]]:
        return ([p for p in items if use_gemini and _gemini_unreached(p)],
                [p for p in items if credentials is not None and _github_unreached(p)])

    first_gemini, first_github = pending()
    for number, pause in enumerate(pauses, 1):
        for_gemini, for_github = pending()
        if not for_gemini and not for_github:
            break
        label = (f"Network errors: Gemini failed for {len(for_gemini)} and GitHub for {len(for_github)} resume(s). "
                 f"Re-try {number} of {len(pauses)}")
        if on_status:
            on_status(f"{label} starts in {pause:.0f} seconds...")
        time.sleep(pause)
        if on_status:
            on_status(f"{label} running...")
        if for_gemini:
            _retry_gemini_projects(for_gemini, gemini, matcher)
        if for_github:
            _retry_github(for_github, credentials, github_kwargs or {},
                          (lambda pipe: on_status(f"{label}: {pipe.status_text()}")) if on_status else None)
    left_gemini, left_github = pending()
    return {"gemini_failed": len(first_gemini), "gemini_recovered": len(first_gemini) - len(left_gemini),
            "github_failed": len(first_github), "github_recovered": len(first_github) - len(left_github)}


def retry_message(counts: Mapping[str, int]) -> tuple[str, str] | None:
    """The outcome of ``retry_network_failures`` as (level, text); None when nothing had to be re-tried."""
    parts, left = [], 0
    for key, label in (("gemini", "Gemini"), ("github", "GitHub")):
        failed, recovered = counts.get(f"{key}_failed", 0), counts.get(f"{key}_recovered", 0)
        if failed:
            parts.append(f"{label} recovered {recovered} of {failed}")
            left += failed - recovered
    if not parts:
        return None
    text = "Re-tried after network errors: " + ", ".join(parts) + " resume(s)."
    if left:
        text += " Check your internet connection and run the remaining ones again."
    return ("warning" if left else "info", text)


def profile_confidence_message(items: list[Processed]) -> tuple[str, str] | None:
    """How sure the profile detection is across the batch, as (level, text); None if nothing was found.

    Low confidence means the chosen account rests on weak evidence (for example a single repository link) or
    on a tie between accounts; see the github_candidates diagnostic column for the reasons."""
    counts = {"high": 0, "medium": 0, "low": 0}
    for p in items:
        level = p.row.get("github_confidence")
        if level in counts:
            counts[level] += 1
    found = sum(counts.values())
    if not found:
        return None
    text = (f"GitHub profile found in {found} resume(s): {counts['high']} high, {counts['medium']} medium, "
            f"{counts['low']} low confidence.")
    if counts["low"] or counts["medium"]:
        text += " Tick 'Add diagnostic columns' to see github_candidates (every account found, with the evidence)."
    return ("warning" if counts["low"] else "caption", text)


def github_limits_message(items: list[Processed], cap: int | None) -> tuple[str, str] | None:
    """Tell the user how many accounts hit the per-account repository cap (so the stack is from the newest repos only)."""
    capped = [p for p in items if p.github is not None and any("most recently updated were listed" in n for n in p.github.notes)]
    if not capped or cap is None:
        return None
    return ("caption", f"GitHub: {len(capped)} account(s) have more than {cap} repositories, so only the {cap} most recently "
                       "updated were listed for prioritization (raise 'Maximum repositories listed per account' "
                       "in the sidebar to change this).")


def parse_blocked_accounts(text: str) -> tuple[str, ...]:
    """GitHub account names to ignore, typed one per line or separated by commas ("github.com/name" is accepted too)."""
    names = []
    for part in re.split(r"[,\n;]+", text or ""):
        name = part.strip().rstrip("/").rsplit("/", 1)[-1].lstrip("@")
        if name and name.lower() not in {n.lower() for n in names}:
            names.append(name)
    return tuple(names)


def github_summary_messages(
    summary: dict[str, int], rate: github_enricher.RateLimit | None = None
) -> list[tuple[str, str]]:
    """Plain-language outcome of the GitHub step as (level, text); level is a Streamlit message type.

    Exists so a half-empty github_* column is never a mystery: every blank is explained here
    (and per row in the github_status / github_notes diagnostic columns).
    """
    out: list[tuple[str, str]] = []
    if summary.get("done"):
        out.append(("caption", f"GitHub: {summary['done']} resume(s) analysed."))
    if summary.get("skipped_rate_limit"):
        when = f" The limit resets at {rate.reset_text()}." if rate else ""
        if rate and not rate.authenticated:
            fix = "Add a GitHub token (5,000 requests/hour instead of 60), or re-run these rows after the reset."
        else:
            fix = "Re-run these rows after the limit resets."
        out.append(("warning", f"GitHub: {summary['skipped_rate_limit']} resume(s) were SKIPPED because the GitHub API "
                               f"request limit was too low for the whole batch.{when} {fix}"))
    if summary.get("rate_limited"):
        out.append(("warning", f"The GitHub API request limit interrupted profile listing for "
                               f"{summary['rate_limited']} resume(s)."))
    if summary.get("repository_rate_limited"):
        out.append(("warning", f"The GitHub API request limit interrupted repository scans for "
                               f"{summary['repository_rate_limited']} resume(s). Results may be incomplete."))
    if summary.get("bad_token"):
        out.append(("error", f"GitHub: {summary['bad_token']} resume(s) failed because the GitHub token is invalid or expired."))
    if summary.get("organisation"):
        out.append(("info", f"GitHub: {summary['organisation']} resume(s) pointed only at GitHub organisations (a company or "
                            f"project account, not a person) and no other account was found, so nothing was analysed for "
                            f"them. They were probably linked from a project, not the candidate's own profile."))
    if summary.get("user_not_found"):
        out.append(("info", f"GitHub: {summary['user_not_found']} profile(s) do not exist on GitHub (mistyped or placeholder "
                            f"usernames in the resume)."))
    if summary.get("failed_other"):
        out.append(("warning", f"GitHub: {summary['failed_other']} resume(s) failed for other reasons; tick 'Add diagnostic "
                               f"columns' to see github_notes."))
    if summary.get("no_github_profile"):
        out.append(("caption", f"GitHub: {summary['no_github_profile']} resume(s) contain no GitHub profile."))
    return out


def to_dataframe(items: list[Processed], include_raw_text: bool = False) -> pd.DataFrame:
    df = pd.DataFrame([dict(p.row) for p in items], columns=ALL_COLUMNS)    # copies: the GitHub thread may be writing
    if include_raw_text:
        df["raw_text"] = [p.text for p in items]
    return df


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """RFC 4180-compatible UTF-8 CSV, with a BOM for spreadsheet importers.

    CSV intentionally has no widths, wrapping, styles, or cell types. Values
    containing commas, quotes, or line breaks are quoted so Google Sheets and
    Excel import them as one cell. Use the XLSX download when visual formatting
    or text-typed phone numbers is required.
    """
    return df.to_csv(
        index=False,
        na_rep="",
        # Quote every field. This is valid RFC 4180 and makes the comma
        # delimiter unambiguous to spreadsheet importers with locale-specific
        # number/list separators.
        quoting=csv.QUOTE_ALL,
        lineterminator="\r\n",
    ).encode("utf-8-sig")


def output_columns(df: pd.DataFrame, include_diagnostics: bool = False) -> list[str]:
    """Columns shown in the results table and exported to CSV and Excel."""
    cols = list(OUTPUT_COLUMNS)
    if "technologies" in df.columns:
        # The whole-resume list also includes matches outside the exported sections.
        cols.append("technologies")
    if include_diagnostics:
        cols += DIAGNOSTIC_COLUMNS
    if "raw_text" in df.columns:          # only present when the sidebar option asked for it
        cols.append("raw_text")
    cols += [name for name in candidate_ranker.RANKING_COLUMNS if name in df.columns]
    cols += [name for name in EVIDENCE_COLUMNS if name in df.columns]
    cols += [name for name in github_enricher.GITHUB_COLUMNS if name not in cols and name in df.columns]
    return cols


_EXCEL_PHONE = re.compile(r"^\+?\d[\d ]*$")


def excel_safe_phone(value: object) -> str:
    """``08810931580`` -> ``="08810931580"``: Excel then shows the number as typed instead of dropping the
    leading zero or switching long numbers to scientific notation. Anything that is not plain digits is untouched."""
    text = str(value)
    return f'="{text}"' if _EXCEL_PHONE.match(text) else text


def table_csv_bytes(frame: pd.DataFrame, columns: list[str], excel_phone: bool = False) -> bytes:
    """UTF-8 (with BOM) CSV of ``frame[columns]``; ``excel_phone`` writes phones as ="..." (see ``excel_safe_phone``)."""
    out = sheet_cells.fit_frame(frame, columns)     # no cell over the spreadsheet limit (see sheet_cells)
    if excel_phone and "phone" in out.columns:
        out["phone"] = out["phone"].map(excel_safe_phone)
    return to_csv_bytes(out)


def output_csv_bytes(df: pd.DataFrame, include_diagnostics: bool = False, excel_phone: bool = False) -> bytes:
    """The downloadable output.csv: exactly the requested columns, in order, no row-number column.

    ``excel_phone=True`` writes phone numbers as ="..." so Excel keeps leading zeros (other tools,
    e.g. pandas, then see those extra characters).
    """
    return table_csv_bytes(df, output_columns(df, include_diagnostics), excel_phone)


def output_xlsx_bytes(df: pd.DataFrame, include_diagnostics: bool = False) -> bytes:
    """output.xlsx: the same columns as output.csv, with formatting (styled frozen header, column widths,
    wrapped text, phone numbers stored as text). Needs ``xlsxwriter``; raises ImportError without it."""
    return xlsx_export.dataframe_to_xlsx(df, output_columns(df, include_diagnostics))


def output_folder() -> Path:
    """Where every run's results are saved (``RESUME_OUTPUT_DIR``, else ``outputs`` in the tool's folder)."""
    return Path(os.environ.get("RESUME_OUTPUT_DIR") or _here / "outputs")


def save_output(name: str, data: bytes) -> Path | None:
    """Write one results file; None when it cannot be written (for example while it is open in Excel)."""
    path = output_folder() / name
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
    except OSError:
        return None
    return path


class LiveResults:
    """The results so far, shown, downloadable and saved while a run is still going.

    Redrawn at most every ``interval`` seconds (longer for a large table). Downloading does not interrupt the run.
    Main thread only.
    """

    def __init__(self, st, name: str, include_diag: bool, excel_phone: bool, interval: float = 5.0) -> None:
        self.st, self.name, self.interval = st, name, interval
        self.include_diag, self.excel_phone = include_diag, excel_phone
        self.slot = st.empty()
        self.due = 0.0
        self.drawn = 0

    def update(self, items: list[Processed], note: str, force: bool = False) -> None:
        started = time.monotonic()
        if not items or (not force and started < self.due):
            return
        df = to_dataframe(items)
        data = output_csv_bytes(df, self.include_diag, self.excel_phone)
        saved = save_output(f"{self.name}.csv", data)
        self.drawn += 1
        with self.slot.container():
            self.st.caption(f"{note}. " + (f"Saved to `{saved}`." if saved else "The results file could not be saved."))
            self.st.download_button(f"Download the {len(items)} result(s) ready now (.csv)", data,
                                    file_name=f"{self.name}_partial.csv", mime="text/csv",
                                    key=f"live_{self.drawn}", on_click="ignore")
            self.st.dataframe(sheet_cells.fit_frame(df, output_columns(df, self.include_diag)).astype(str),
                              hide_index=True)
        self.due = time.monotonic() + max(self.interval, 20 * (time.monotonic() - started))


def render_candidate_ranking(st, df: pd.DataFrame, include_diag: bool, excel_phone: bool) -> pd.DataFrame | None:
    """Collect role requirements and rank cached extraction rows on demand."""
    st.divider()
    st.subheader("Candidate Ranking & Prioritization")
    st.caption("Enter one technology or alternatives separated by OR. Only project, professional experience, and "
               "analysed GitHub technology evidence contributes to ranking.")
    entries = st.session_state.setdefault("ranking_requirements", [])
    with st.form("ranking_add_requirement", clear_on_submit=True):
        a, b = st.columns([5, 1])
        raw = a.text_input("Technology or alternative group", placeholder="Django OR FastAPI OR Flask")
        mandatory = b.selectbox("Type", ["Mandatory", "Optional"])
        add = st.form_submit_button("Add requirement")
    if add and raw.strip():
        try:
            candidate_ranker.normalize_requirements([(raw, mandatory == "Mandatory")], TechnologyMatcher())
        except ValueError as exc:
            st.error(str(exc))
        else:
            entries.append((raw.strip(), mandatory == "Mandatory"))
    for index, (raw, required) in enumerate(list(entries)):
        c1, c2 = st.columns([8, 1])
        c1.write(f"{'Mandatory' if required else 'Optional'}: {raw}")
        if c2.button("Remove", key=f"rank_remove_{index}"):
            entries.pop(index)
            st.rerun()
    threshold = st.slider("Minimum Technology Match (%)", 0, 100, 60)
    min_projects = st.slider("Minimum Matching Projects", 0, 20, 2)
    st.caption("Only distinct resume projects with a mandatory technology count. Project eligibility is unverified "
               "when individual project extraction is unavailable.")
    w1, w2, w3 = st.columns(3)
    weights = {
        "github": w1.number_input("GitHub evidence weight", min_value=0, value=50),
        "project": w2.number_input("Project evidence weight", min_value=0, value=30),
        "experience": w3.number_input("Experience evidence weight", min_value=0, value=20),
    }
    if st.button("Rank Candidates", type="primary"):
        if not entries:
            st.info("Add a requirement before ranking.")
        elif sum(weights.values()) == 0:
            st.error("At least one evidence weight must be positive.")
        else:
            st.session_state["ranking_config"] = (list(entries), threshold, dict(weights), min_projects)
    config = st.session_state.get("ranking_config")
    if config is None:
        return None
    try:
        matcher = TechnologyMatcher()
        requirements = candidate_ranker.normalize_requirements(config[0], matcher)
        ranked = pd.DataFrame(candidate_ranker.rank_candidates(
            df.to_dict("records"), requirements, matcher, config[2], config[1], config[3] if len(config) > 3 else 2,
        ))
    except (ValueError, DictionaryError, EngineUnavailable) as exc:
        st.error(f"Could not rank candidates: {exc}")
        return None
    counts = ranked["priority"].value_counts()
    metrics = st.columns(6)
    for column, (label, count) in zip(metrics, [
        ("Total", len(ranked)), ("Meeting thresholds", int(ranked["shortlisting_eligible"].sum())),
        *[(p, int(counts.get(p, 0))) for p in ("P1", "P2", "P3", "Unclassified")],
    ]):
        column.metric(label, count)
    show_all = st.checkbox("Show all candidates, including below threshold")
    selected = st.multiselect("Priority", ["P1", "P2", "P3", "Unclassified", "Pending Analysis", "Below Threshold"],
                              default=["P1", "P2", "P3", "Unclassified", "Pending Analysis", "Below Threshold"])
    p1_only = st.checkbox("P1 candidates only")
    min_match = st.slider("Filter minimum technology match (%)", 0, 100, 0)
    min_evidence = st.slider("Filter minimum evidence score", 0, 100, 0)
    technology = st.text_input("Filter by matched technology")
    filtered = ranked[ranked["priority"].isin(["P1"] if p1_only else selected)].copy()
    if not show_all:
        filtered = filtered[~filtered["priority"].isin(["Below Threshold", "Pending Analysis"])]
    filtered = filtered[(filtered["technology_match_percentage"] >= min_match)
                        & (filtered["evidence_score"] >= min_evidence)]
    if technology.strip():
        canonical = candidate_ranker._canonical(technology, matcher)
        if canonical is None:
            st.warning("Technology is not in the dictionary.")
            filtered = filtered.iloc[0:0]
        else:
            filtered = filtered[filtered.apply(
                lambda row: canonical in set(candidate_ranker._source_set(
                    ";".join(str(row[c]) for c in ("github_matched_technologies", "project_matched_technologies",
                                                   "experience_matched_technologies")), matcher)), axis=1,
            )]
    columns = ["phone", "resume_link", *candidate_ranker.RANKING_COLUMNS]
    st.dataframe(filtered[columns], hide_index=True, use_container_width=True)
    for index, row in filtered.iterrows():
        with st.expander(f"Evidence: {row.get('phone') or row.get('resume_link') or index}"):
            st.write({name: row[name] for name in candidate_ranker.RANKING_COLUMNS})
            for title, column in (("GitHub technology provenance", "github_evidence_details"),
                                  ("Project verification", "verified_project_repositories"),
                                  ("Experience attribution", "experience_evidence_details"),
                                  ("Internship attribution", "internship_evidence_details"),
                                  ("Repository activity", "repository_activity_details")):
                st.markdown(f"**{title}**")
                try:
                    detail = json.loads(row.get(column) or "null")
                except (TypeError, ValueError):
                    detail = None
                st.write(detail if detail else "Unavailable")
            st.caption(f"GitHub evidence quality: {row['github_evidence_quality']}; repository authorship is not inferred.")
    st.download_button("Download filtered ranking CSV", output_csv_bytes(filtered, include_diag, excel_phone),
                       file_name="candidate_ranking.csv", mime="text/csv", on_click="ignore")
    try:
        st.download_button("Download filtered ranking XLSX", output_xlsx_bytes(filtered, include_diag),
                           file_name="candidate_ranking.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore")
    except ImportError:
        pass
    return ranked


ASSESSMENT_REFRESH_SECONDS = 600        # the sheet changes daily; re-read it after this long, or on request


def load_assessments(st, key: str) -> dict[str, dict] | None:
    """``{phone: record}`` from the placement sheet, or None (with the reason on screen) when it cannot be read."""
    config = assessment_sheet.settings(st.secrets)
    if config is None:
        st.warning("The placement sheet is not set up: ASSESSMENT_SHEET_ID and the service account key are needed "
                   "(see the README).")
        return None
    reload = st.button("Reload sheet", key=f"{key}_reload", help="Use after the sheet has been updated.")
    saved = st.session_state.get("assessments")
    if reload or not saved or time.time() - saved[0] > ASSESSMENT_REFRESH_SECONDS:
        try:
            with st.spinner("Reading the placement sheet..."):
                saved = (time.time(), assessment_sheet.load(*config))
        except assessment_sheet.SheetError as exc:
            st.warning(f"Placement data was not added: {exc}.")
            return None
        st.session_state["assessments"] = saved
    return saved[1]


def add_assessments(st, results: list[dict], skills: list[tuple[str, ...]], key: str) -> tuple[list[dict], list[str]]:
    """``(results, table columns)`` of a ranking with the placement sheet's data added; unchanged if it cannot be
    read."""
    people = load_assessments(st, key)
    if people is None:
        return results, list(jd_ranker.RESULT_COLUMNS)
    areas = assessment_sheet.areas_for(skills)
    results = assessment_sheet.apply(results, people, areas)
    found = sum(any(r[c] for c in assessment_sheet.COLUMNS) for r in results)
    st.caption(f"**{found}** of {len(results)} candidates are in the placement sheet. " + (
        f"Among those with the same number of must-have skills, a higher level in **{', '.join(areas)}** ranks first."
        if areas else "None of these skills belongs to an assessed skill area, so levels do not change the order."))
    columns = list(jd_ranker.RESULT_COLUMNS)
    after = columns.index("must_have_matched") + 1
    columns[after:after] = assessment_sheet.COLUMNS
    return results, columns


def render_map_step(st, current: pd.DataFrame | None) -> None:
    """Placement data on its own: added to the results of the last run, or to any uploaded CSV with phone numbers."""
    st.subheader("Map placement data")
    label = "Use another CSV instead (optional)" if current is not None else "CSV with a phone column"
    uploaded = st.file_uploader(label, type=["csv"], key="map_file")
    frame = current
    if uploaded is not None:
        try:
            frame = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            return
    if frame is None:
        st.info("Upload a CSV with phone numbers, or run an analysis first.")
        return
    columns = list(frame.columns)
    phone = "phone" if "phone" in columns else columns[guess_column(columns, ("phone", "mobile", "contact", "number"))]
    if uploaded is not None and phone != "phone":
        phone = st.selectbox("Phone column", columns, index=columns.index(phone), key="map_phone_column")
    people = load_assessments(st, "map")
    if people is None:
        return
    rows = [assessment_sheet.describe(people.get(assessment_sheet.phone_key(value), {})) for value in frame[phone]]
    mapped = frame.drop(columns=[c for c in assessment_sheet.COLUMNS if c in frame.columns])
    after = mapped.columns.get_loc(phone) + 1
    for offset, column in enumerate(assessment_sheet.COLUMNS):
        mapped.insert(after + offset, column, [r[column] for r in rows])
    found = sum(any(r.values()) for r in rows)
    st.write(f"**{found}** of {len(rows)} candidates are in the placement sheet.")
    shown = [phone, *assessment_sheet.COLUMNS, *(c for c in ("resume_link",) if c in mapped.columns and c != phone)]
    st.dataframe(mapped[shown].astype(str), hide_index=True)
    st.download_button("Download with placement data (.csv)", table_csv_bytes(mapped, list(mapped.columns)),
                       file_name="mapped.csv", mime="text/csv", key="map_csv", on_click="ignore")
    try:
        st.download_button("Download with placement data (.xlsx)",
                           xlsx_export.dataframe_to_xlsx(sheet_cells.fit_frame(mapped, list(mapped.columns))),
                           file_name="mapped.xlsx", key="map_xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", on_click="ignore")
    except ImportError:
        pass


def render_jd_ranking(st, df: pd.DataFrame, key: str, with_placement: bool = False) -> None:
    """Rank the candidates in ``df`` against skills typed in or picked from a job description."""
    matcher = TechnologyMatcher()
    jd_key, must_key, good_key = f"{key}_jd", f"{key}_must", f"{key}_good"
    st.text_area("Job description (optional)", key=jd_key, height=150,
                 placeholder="Paste the JD here, then click 'Pick skills from JD'")

    def pick_skills() -> None:
        must, good = jd_ranker.skills_from_jd(st.session_state.get(jd_key, ""), matcher)
        st.session_state[must_key], st.session_state[good_key] = ", ".join(must), ", ".join(good)

    st.button("Pick skills from JD", key=f"{key}_pick", on_click=pick_skills)
    must_text = st.text_area("Must-have skills", key=must_key, height=70,
                             placeholder="Python, Django or FastAPI, SQL",
                             help="Separate skills with commas. Write 'Django or FastAPI' when either one is fine.")
    good_text = st.text_area("Good-to-have skills", key=good_key, height=70, placeholder="Docker, AWS")
    use_github = st.checkbox("Count GitHub in ranking", value=True, key=f"{key}_use_github",
                             help="Untick to rank on the resume only, for example for roles where code does not matter.")
    with st.expander("How the score works"):
        st.write("Candidates with more must-have skills come first. Among those, the score is higher when a skill "
                 "is shown in more places. Change how much each place counts, or set it to 0 to ignore it:")
        labels = {"experience": "Work experience / internship", "projects": "Projects", "github": "GitHub code",
                  "certifications": "Certifications", "listed": "Mentioned on resume"}
        weights = {
            source: column.number_input(labels[source], 0, 100, jd_ranker.DEFAULT_WEIGHTS[source], key=f"{key}_{source}",
                                        disabled=source == "github" and not use_github)
            for source, column in zip(labels, st.columns(len(labels)))
        }
    if not use_github:
        weights["github"] = 0
    must, unknown_must = jd_ranker.parse_skills(must_text, matcher)
    good, unknown_good = jd_ranker.parse_skills(good_text, matcher)
    if unknown := unknown_must + unknown_good:
        st.warning("Not in the skills dictionary, so ignored: " + ", ".join(unknown))
    if not must:
        st.info("Enter at least one must-have skill to see the ranking.")
        return
    try:
        results = jd_ranker.rank(df.to_dict("records"), must, good, matcher, weights)
    except ValueError as exc:
        st.error(str(exc))
        return
    if not results:
        st.info("There are no readable resumes to rank.")
        return
    everything = sum(r["must_have_matched"] == f"{len(must)} of {len(must)}" for r in results)
    st.write(f"**{len(results)}** candidates ranked. **{everything}** have all {len(must)} must-have skills.")
    columns = list(jd_ranker.RESULT_COLUMNS)
    if with_placement:
        results, columns = add_assessments(st, results, must + good, key)
    top_n = int(st.number_input("How many top candidates do you want? (top N)", 1, len(results),
                                min(30, len(results)), key=f"{key}_wanted"))
    ranked = pd.DataFrame(results[:top_n], columns=columns)
    st.dataframe(ranked, hide_index=True)
    st.download_button(f"Download top {top_n} (.csv)", table_csv_bytes(ranked, columns),
                       file_name="jd_ranking.csv", mime="text/csv", key=f"{key}_csv", on_click="ignore")
    try:
        st.download_button(f"Download top {top_n} (.xlsx)", xlsx_export.dataframe_to_xlsx(ranked), file_name="jd_ranking.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key=f"{key}_xlsx", on_click="ignore")
    except ImportError:
        pass
    job = st.session_state.get(jd_key, "").strip() or (
        f"Must-have skills: {must_text}\nGood-to-have skills: {good_text}")
    render_gemini_review(st, df, results, job, key, top_n, include_github=bool(weights["github"]))


REVIEW_COLUMNS = ["final_rank", "phone", "gemini_fit", "gemini_reason", "gemini_strengths", "gemini_gaps",
                  "must_have_matched", "score", "rank", "missing_skills", "resume_link", "github_profile"]
REVIEW_POOL_FACTOR = 3        # suggested pool, as a multiple of N, for finding strong profiles that were ranked lower
MAX_REVIEWS = 500


def shortlist(reviewed: list[dict], wanted: int) -> list[dict]:
    """The ``wanted`` best of the reviewed candidates, by Gemini fit. Ties, and candidates Gemini could not review,
    keep their skill-ranking order (the latter after all reviewed ones)."""
    def fit(candidate: dict) -> float:
        try:
            return float(candidate["gemini_fit"])
        except (KeyError, TypeError, ValueError):
            return -1.0

    best = sorted(reviewed, key=lambda c: (-fit(c), c["rank"]))[:wanted]
    return [{**c, "final_rank": position} for position, c in enumerate(best, 1)]


def _candidate_key(row: Mapping) -> tuple[str, str, str]:
    return tuple(str(row.get(c, "")) for c in ("phone", "resume_link", "github_profile"))


def review_with_gemini(client, candidates: list[dict], rows: list[Mapping], job: str,
                       progress_cb: Callable[[int, int], None] | None = None,
                       include_github: bool = True) -> list[dict]:
    """``candidates`` (ranking results) with Gemini's fit score, reason, strengths and gaps; order unchanged.

    A failed call leaves that candidate's fit empty and puts the error in ``gemini_reason``.
    """
    by_key = {_candidate_key(r): r for r in rows}
    out = [dict(c, gemini_fit="", gemini_reason="", gemini_strengths="", gemini_gaps="") for c in candidates]

    def one(candidate: dict) -> None:
        row = by_key.get(_candidate_key(candidate), {})
        profile = jd_ranker.candidate_profile(row, include_github)
        if not profile:
            candidate["gemini_reason"] = "Not reviewed: no projects, experience or skills to read"
            return
        try:
            review = gemini_fallback.review_candidate(client, job, profile)
        except gemini_fallback.GeminiError as exc:
            candidate["gemini_reason"] = f"Review failed: {exc}"
            return
        candidate.update(gemini_fit=review["fit_score"], gemini_reason=review["reason"],
                         gemini_strengths=review["strengths"], gemini_gaps=review["gaps"])

    with ThreadPoolExecutor(max_workers=8) as pool:
        for done, future in enumerate(as_completed([pool.submit(one, c) for c in out]), 1):
            future.result()
            if progress_cb:
                progress_cb(done, len(out))
    return out


def render_gemini_review(st, df: pd.DataFrame, results: list[dict], job: str, key: str, wanted: int,
                         include_github: bool = True) -> None:
    """Optional button: Gemini reads the best skill matches against the job and orders the top ``wanted``. Nothing is
    sent until it is pressed."""
    st.divider()
    st.markdown("**Shortlist with Gemini (optional)**")
    client = gemini_fallback.review_client(st.secrets)
    if client is None:
        st.caption("Set GEMINI_API_KEY (environment or Streamlit secrets) to enable the review.")
        return
    most = min(MAX_REVIEWS, len(results))
    wanted = min(wanted, most)
    # Reading exactly N is the cheapest; the key includes N so the number follows it.
    count = int(st.number_input("How many should Gemini read?", wanted, most, wanted, key=f"{key}_review_count_{wanted}",
                                help=f"Reading only your top {wanted} costs the least. Reading more, such as "
                                     f"{min(most, wanted * REVIEW_POOL_FACTOR)}, can find good profiles that skill "
                                     "matching placed lower."))
    top = results[:count]
    complete = results[0]["must_have_matched"].split(" of ")[-1]
    left_out = sum(r["must_have_matched"] == f"{complete} of {complete}" for r in results[count:])
    if left_out:
        st.warning(f"{left_out} more candidate(s) have all the must-have skills but will not be read. "
                   f"Increase the second number to {min(most, count + left_out)} to include them.")
    st.caption(f"Gemini ({client.model}) reads {count} of {len(results)} candidates, for about "
               f"${count * 0.0025:.2f} (about double from 2027). It gets the job description and their projects, "
               "experience and skills, without phone numbers or emails. It is a second opinion: check it before deciding.")
    # a saved review is shown only while the job and the reviewed candidates are the same
    signature = hashlib.sha256(json.dumps([job, include_github, [_candidate_key(r) for r in top]]).encode()).hexdigest()
    state_key = f"{key}_review"
    if st.button(f"Get top {wanted} with Gemini", key=f"{key}_review_button"):
        bar = st.progress(0.0, text="Reviewing...")
        reviewed = review_with_gemini(client, top, df.to_dict("records"), job,
                                      lambda done, total: bar.progress(done / total, text=f"{done}/{total} reviewed"),
                                      include_github)
        bar.empty()
        st.session_state[state_key] = (signature, reviewed)
    saved = st.session_state.get(state_key)
    if not saved or saved[0] != signature:
        return
    failed = sum(str(c["gemini_reason"]).startswith("Review failed") for c in saved[1])
    if failed:
        st.warning(f"Gemini could not review {failed} candidate(s). Press the button again to retry.")
    best = shortlist(saved[1], wanted)
    columns = REVIEW_COLUMNS + [c for c in assessment_sheet.COLUMNS if c in best[0]]
    table = pd.DataFrame(best)[columns]
    st.caption(f"Top {len(table)} by Gemini fit. A few points of difference is effectively a tie; 'rank' is the "
               "position from skill matching.")
    st.dataframe(table.astype(str), hide_index=True)
    st.download_button("Download shortlist (.csv)", table_csv_bytes(table, columns),
                       file_name="shortlist.csv", mime="text/csv", key=f"{key}_review_csv", on_click="ignore")
    try:
        st.download_button("Download shortlist (.xlsx)", xlsx_export.dataframe_to_xlsx(table), file_name="shortlist.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           key=f"{key}_review_xlsx", on_click="ignore")
    except ImportError:
        pass


# --------------------------------------------------------------------------- #
# Streamlit UI
# --------------------------------------------------------------------------- #

def _github_tokens(secrets: Mapping[str, object], manual_token: str) -> dict[str, str]:
    """Return tokens in priority order, with their configuration sources for logging."""
    environment_token = os.getenv("GITHUB_TOKEN")
    try:
        configured = secrets.get("GITHUB_TOKENS", ())
        secret_token = secrets.get("GITHUB_TOKEN")
    except FileNotFoundError:
        configured, secret_token = (), None
    configured = configured if isinstance(configured, (list, tuple)) else ()
    values = (
        ("the sidebar GitHub token", manual_token),
        *((f"GITHUB_TOKENS entry #{index}", value) for index, value in enumerate(configured, 1)),
        ("GITHUB_TOKEN in Streamlit secrets", secret_token),
        ("the GITHUB_TOKEN environment variable", environment_token),
    )
    tokens: dict[str, str] = {}
    for source, value in values:
        if isinstance(value, str) and value.strip():
            tokens.setdefault(value.strip(), source)
    return tokens


def _apply_shared_cache_secret(secrets: Mapping[str, object]) -> None:
    """Expose TECH_CACHE_URL (shared Postgres cache) from Streamlit secrets; an environment value wins."""
    if os.getenv("TECH_CACHE_URL"):
        return
    try:
        url = secrets.get("TECH_CACHE_URL")
    except FileNotFoundError:
        return
    if isinstance(url, str) and url.strip():
        os.environ["TECH_CACHE_URL"] = url.strip()


def main() -> None:
    import streamlit as st

    try:                                   # optional: GITHUB_TOKEN from a .env file
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass
    _apply_shared_cache_secret(st.secrets)

    st.set_page_config(page_title="Resume Extractor Tester", layout="wide")
    st.title("Resume Shortlisting")
    st.caption("Run any step on its own, or several together; they run in the order shown.")
    st.write("**What do you want to do?**")
    c1, c2, c3, c4 = st.columns(4)
    do_resume = c1.checkbox("Resume analysis", value=True, key="do_resume")
    st.session_state.setdefault("do_github", True)          # not value=: the skip button changes it
    run_gh = c2.checkbox("GitHub analysis", key="do_github")
    do_rank = c3.checkbox("Rank candidates", value=False, key="do_rank")
    do_map = c4.checkbox("Map placement data", value=False, key="do_map",
                         help="Optional: adds competency levels, TR status, bucket and coding exam score from the placement "
                              "sheet, matched by phone number. With 'Rank candidates', they appear in the ranking.")

    with st.sidebar:
        st.header("Options")
        workers = st.slider("Parallel downloads", 1, 50, DEFAULT_DOWNLOAD_WORKERS)
        include_diag = st.checkbox(
            "Add diagnostic columns to the CSV", value=True,
            help="status, error, review flags, per-project technologies (projects_summary), "
                 "unrecognised technologies and warnings. On by default so the download has the same columns, in "
                 "the same order, as run_batch_cli.py output.",
        )
        excel_phone = st.checkbox(
            "Excel-safe phone numbers", value=False,
            help="CSV only. Writes phones as =\"0881...\" so Excel keeps leading zeros and does not show long numbers "
                 "as 9.19E+11. Not needed for the .xlsx download (phones are stored as text there). Leave off for "
                 "Google Sheets and for other tools.",
        )
        include_raw = st.checkbox("Include raw extracted text in CSV", value=False)
        run_tech = st.checkbox("Run technology matcher", value=True)
        run_projects = st.checkbox("Extract projects (per-project technologies)", value=True)
        engine = st.selectbox("Matching engine", ["regex", "flashtext"], help="flashtext needs `pip install flashtext`")
        extra_text = st.text_area(
            "Extra technologies (this run only)",
            height=110,
            placeholder="Frontend: Redux, Svelte\nBackend: Hibernate\nGraphQL",
            help="One per line: 'Category: Name1, Name2' or just 'Name' (category Other). "
                 "To keep them permanently, add them to dictionaries/technologies_master.json.",
        )
        reuse_progress = st.checkbox(
            "Continue from saved progress", value=True,
            help="Resumes already read in an earlier run with the same settings are not read again, for example after "
                 f"the tab was closed. Saved on this computer for {progress_store.KEEP_DAYS} days. Untick to read "
                 "every resume again.",
        )
        st.subheader("GitHub")
        scan_method = st.selectbox(
            "Repository scan method", ("api", "clone"),
            format_func={"api": "GitHub API (token)", "clone": "Git clone"}.__getitem__,
            help="Git clone requires Git installed. GitHub API uses a token to fetch only the file tree and "
                 "selected files. API scans use API quota for repository contents as well as listing.",
        )
        if scan_method == "api" and st.checkbox(
            "Use Git clone when API quota is low", value=True, disabled=not run_gh,
            help="Reserve REST requests for profile listings. When Git is installed, read remaining repositories through Git.",
        ):
            scan_method = "hybrid"
        github_parallel_requests = st.slider(
            "Parallel GitHub API requests", min_value=1, max_value=github_enricher.MAX_PARALLEL_GITHUB_REQUESTS,
            value=github_enricher.DEFAULT_PARALLEL_GITHUB_REQUESTS, disabled=not run_gh,
            help="Maximum simultaneous GitHub API requests per batch. Applies to repository listing in both modes "
                 "and file downloads in API mode.",
        )
        gh_token = st.text_input(
            "GitHub token", type="password",
            help="You can enter a token here or configure GITHUB_TOKENS in Streamlit secrets. A token is required for "
                 "API scans and optional for Git clone.",
        )
        tokens = _github_tokens(st.secrets, gh_token) if run_gh else {}
        if run_gh and not tokens:
            if scan_method != "clone":
                st.warning("Enter or configure a GitHub token to scan repositories through the API.")
            else:
                st.warning("Without a token, GitHub allows 60 API requests per hour. A batch with more than "
                           "about 55 GitHub profiles may be analysed in part.")
        skip_forks = st.checkbox("Skip forked repositories", value=True, help="Forks are mostly other people's code.")
        max_repos = int(st.number_input(
            "Maximum repositories listed per account", min_value=10, max_value=500,
            value=github_enricher.MAX_REPOS_PER_ACCOUNT, step=10,
            help="GitHub organisations and very large accounts are capped during listing. This limit is separate "
                 "from the number selected for analysis.",
        ))
        initial_repo_budget = int(st.number_input(
            "Initial repositories to analyze per candidate", min_value=1, max_value=500, value=15,
            help="Cached repositories are reused. Other repositories are prioritized from metadata before scanning.",
        ))
        exhaustive_gh = st.checkbox("Analyze all listed repositories", value=False,
                                    help="Disables the initial scan budget when completeness is required.")
        relevance_text = st.text_area(
            "GitHub relevance requirements (optional)", height=75,
            placeholder="Python\nDjango OR FastAPI OR Flask\nPostgreSQL",
            help="One mandatory technology or OR group per line. These hints determine the order of repository scans.",
        )
        blocked_text = st.text_area(
            "GitHub accounts to ignore (one per line)", height=70, placeholder="some-company\nsome-course-org",
            help="Names that should never be taken as a candidate's profile. Well-known organisations "
                 "(google, linkedin, microsoft, ...) are already ignored.",
        )
        all_profiles = st.checkbox(
            "Analyse every GitHub account found (not only the best match)", value=False,
            help="Off (recommended): only the account that best looks like the candidate's own is analysed; the others "
                 "are listed in github_notes. On: the repositories of every account mentioned are merged, which mixes "
                 "in other people's and organisations' work.",
        )
        gemini_client = gemini_fallback.from_environment(st.secrets)
        use_gemini = st.checkbox(
            "Use Gemini to find projects and experience (and read unreadable PDFs)", value=gemini_client is not None,
            disabled=gemini_client is None,
            help="More accurate project names and counts. Every resume's text is sent to Gemini with phone numbers, "
                 "emails and LinkedIn links removed (unreadable PDFs are sent as files). Use a paid API key. If a call "
                 "fails, the rule-based result is kept. Needs GEMINI_API_KEY in the environment or Streamlit secrets.",
        )
        if gemini_client is None:
            st.caption("Set GEMINI_API_KEY (environment or Streamlit secrets) to enable Gemini.")
        st.caption(f"section_detector: `{section_detector.__file__}`")
        st.caption(f"technology_matcher: `{technology_matcher.__file__}`")
        st.caption(f"project_extractor: `{project_extractor.__file__}`")
        st.caption("Detector, matcher and extractor are rebuilt on every run, so edits to the modules "
                   "or the dictionary JSON files are picked up.")

    entries: list[tuple[str, str]] = []
    only_github: list[Processed] = []
    if do_resume:
        tab_paste, tab_csv = st.tabs(["Paste list", "Upload CSV"])
        paste_entries: list[tuple[str, str]] = []
        csv_entries: list[tuple[str, str]] = []

        with tab_paste:
            pasted = st.text_area(
                "One per line: phone, link",
                height=160,
                placeholder="+91 98765 43210, https://example.com/resume1.pdf\n9876501234 https://drive.google.com/file/d/XXXX/view",
                key="pasted",
            )
            if pasted.strip():
                paste_entries = parse_pasted(pasted)

        with tab_csv:
            uploaded = st.file_uploader("CSV with a phone column and a resume-link column", type=["csv"])
            if uploaded is not None:
                try:
                    src = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
                except Exception as e:
                    st.error(f"Could not read CSV: {e}")
                    src = None
                if src is not None and len(src.columns) >= 2:
                    cols = list(src.columns)
                    c1, c2 = st.columns(2)
                    p_idx = guess_column(cols, ("phone", "mobile", "cell", "whatsapp", "contact", "number"))
                    phone_col = c1.selectbox("Phone column", cols, index=p_idx)
                    l_idx = guess_column(cols, ("resume", "cv", "link", "url", "drive"), exclude=phone_col)
                    link_col = c2.selectbox("Resume link column", cols, index=l_idx)
                    csv_entries = [
                        (str(a).strip(), str(b).strip())
                        for a, b in zip(src[phone_col], src[link_col])
                    ]
                    st.caption(f"{len(csv_entries)} rows loaded")
                elif src is not None:
                    st.error("CSV needs at least two columns (phone, resume link).")

        st.divider()
        # Streamlit cannot tell which tab is open, so use the first tab with input.
        source, entries = next(
            ((name, e) for name, e in (
                ("Upload CSV", csv_entries), ("Paste list", paste_entries),
            ) if e),
            ("", []),
        )
        st.write(f"**{len(entries)}** resume(s) queued" + (f" (from the *{source}* tab)" if source else ""))

    elif run_gh:
        only_github = render_github_input(st)
        st.write(f"**{len(only_github)}** candidate(s) queued for GitHub analysis")

    # A run that did not reach its end was paused (or cut off by another click); the Run button then resumes it.
    unfinished = (do_resume or run_gh) and st.session_state.get("run_unfinished", False)
    paused_note = st.empty()
    if unfinished:
        done = st.session_state.get("run_done")
        paused_note.warning(
            ("Paused during the GitHub analysis. " if st.session_state.get("run_step") == "github" else
             f"Paused after {done[0]} of {done[1]} resumes. " if done else "Paused. ")
            + "Finished work is saved, and the results so far are below. Press Resume to continue.")
    auto_run = st.session_state.pop("auto_run", False)       # set by the skip button: carry on without GitHub
    clicked = (do_resume or run_gh) and st.button("Resume" if unfinished else "Run", type="primary",
                                                  key="run_button", disabled=not (entries or only_github))
    if clicked or (auto_run and (entries or only_github)):
        paused_note.empty()
        detector = SectionDetector()
        matcher, extractor, shared = None, None, None
        if do_resume and (run_tech or run_projects):
            try:
                shared = TechnologyMatcher(engine=engine, extra_technologies=parse_extra_technologies(extra_text))
            except (EngineUnavailable, DictionaryError) as e:
                st.error(f"Technology matcher could not be created: {e}")
                return
            matcher = shared if run_tech else None
            extractor = ProjectExtractor(shared) if run_projects else None
        if not unfinished:                                   # a resumed run keeps its file and results
            st.session_state["run_name"] = time.strftime("results_%Y-%m-%d_%H-%M-%S")
            st.session_state["items"] = []
        st.session_state.update(run_unfinished=True, run_done=None, run_step="resumes")
        pause_slot = st.empty()
        # any click reruns the page, which stops this run at its next progress update
        pause_slot.button("Pause", key="pause_button", help="Stops after the resumes being read now.")
        skip_slot = st.empty()

        def skip_github() -> None:                           # runs before the next rerun draws the page
            st.session_state["do_github"] = False
            if st.session_state.get("run_step") != "github":
                st.session_state["auto_run"] = True          # the resumes are still being read: go on with those
                return
            done_items = st.session_state.get("items") or []
            mark_github_skipped([p for p in done_items if p.github is None], "GitHub analysis stopped by the user")
            finish_without_link(done_items)
            st.session_state["run_unfinished"] = False

        if do_resume and run_gh:
            skip_slot.button("Skip GitHub analysis", key="skip_github_button", on_click=skip_github,
                             help="Keeps the resume results and drops the GitHub step.")
        bar = st.progress(0.0, text="Starting...")
        t0 = time.perf_counter()
        st.session_state["github_summary"] = None            # never show a previous run's outcome
        st.session_state["retry_message"] = None

        # Two steps, one after the other: first every resume is read, then the GitHub accounts found in them are
        # analysed. The GitHub preconditions are checked first, so a missing token is reported straight away.
        pipeline: GitHubPipeline | None = None
        credentials = None
        skip_reason = ""
        token_key = ""
        if run_gh:
            # A pause belongs to the tokens that hit the limit: a different or added token is not paused.
            token_key = hashlib.sha256("\n".join(tokens).encode()).hexdigest()[:16]
            retry_at, paused_tokens = st.session_state.get("github_retry_at", (0.0, ""))
            if paused_tokens != token_key:
                retry_at = 0.0
            if scan_method != "clone" and not tokens:
                st.error("GitHub analysis skipped. Enter or configure a token for API scanning.")
                skip_reason = "GitHub analysis not run: API scanning needs a GitHub token"
            elif scan_method == "clone" and not github_enricher.git_available():
                st.error("GitHub analysis skipped. Git clone requires the `git` command. GitHub profiles are still listed.")
                skip_reason = "GitHub analysis not run: Git clone needs the `git` command"
            elif retry_at > time.time():
                when = time.strftime("%H:%M:%S", time.localtime(retry_at))
                st.warning(f"GitHub analysis paused until {when} because the API rate limit was reached "
                           "(adding or changing a token lifts the pause).")
                skip_reason = f"GitHub analysis not run: API rate limit reached, paused until {when}"
            else:
                credentials = github_enricher.GitHubCredentials(
                    tuple(tokens), token_sources=tokens, max_parallel_requests=github_parallel_requests,
                )
                try:
                    requirement_entries = [(line.strip(), True) for line in relevance_text.splitlines() if line.strip()]
                    if not requirement_entries:
                        requirement_entries = list(st.session_state.get("ranking_requirements", []))
                    repo_requirements = candidate_ranker.normalize_requirements(
                        requirement_entries, shared or TechnologyMatcher())
                    required_groups = tuple(req.technologies for req in repo_requirements if req.mandatory)
                except (ValueError, DictionaryError, EngineUnavailable) as exc:
                    st.warning(f"GitHub relevance requirements ignored: {exc}")
                    required_groups = ()
                screening_config = st.session_state.get("ranking_config")
                pipeline = GitHubPipeline(credentials, dict(
                    skip_forks=skip_forks, all_profiles=all_profiles, max_repos=max_repos,
                    required_groups=required_groups, initial_repo_budget=initial_repo_budget,
                    exhaustive=exhaustive_gh, scan_method=scan_method,
                    screening_threshold=screening_config[1] if screening_config else 60,
                    min_matching_projects=screening_config[3] if screening_config and len(screening_config) > 3 else 2,
                ))

        step = "Step 1 of 2: " if pipeline is not None else ""
        github_step = "Step 2 of 2: " if do_resume else ""

        live = LiveResults(st, st.session_state["run_name"], include_diag, excel_phone)
        order = {entry: i for i, entry in enumerate(entries)}
        finished: dict[tuple[str, str], Processed] = {}

        def keep(item: Processed) -> None:
            finished[(item.row["phone"], item.row["resume_link"])] = item

        def show_progress(done: int, total: int) -> None:    # main thread only: Streamlit is not thread-safe
            st.session_state["run_done"] = (done, total)
            bar.progress(done / total, text=f"{step}{done}/{total} resumes read")
            ready = [finished[key] for key in sorted(finished, key=lambda k: order.get(k, len(order)))]
            st.session_state.update(items=ready, include_raw=include_raw, elapsed=time.perf_counter() - t0)
            live.update(ready, f"{done} of {total} resumes read", force=done == total)

        status = st.empty()
        gemini_counts: dict[str, int] = {}
        store = None
        st.session_state["reused_message"] = None
        try:
            if do_resume:
                gemini_used = gemini_client if use_gemini else None
                store = progress_store.ProgressStore(
                    [run_tech, run_projects, engine, extra_text, sorted(parse_blocked_accounts(blocked_text)),
                     getattr(gemini_used, "model", None)],
                    version=progress_store.code_version(_here),
                )
                store.reuse = reuse_progress or bool(unfinished)       # resuming never starts over
                items = run_batch(
                    entries, detector, workers,
                    progress_cb=show_progress,
                    matcher=matcher,
                    extractor=extractor,
                    blocked_accounts=parse_blocked_accounts(blocked_text),
                    gemini=gemini_client if use_gemini else None,
                    store=store,
                    on_item=keep,
                )
                st.session_state["items"] = items
                if store.reused:
                    st.session_state["reused_message"] = (
                        f"{len(store.reused)} of {len(items)} resume(s) were already read in an earlier run and were "
                        "reused" + (f" ({len(store.older)} of them before the tool was last updated)" if store.older
                                    else "") + ". To read them again, untick 'Continue from saved progress' in the "
                        "sidebar.")
                # Gemini calls lost to a network drop are made again before moving on.
                gemini_counts = retry_network_failures(
                    items,
                    gemini=gemini_client if use_gemini else None,
                    matcher=extractor.matcher if extractor is not None else None,
                    on_status=status.caption,
                )
                status.empty()
                for item in items:                    # including those Gemini answered on the re-try
                    save_progress(store, item)
            else:
                items = only_github
                for item in items:
                    item.github = None                 # a result from an earlier run is replaced
                st.session_state.update(items=items, include_raw=include_raw)
            if pipeline is not None:
                for item in items:
                    pipeline.add(item)
        finally:
            if pipeline is not None:
                pipeline.close()                          # always release the worker, even if reading failed
        bar.empty()
        st.caption(github_group_message(items))

        if skip_reason:
            mark_github_skipped(items, skip_reason)
        elif pipeline is not None:
            if pipeline.submitted:
                gbar = st.progress(0.0, text=f"{github_step}starting the GitHub analysis...")

                def tick(pipe: GitHubPipeline) -> None:
                    done, total = pipe.repo_progress
                    gbar.progress(done / total if total else 0.0, text=f"{github_step}{pipe.status_text()}")
                    st.session_state["elapsed"] = time.perf_counter() - t0
                    live.update(items, pipe.status_text())

                st.session_state["run_step"] = "github"
                try:
                    pipeline.wait(tick)
                except BaseException:
                    pipeline.cancel()
                    raise
                gbar.empty()
                finish_without_link(items)
                for message in pipeline.warnings:
                    st.warning(message)
                if pipeline.errors:
                    st.warning(f"GitHub analysis failed for some resumes: {pipeline.errors[0]}")
                rate = pipeline.last_rate
                st.session_state["github_retry_at"] = (max(
                    credentials.retry_at, rate.reset if rate is not None and rate.remaining == 0 else 0,
                ), token_key)
                st.session_state["github_max_repos"] = max_repos
                if credentials.retry_at > time.time():
                    when = time.strftime("%H:%M:%S", time.localtime(credentials.retry_at))
                    st.caption(f"GitHub API requests can resume after {when}.")
                st.session_state["github_summary"] = (
                    github_enricher.summarize(p.github for p in items if p.github is not None), rate,
                )
            else:
                pipeline.wait()
                finish_without_link(items)
                st.info("No GitHub profile was found in any resume, so there was nothing to analyse.")

        # GitHub calls lost to a network drop are made again, so a short outage does not leave candidates incomplete.
        status = st.empty()
        github_ran = pipeline is not None and pipeline.submitted > 0
        github_counts = retry_network_failures(
            items,
            credentials=credentials if github_ran else None,
            github_kwargs=pipeline.run_kwargs if github_ran else None,
            on_status=status.caption,
        )
        status.empty()
        st.session_state["retry_message"] = retry_message(
            {**gemini_counts, **{k: v for k, v in github_counts.items() if k.startswith("github_")}})
        if github_counts["github_failed"]:
            st.session_state["github_summary"] = (
                github_enricher.summarize(p.github for p in items if p.github is not None), pipeline.last_rate,
            )
        st.session_state["items"] = items
        st.session_state.pop("ranking_config", None)
        st.session_state["include_raw"] = include_raw
        st.session_state["elapsed"] = time.perf_counter() - t0
        st.session_state["run_unfinished"] = False
        pause_slot.empty()
        skip_slot.empty()
        live.slot.empty()                                    # the full results follow

    items = st.session_state.get("items")
    if not items:
        if do_rank:
            st.divider()
            render_rank_step(st, None, do_map)
        elif do_map:
            st.divider()
            render_map_step(st, None)
        return

    df = to_dataframe(items, st.session_state.get("include_raw", False))
    if name := st.session_state.get("run_name"):
        # Saved on every redraw, so a paused run's file holds everything that is on screen.
        saved = save_output(f"{name}.csv", output_csv_bytes(df, include_diag, excel_phone))
        try:
            save_output(f"{name}.xlsx", output_xlsx_bytes(df, include_diag))
        except ImportError:
            pass
        if saved:
            st.success(f"Results saved to `{saved}` (and .xlsx).")
    ok = int((df["status"] == "ok").sum())
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Processed", len(df))
    m2.metric("Succeeded", ok)
    m3.metric("Failed / partial", len(df) - ok)
    m4.metric("Wall time (s)", f"{st.session_state.get('elapsed', 0):.1f}")

    if reused := st.session_state.get("reused_message"):
        st.info(reused)
    if retried := st.session_state.get("retry_message"):
        getattr(st, retried[0])(retried[1])
    for level, text in github_summary_messages(*(st.session_state.get("github_summary") or ({}, None))):
        getattr(st, level)(text)
    confidence = profile_confidence_message(items)
    if confidence:
        getattr(st, confidence[0])(confidence[1])
    limits = github_limits_message(items, st.session_state.get("github_max_repos"))
    if limits:
        getattr(st, limits[0])(limits[1])
    github_infos = [p.github for p in items if p.github is not None]
    if github_infos:
        if any(info.analysis_metrics.get("git_fallback_scans", 0) for info in github_infos):
            st.caption("Some repositories were scanned through Git to preserve API quota for profile listings.")
        st.caption("GitHub repository analysis: "
                   f"{sum(info.cached_repos for info in github_infos)} cached, "
                   f"{sum(info.selected_repos for info in github_infos)} selected per candidate, "
                   f"{sum(info.deferred_repos for info in github_infos)} deferred, "
                   f"{sum(info.empty_repos for info in github_infos)} empty, "
                   f"{sum(info.analysis_failures for info in github_infos)} failed. "
                   "Shared repositories are scanned once. Deferred repositories are awaiting analysis.")

    st.divider()
    if do_rank:
        render_rank_step(st, df, do_map)
    elif do_map:
        render_map_step(st, df)

    if st.checkbox("Show advanced ranking (P1 / P2 / P3)"):
        ranked = render_candidate_ranking(st, df, include_diag, excel_phone)
        if ranked is not None:
            df = ranked

    st.download_button(
        "Download .csv (data only)", data=output_csv_bytes(df, include_diag, excel_phone), file_name="output.csv",
        mime="text/csv", on_click="ignore")
    try:
        xlsx_data: bytes | None = output_xlsx_bytes(df, include_diag)
    except ImportError:
        xlsx_data = None
        st.info("For the formatted Excel / Google Sheets download, install xlsxwriter:  pip install xlsxwriter")
    if xlsx_data is not None:
        st.download_button(
            "Download .xlsx (recommended for Google Sheets)", data=xlsx_data, file_name="output.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary", on_click="ignore")
    st.caption("CSV is data-only: it cannot retain column widths, wrapping, or header styles. For Google Sheets, "
               "use the XLSX download and File > Import > Upload. If importing CSV, untick 'Convert text to numbers, "
               "dates and formulas' to preserve phone numbers with leading zeros.")
    csv_cols = output_columns(df, include_diag)
    st.download_button(
        "Download full data (.json, nothing shortened)",
        data=df[csv_cols].to_json(orient="records", force_ascii=False, indent=1).encode("utf-8"),
        file_name="output_full.json", mime="application/json", on_click="ignore")
    st.caption(f"Spreadsheet cells hold at most {sheet_cells.MAX_CELL_CHARS:,} characters. The CSV / XLSX keep the "
               "strongest GitHub evidence entries of a longer cell and say how many were left out; the JSON "
               "download has everything.")
    # Text only: mixed ""/number columns would otherwise break the table, and the table never shows more than the CSV.
    st.dataframe(sheet_cells.fit_frame(df, csv_cols).astype(str), hide_index=True)

    failed = df[df["status"] != "ok"]
    if len(failed):
        st.subheader("Failures")
        st.dataframe(failed[["phone", "resume_link", "status", "error_stage", "error"]])

if __name__ == "__main__":
    main()
