"""Optional Gemini fallback for the rule-based resume pipeline (off unless an API key is configured).

The rules always run first and stay the source of truth. Gemini is only asked about the two cases the rules
could not handle:

* **Unreadable PDFs** (no text layer and OCR missing/failed): Gemini reads the PDF and returns its text; the
  normal rule-based pipeline then runs on that text, exactly as it would for OCR output.
* **Zero projects found**: Gemini lists the projects written in the resume. Every returned project must be
  traceable to the resume text (its name has to appear there); technologies are then identified by the local
  dictionary matcher, never taken from the model. Results are flagged ``needs_review`` and tagged ``gemini``.

Configuration: ``GEMINI_API_KEY`` (environment, ``.env`` or Streamlit secrets), optional ``GEMINI_MODEL`` and
``GEMINI_MAX_CALLS`` (spend cap per process, default 500). Uses the REST API through ``requests`` (no SDK). The key
is never logged. Use a paid-tier key: free-tier requests may be used to improve Google's products.

Core modules (section_detector, technology_matcher, project_extractor) do not import this file.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
from typing import Any

import requests

__all__ = ["GeminiClient", "GeminiError", "from_environment", "recover_projects", "read_pdf_text"]

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_PDF_BYTES = 15 * 1024 * 1024
MAX_TEXT_CHARS = 60_000
MAX_PROJECTS = 15
RETRY_STATUS = {429, 500, 502, 503, 504}


class GeminiError(Exception):
    """A Gemini call failed; callers treat this as 'no help available', never as a resume failure."""


class GeminiClient:
    def __init__(self, api_key: str, model: str | None = None, max_calls: int | None = None,
                 timeout: float = 90.0, concurrency: int = 4) -> None:
        if not api_key.strip():
            raise GeminiError("empty API key")
        self._key = api_key.strip()
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        self.max_calls = max_calls if max_calls is not None else int(os.environ.get("GEMINI_MAX_CALLS", 500))
        self.timeout = timeout
        self.calls = 0
        self._lock = threading.Lock()
        self._slots = threading.BoundedSemaphore(concurrency)

    def generate_json(self, parts: list[dict], schema: dict) -> Any:
        """One structured-output request; returns the parsed JSON. Raises GeminiError."""
        with self._lock:
            if self.calls >= self.max_calls:
                raise GeminiError(f"call limit reached ({self.max_calls}); raise GEMINI_MAX_CALLS")
            self.calls += 1
        body = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json", "responseSchema": schema},
        }
        url = ENDPOINT.format(model=self.model)
        headers = {"x-goog-api-key": self._key, "Content-Type": "application/json"}
        last = "unknown error"
        for attempt in range(1, 4):
            try:
                with self._slots:
                    response = requests.post(url, json=body, headers=headers, timeout=self.timeout)
            except requests.RequestException as exc:
                last = type(exc).__name__
            else:
                if response.status_code == 200:
                    try:
                        text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                        return json.loads(text)
                    except (KeyError, IndexError, ValueError, TypeError):
                        raise GeminiError("unexpected response shape (blocked or truncated)") from None
                last = f"HTTP {response.status_code}"
                if response.status_code not in RETRY_STATUS:
                    raise GeminiError(last)
            time.sleep(1.5 * attempt)
        raise GeminiError(f"{last} after 3 attempts")


def from_environment(secrets: Any = None) -> GeminiClient | None:
    """A client when GEMINI_API_KEY is set (environment first, then ``secrets``); otherwise None."""
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key.strip() and secrets is not None:
        try:
            value = secrets.get("GEMINI_API_KEY")
        except Exception:  # noqa: BLE001 - no secrets file
            value = None
        key = value if isinstance(value, str) else ""
    return GeminiClient(key) if key.strip() else None


# --------------------------------------------------------------------------- #
# 1. Unreadable PDF -> text
# --------------------------------------------------------------------------- #

_TEXT_SCHEMA = {"type": "OBJECT", "properties": {"text": {"type": "STRING"}}, "required": ["text"]}


def read_pdf_text(client: GeminiClient, data: bytes) -> str:
    """The text of a PDF with no text layer, in reading order. Raises GeminiError."""
    if len(data) > MAX_PDF_BYTES:
        raise GeminiError("PDF too large to send")
    parts = [
        {"inline_data": {"mime_type": "application/pdf", "data": base64.b64encode(data).decode("ascii")}},
        {"text": "Transcribe this resume exactly as written, in reading order, one line per visual line. "
                 "Keep section headings, bullet text, links and numbers verbatim. Do not summarise, correct, "
                 "translate or add anything. If a page is unreadable, skip it."},
    ]
    result = client.generate_json(parts, _TEXT_SCHEMA)
    text = str(result.get("text", "")) if isinstance(result, dict) else ""
    return text.replace("\x00", "")


# --------------------------------------------------------------------------- #
# 2. Zero projects -> projects
# --------------------------------------------------------------------------- #

_PROJECTS_SCHEMA = {
    "type": "OBJECT",
    "properties": {"projects": {"type": "ARRAY", "items": {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "description": {"type": "STRING"},
            "technologies": {"type": "ARRAY", "items": {"type": "STRING"}},
            "dates": {"type": "STRING"},
        },
        "required": ["name", "description", "technologies"],
    }}},
    "required": ["projects"],
}

_PROMPT = (
    "Below is a candidate's resume text. List the personal, academic, freelance or open-source PROJECTS "
    "it describes (software or technical work the candidate built), even when there is no 'Projects' heading. "
    "Rules: include only projects explicitly written in the text; copy each name exactly as written; "
    "'description' is one or two sentences using the resume's own wording; 'technologies' lists only tools "
    "the resume names for that project. Do NOT list jobs, internships, courses, certificates or education as "
    "projects. Do not invent anything. If the resume describes no projects, return an empty list.\n\n"
    "RESUME TEXT:\n"
)


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def recover_projects(client: GeminiClient, text: str) -> list[dict]:
    """Projects Gemini finds in ``text``, verified against it. Raises GeminiError.

    Each item: ``{"name", "description", "technologies" (as listed by the model), "dates"}``. A project whose
    name is not in the resume text is dropped (guards against invented projects).
    """
    result = client.generate_json([{"text": _PROMPT + text[:MAX_TEXT_CHARS]}], _PROJECTS_SCHEMA)
    raw = result.get("projects", []) if isinstance(result, dict) else []
    haystack = _normalize(text)
    projects: list[dict] = []
    seen: set[str] = set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        key = _normalize(name)
        if not key or key in seen or key not in haystack:
            continue
        seen.add(key)
        techs = item.get("technologies", [])
        projects.append({
            "name": name,
            "description": str(item.get("description", "")).strip(),
            "technologies": [str(t).strip() for t in techs if str(t).strip()] if isinstance(techs, list) else [],
            "dates": str(item.get("dates", "")).strip(),
        })
        if len(projects) >= MAX_PROJECTS:
            break
    return projects
