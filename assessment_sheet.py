"""Optional: add assessment results from the placement team's Google Sheet to a candidate ranking.

Candidates are matched by the last 10 digits of their phone number. Three tabs are read:

* ``Competency Pool Main``: for each skill area, the level (L1-L4, L4 highest) and the verdict.
* ``Main``: technical round (TR1 / TR2) status.
* ``Offline Attended - Old Process``: bucket and coding exam score.

The sheet is only ever read. It is signed into with a Google service account that the sheet is shared with:
``ASSESSMENT_SHEET_ID`` (environment or Streamlit secrets) names the sheet, and ``ASSESSMENT_KEY_FILE`` the account's
JSON key (default ``~/.resume-tool/sheet-key.json``; keep it out of the repository). Without both, the feature is off.
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Mapping

import requests

__all__ = ["COLUMNS", "SheetError", "apply", "areas_for", "describe", "load", "parse", "phone_key", "settings"]

COMPETENCY_TAB = "Competency Pool Main"
MAIN_TAB = "Main"
OLD_TAB = "Offline Attended - Old Process"
COLUMNS = ["competency_levels", "tr_status", "bucket", "coding_score"]
DEFAULT_KEY_FILE = Path.home() / ".resume-tool" / "sheet-key.json"
_SCOPE = "https://www.googleapis.com/auth/spreadsheets.readonly"
_TOKEN_URL = "https://oauth2.googleapis.com/token"

# skill area (as named in the sheet, without its "C1" number) -> short name, and the JD skills it covers
AREAS = {
    "Programming with Problem Solving (DSA)": ("DSA", {"Data Structures and Algorithms", "Java", "Python", "C++", "C"}),
    "Frontend Development": ("Frontend", {
        "HTML", "CSS", "JavaScript", "TypeScript", "React", "Angular", "Vue.js", "Next.js", "Redux", "Tailwind CSS",
        "Bootstrap", "jQuery"}),
    "Software Engineering Fundamentals": ("SE Fundamentals", {
        "DBMS", "Operating Systems", "Computer Networking", "OOP", "SDLC"}),
    "Backend Development": ("Backend", {
        "Node.js", "Express.js", "Django", "Flask", "FastAPI", "Spring Boot", "Spring", "REST API", "PHP", "Laravel",
        "ASP.NET", "Microservices"}),
    "System Design": ("System Design", {"System Design", "Microservices"}),
    "Generative AI Engineering": ("Gen AI", {"LLM", "Generative AI", "LangChain", "RAG"}),
}


class SheetError(Exception):
    """The sheet could not be read; ranking carries on without it."""


def settings(secrets: Any = None) -> tuple[str, Path] | None:
    """``(sheet id, key file)`` when both are available, else None."""
    def value(name: str) -> str:
        if os.environ.get(name):
            return os.environ[name]
        try:
            return str(secrets.get(name, "")) if secrets is not None else ""
        except Exception:                      # Streamlit raises when there is no secrets file
            return ""

    sheet_id = value("ASSESSMENT_SHEET_ID").strip()
    key_file = Path(value("ASSESSMENT_KEY_FILE").strip() or DEFAULT_KEY_FILE)
    return (sheet_id, key_file) if sheet_id and key_file.is_file() else None


def phone_key(value: object) -> str:
    """The last 10 digits of a phone number; "" when there are fewer."""
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0", text):          # a number column read as a decimal
        text = text[:-2]
    digits = re.sub(r"\D", "", text)
    return digits[-10:] if len(digits) >= 10 else ""


def _access_token(key_file: Path) -> str:
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
    except ImportError:
        raise SheetError("install the 'cryptography' package:  pip install cryptography") from None

    def encode(data: bytes) -> bytes:
        return base64.urlsafe_b64encode(data).rstrip(b"=")

    try:
        key = json.loads(key_file.read_text(encoding="utf-8"))
        now = int(time.time())
        claim = {"iss": key["client_email"], "scope": _SCOPE, "aud": _TOKEN_URL, "iat": now, "exp": now + 600}
        body = encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode()) + b"." + encode(json.dumps(claim).encode())
        signer = serialization.load_pem_private_key(key["private_key"].encode(), None)
        signature = signer.sign(body, padding.PKCS1v15(), hashes.SHA256())
    except (OSError, ValueError, KeyError, TypeError):
        raise SheetError("the service account key file could not be read") from None
    response = requests.post(_TOKEN_URL, timeout=30, data={
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "assertion": (body + b"." + encode(signature)).decode()})
    if response.status_code != 200:
        raise SheetError(f"Google sign-in failed (HTTP {response.status_code})")
    return response.json()["access_token"]


def load(sheet_id: str, key_file: Path) -> dict[str, dict]:
    """Read the three tabs; returns ``{phone: record}`` (see ``parse``). Raises SheetError."""
    tabs = (COMPETENCY_TAB, MAIN_TAB, OLD_TAB)
    try:
        token = _access_token(key_file)
        response = requests.get(
            f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values:batchGet",
            params=[("ranges", f"'{tab}'") for tab in tabs],
            headers={"Authorization": f"Bearer {token}"}, timeout=60)
    except requests.RequestException as exc:
        raise SheetError(f"could not reach Google ({type(exc).__name__})") from None
    if response.status_code == 403:
        raise SheetError("no access: share the sheet with the service account")
    if response.status_code != 200:
        raise SheetError(f"HTTP {response.status_code}; check the sheet ID and that the tabs have not been renamed")
    values = [item.get("values", []) for item in response.json().get("valueRanges", [])]
    return parse(*values)


def _cell(row: list, index: int) -> str:
    value = str(row[index]).strip() if 0 <= index < len(row) else ""
    return "" if value == "-" or value.startswith("#") else value      # "#N/A", "#REF!"


def _column(rows: list[list], tab: str, *words: str) -> int:
    """Index of the first header holding all ``words``, ignoring case."""
    for index, header in enumerate(rows[0] if rows else []):
        if all(word in str(header).lower() for word in words):
            return index
    raise SheetError(f"the '{tab}' tab has no '{' '.join(words)}' column")


def parse(competency: list[list], main: list[list], old: list[list]) -> dict[str, dict]:
    """Rows of the three tabs (header first) -> ``{phone: {"levels": {area: (level, verdict)}, "tr": {...},
    "bucket": str, "score": str}}``."""
    people: dict[str, dict] = {}

    def person(phone: str) -> dict:
        return people.setdefault(phone, {"levels": {}, "tr": {}, "bucket": "", "score": ""})

    # Each area's heading sits over four columns: score, verdict, clearance status, level.
    phone_at = _column(competency, COMPETENCY_TAB, "mobile")
    areas = []
    for index, header in enumerate(competency[0]):
        name = " ".join(str(header).split())
        for area, (short, _) in AREAS.items():
            if re.fullmatch(rf"C\d+ {re.escape(area)}", name, re.IGNORECASE):
                areas.append((short, index))
    if not areas:
        raise SheetError(f"the '{COMPETENCY_TAB}' tab has no skill area columns")
    for row in competency[1:]:
        if not (phone := phone_key(_cell(row, phone_at))):
            continue
        for short, index in areas:
            verdict, level = _cell(row, index + 1), _cell(row, index + 3)
            if re.fullmatch(r"(?:below )?l[1-4]", level, re.IGNORECASE):
                person(phone)["levels"][short] = (level, verdict)

    phone_at = _column(main, MAIN_TAB, "mobile")
    rounds = [(name, _column(main, MAIN_TAB, name.lower(), "status")) for name in ("TR1", "TR2")]
    for row in main[1:]:
        if not (phone := phone_key(_cell(row, phone_at))):
            continue
        for name, index in rounds:               # a later row for the same person replaces an earlier one
            if status := _cell(row, index):
                person(phone)["tr"][name] = status.title()

    phone_at = _column(old, OLD_TAB, "mobile")
    bucket_at = _column(old, OLD_TAB, "bucket")
    score_at = _column(old, OLD_TAB, "coding", "score")
    for row in old[1:]:
        if not (phone := phone_key(_cell(row, phone_at))):
            continue
        person(phone).update(bucket=_cell(row, bucket_at), score=_cell(row, score_at))
    return people


def areas_for(skills: list[tuple[str, ...]]) -> list[str]:
    """Short names of the skill areas that cover any of the job's skills."""
    wanted = {name for group in skills for name in group}
    return [short for short, covered in AREAS.values() if wanted & covered]


def _level_number(level: str) -> int:
    match = re.fullmatch(r"l([1-4])", level, re.IGNORECASE)
    return int(match.group(1)) if match else 0                 # "Below L1" / "Below L2"


def describe(record: Mapping) -> dict[str, str]:
    """One person's record as the ``COLUMNS`` cells; all empty for someone not in the sheet."""
    return {
        "competency_levels": "; ".join(
            f"{area} {level}" + (f" ({verdict})" if verdict else "")
            for area, (level, verdict) in record.get("levels", {}).items()),
        "tr_status": ", ".join(f"{name} {status}" for name, status in sorted(record.get("tr", {}).items())),
        "bucket": record.get("bucket", ""),
        "coding_score": record.get("score", ""),
    }


def apply(results: list[dict], people: Mapping[str, dict], areas: list[str]) -> list[dict]:
    """``results`` (ranking, best first) with ``COLUMNS`` added and re-ordered: more must-have skills still come
    first; among equals, the higher level in one of ``areas`` wins, then the skill score."""
    out = []
    for result in results:
        record = people.get(phone_key(result.get("phone")), {})
        levels = record.get("levels", {})
        out.append({
            **result,
            **describe(record),
            "_level": max((_level_number(levels[a][0]) for a in areas if a in levels), default=0),
        })
    out.sort(key=lambda r: (-int(str(r["must_have_matched"]).split()[0]), -r["_level"], -r["score"]))
    for position, result in enumerate(out, 1):
        result.pop("_level")
        result["rank"] = position
    return out
