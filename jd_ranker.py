"""Rank already-extracted candidates against the skills a job needs (no network, no LLM).

Input is the output table (from a run, or a downloaded results CSV). Each required skill earns points for every
place the candidate shows it: work experience / internships, projects, GitHub code, or only a mention on the resume.
Candidates are ordered by how many must-have skills they have, then by score (the strength of that evidence).

    parse_skills(text, matcher)      "Python, Django or FastAPI" -> skill groups, plus names not in the dictionary
    skills_from_jd(jd_text, matcher) (must-have names, good-to-have names) found in a job description
    rank(rows, must, good, matcher)  one result dict per readable candidate, best first
    candidate_profile(row)           a candidate's work as text, for the optional Gemini review (no contact details)
"""
from __future__ import annotations

import json
import re
from typing import Iterable, Mapping

from technology_matcher import TechnologyMatcher, normalize_surface

__all__ = ["DEFAULT_WEIGHTS", "RESULT_COLUMNS", "ROLE_TYPES", "candidate_profile", "parse_skills", "rank", "skills_from_jd"]

# evidence source -> output columns it is read from
SOURCES = {
    "experience": ("tech_experience", "tech_internships"),
    "projects": ("tech_projects",),
    "github": ("github_tech_stack",),
    "certifications": ("tech_certifications",),
    "listed": ("tech_skills", "tech_certifications", "tech_achievements", "technologies"),
}
DEFAULT_WEIGHTS = {"experience": 35, "projects": 35, "github": 20, "certifications": 0, "listed": 10}
_INFRA_WEIGHTS = {"experience": 30, "projects": 25, "github": 10, "certifications": 25, "listed": 10}
# Role type -> how much each kind of evidence counts. Whether GitHub is used at all is the recruiter's choice.
ROLE_TYPES = {
    "Software / Data / AI-ML": DEFAULT_WEIGHTS,
    "QA / Testing": {"experience": 40, "projects": 30, "github": 10, "certifications": 10, "listed": 10},
    "Cybersecurity": _INFRA_WEIGHTS,
    "Cloud (AWS / Azure / GCP)": _INFRA_WEIGHTS,
    "Networking": _INFRA_WEIGHTS,
}
GOOD_TO_HAVE_SHARE = 10          # of the 100-point score, when good-to-have skills are given

RESULT_COLUMNS = [
    "rank", "phone", "score", "must_have_matched", "in_experience", "in_projects", "in_github", "only_listed",
    "missing_skills", "good_to_have", "num_projects", "resume_link", "github_profile",
]

_OPTIONAL_HEADING = re.compile(
    r"good[\s-]*to[\s-]*have|nice[\s-]*to[\s-]*have|preferred|bonus|(?:is|as) a plus|optional", re.IGNORECASE)


def _canonical(name: str, matcher: TechnologyMatcher) -> str | None:
    surface = matcher.dictionary.surfaces.get(normalize_surface(name.strip()))
    return surface.name if surface else None


def parse_skills(text: str, matcher: TechnologyMatcher) -> tuple[list[tuple[str, ...]], list[str]]:
    """Comma / line separated skills; "A or B" means either one counts. Returns ``(groups, unknown names)``."""
    groups: list[tuple[str, ...]] = []
    unknown: list[str] = []
    for item in re.split(r"[,;\n]+", text or ""):
        names: list[str] = []
        for part in re.split(r"\s+or\s+|\|", item.strip(), flags=re.IGNORECASE):
            if not part.strip():
                continue
            name = _canonical(part, matcher)
            if name is None:
                unknown.append(part.strip())
            elif name not in names:
                names.append(name)
        if names and tuple(names) not in groups:
            groups.append(tuple(names))
    return groups, unknown


def skills_from_jd(jd_text: str, matcher: TechnologyMatcher) -> tuple[list[str], list[str]]:
    """Technologies named in a job description; those after a "good to have" style line are optional."""
    must: list[str] = []
    good: list[str] = []
    optional_part = False
    for line in (jd_text or "").splitlines():
        marker = _OPTIONAL_HEADING.search(line)
        short_heading = marker is not None and len(line.strip()) <= 40
        if short_heading:
            optional_part = True                       # everything below the heading is optional
        elif optional_part and line.strip().endswith(":") and len(line.strip()) <= 40:
            optional_part = False                      # a new heading ends the optional block
        target = good if optional_part or marker else must
        for match in matcher.find_all(line):
            if match.name not in target:
                target.append(match.name)
    return must, [name for name in good if name not in must]


def _found(row: Mapping[str, object], matcher: TechnologyMatcher) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for source, columns in SOURCES.items():
        names: set[str] = set()
        for column in columns:
            value = row.get(column)
            if isinstance(value, str):                 # empty cells may be NaN
                names.update(filter(None, (_canonical(p, matcher) for p in value.split(";") if p.strip())))
        found[source] = names
    return found


def _cell(row: Mapping[str, object], column: str) -> str:
    value = row.get(column)
    return value.strip() if isinstance(value, str) else ""


def _json(row: Mapping[str, object], column: str) -> dict:
    try:
        data = json.loads(_cell(row, column))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def candidate_profile(row: Mapping[str, object], include_github: bool = True) -> str:
    """Projects, experience and skills as text. Uses full descriptions when the row has them (a current run),
    otherwise the summaries kept in a downloaded results file. Phone, links and the resume header are left out."""
    parts = []
    projects = [
        f"- {p.get('project_name', '')}: {str(p.get('description', ''))[:600]} "
        f"[{', '.join(map(str, p.get('technologies', [])))}]"
        for p in _json(row, "projects_json").get("projects", []) if isinstance(p, dict)
    ]
    if projects:
        parts.append("PROJECTS:\n" + "\n".join(projects))
    else:
        summary = _cell(row, "projects_summary") or _cell(row, "project_names")
        if summary:
            parts.append("PROJECTS:\n" + summary)
    for label, section, details in (("WORK EXPERIENCE", "experience", "experience_evidence_details"),
                                    ("INTERNSHIPS", "internships", "internship_evidence_details")):
        text = _cell(row, section)[:2500]
        if not text:
            lines = []
            for job in _json(row, details).get("experiences", []):
                sentences = dict.fromkeys(str(e.get("sentence", "")) for e in job.get("evidence", []))
                lines.append(f"- {job.get('role', '')}: {' '.join(sentences)[:600]}")
            text = "\n".join(lines)
        if text:
            parts.append(f"{label}:\n{text}")
    for label, column in (("SKILLS USED IN WORK EXPERIENCE", "tech_experience"), ("SKILLS USED IN PROJECTS", "tech_projects"),
                          ("SKILLS LISTED", "tech_skills"), ("SKILLS IN CERTIFICATIONS", "tech_certifications"),
                          ("TECHNOLOGIES FOUND IN GITHUB CODE", "github_tech_stack"),
                          ("GITHUB PROJECT TYPES", "project_categories")):
        if not include_github and column in ("github_tech_stack", "project_categories"):
            continue
        if value := _cell(row, column):
            parts.append(f"{label}: {value}")
    return "\n\n".join(parts)


def rank(
    rows: Iterable[Mapping[str, object]], must: list[tuple[str, ...]], good: list[tuple[str, ...]],
    matcher: TechnologyMatcher, weights: Mapping[str, float] | None = None,
) -> list[dict]:
    """Score every readable candidate (rows with status "error" are left out), best first."""
    weights = dict(weights or DEFAULT_WEIGHTS)
    total_weight = sum(weights.get(s, 0) for s in SOURCES)
    if not must:
        raise ValueError("Add at least one must-have skill")
    if total_weight <= 0:
        raise ValueError("At least one weight must be above zero")
    results = []
    for row in rows:
        if str(row.get("status", "")) == "error":
            continue
        found = _found(row, matcher)
        if not weights.get("github"):                  # GitHub was left out of this ranking
            found["github"] = set()
        hits: dict[str, list[str]] = {s: [] for s in SOURCES}
        only_listed: list[str] = []
        missing: list[str] = []
        matched = 0
        strength = 0.0
        for group in must:
            where = {s: [t for t in group if t in found[s]] for s in SOURCES}
            if not any(where.values()):
                missing.append(" or ".join(group))
                continue
            matched += 1
            strength += sum(weights.get(s, 0) for s in SOURCES if where[s]) / total_weight
            for source in ("experience", "projects", "github"):
                hits[source].extend(where[source])
            if not (where["experience"] or where["projects"] or where["github"]):
                only_listed.extend(where["listed"])
        everywhere = set().union(*found.values())
        extras = [t for group in good for t in group if t in everywhere]
        good_matched = sum(any(t in everywhere for t in group) for group in good)
        share = GOOD_TO_HAVE_SHARE if good else 0
        score = (100 - share) * strength / len(must) + (share * good_matched / len(good) if good else 0)
        join = lambda names: ", ".join(dict.fromkeys(names))
        results.append({
            "phone": row.get("phone", ""), "score": round(score, 1),
            "must_have_matched": f"{matched} of {len(must)}", "_matched": matched,
            "in_experience": join(hits["experience"]), "in_projects": join(hits["projects"]),
            "in_github": join(hits["github"]), "only_listed": join(only_listed),
            "missing_skills": ", ".join(missing), "good_to_have": join(extras),
            "num_projects": row.get("num_projects", ""), "resume_link": row.get("resume_link", ""),
            "github_profile": row.get("github_profile", ""),
        })
    results.sort(key=lambda r: (-r["_matched"], -r["score"]))
    for position, result in enumerate(results, 1):
        result.pop("_matched")
        result["rank"] = position
    return [{column: result[column] for column in RESULT_COLUMNS} for result in results]
