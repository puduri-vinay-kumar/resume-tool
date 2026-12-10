"""Explainable matching between extracted resume projects and analysed GitHub repos."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from urllib.parse import urlparse


def _name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).casefold())


def _tokens(value: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", str(value).casefold()) if len(token) > 2}


def _repo_key(value: str) -> str:
    parsed = urlparse(str(value).strip().rstrip("/"))
    if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
        return ""
    parts = parsed.path.strip("/").split("/")
    return "/".join(parts[:2]).casefold().removesuffix(".git") if len(parts) >= 2 else ""


# Words too common in project titles to identify a repository on their own.
_GENERIC_WORDS = frozenset(
    "and the for with using based app application apps system platform project web website site portal tool "
    "dashboard management online smart data analysis analytics detection prediction predictor assistant agent "
    "powered learning machine model full stack frontend backend clone api".split())


def _words(value: str) -> set[str]:
    """Distinctive words of a title or repository name ("SkillMarket-app" -> {"skill", "market"})."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(value))
    return _tokens(spaced) - _GENERIC_WORDS


def _titles(project_name: str) -> list[str]:
    """The project name and, when it carries a subtitle ("Name – what it does"), the part before it."""
    short = re.split(r"\s+-\s+|\s*[–—|:(]\s*", project_name)[0].strip()
    return [project_name, short] if short != project_name and len(_name(short)) >= 5 else [project_name]


def match_projects(projects: list[dict], repositories: list[dict], high: float = .80,
                   medium: float = .55, ambiguity_gap: float = .08, resume_links: list[str] | None = None) -> list[dict]:
    """Return a record for every project, including unmatched and ambiguous ones.

    A project's own ``links`` identify its repository outright. ``resume_links`` are repository URLs found anywhere
    in the resume: such a repository matches the project whose title resembles its name.
    """
    if not 0 <= medium <= high <= 1:
        raise ValueError("confidence thresholds must satisfy 0 <= medium <= high <= 1")
    used: set[str] = set()
    output = []
    linked_keys = {_repo_key(link) for link in resume_links or []} - {""}
    for project in projects:
        pname = str(project.get("project_name") or "")
        links = {_repo_key(link) for link in project.get("links", [])}
        links.discard("")
        choices = []
        for repo in repositories:
            full = str(repo.get("repository") or "")
            url = str(repo.get("url") or "")
            key = _repo_key(url)
            direct = bool(key and key in links)
            repo_name = full.rsplit("/", 1)[-1]
            titles = _titles(pname) if pname and repo_name else []
            name_score = max((SequenceMatcher(None, _name(t), _name(repo_name)).ratio() for t in titles), default=0)
            exact = any(_name(t) == _name(repo_name) and len(_name(t)) >= 5 for t in titles)
            linked = bool(key in linked_keys and titles
                          and (name_score >= .7 or _words(pname) & _words(repo_name)))
            left, right = _tokens(project.get("description") or ""), _tokens(repo.get("description") or "")
            description = len(left & right) / len(left | right) if left and right else 0
            ptech = set(project.get("technologies") or [])
            rtech = set(repo.get("technologies") or [])
            overlap = len(ptech & rtech) / len(ptech | rtech) if ptech and rtech else 0
            # URL absent: renormalise 25/15/10 across available signals.
            signals = [(name_score, .25, bool(pname and repo_name)),
                       (description, .15, bool(left and right)), (overlap, .10, bool(ptech and rtech))]
            denominator = sum(weight for _, weight, available in signals if available)
            score = 1.0 if direct else sum(value * weight for value, weight, available in signals if available) / denominator if denominator else 0
            if exact or linked:
                score = max(score, high)
            reasons = (["explicit_repository_url"] if direct else []) + (["linked_in_resume"] if linked else [])
            if name_score >= .7:
                reasons.append("project_name_similarity")
            if description >= .25:
                reasons.append("description_similarity")
            if overlap:
                reasons.append("technology_overlap")
            # A shared technology list by itself cannot establish identity.
            independent = direct or linked or name_score >= .7 or (name_score >= .45 and description >= .25)
            if independent and (direct or score >= medium):
                choices.append((score, direct, full, url, reasons, linked))
        choices.sort(key=lambda item: (-item[0], not item[5], item[2]))
        best = choices[0] if choices else None
        ambiguous = bool(best and not best[1] and len(choices) > 1
                         and best[0] - choices[1][0] < ambiguity_gap
                         and not (best[5] and not choices[1][5]))     # the resume's own link settles a near tie
        conflict = bool(best and best[2].casefold() in used and not best[1])
        confidence = ("high" if best and (best[1] or best[5] or best[0] >= high and len(best[4]) >= 2)
                      else "medium" if best and best[0] >= medium else "no_match")
        if ambiguous or conflict:
            confidence = "low"
        if best and not ambiguous and not conflict:
            used.add(best[2].casefold())
        output.append({"project_name": pname, "repository_name": best[2] if best else "",
                       "repository_url": best[3] if best else "", "match_score": round(best[0], 3) if best else 0,
                       "confidence": confidence, "matching_reasons": best[4] if best else [],
                       "requires_review": ambiguous or conflict or confidence == "low",
                       "alternative_repositories": [c[2] for c in choices[1:3]] if ambiguous else []})
    return output
