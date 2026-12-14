"""Keeps each finished resume on disk, so a run cut off by a closed or sleeping browser tab does not start again.

One small file per resume, named by a hash of the phone, the link and the settings of the run, so a changed option
reads the resume afresh. An update of the tool does not throw saved progress away; each file records the code version
that read it, and the run says how many came from an earlier one. The files hold candidates' details: they live outside
the project folder (``~/.resume-tool/progress``, or ``RESUME_PROGRESS_DIR``) and are deleted after ``KEEP_DAYS``.
Only results this tool wrote itself are read back. Saving and loading never stop a run.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import threading
import time
from pathlib import Path

__all__ = ["KEEP_DAYS", "ProgressStore", "code_version"]

KEEP_DAYS = 7


def code_version(folder: Path) -> str:
    """A fingerprint of the tool's code and dictionaries: it changes when either is edited."""
    digest = hashlib.sha256()
    for path in sorted([*folder.glob("*.py"), *folder.glob("dictionaries/*")]):
        if not path.name.startswith("test_") and path.is_file():
            digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


class ProgressStore:
    def __init__(self, settings: object, folder: Path | str | None = None, version: str = "") -> None:
        """``settings`` is anything JSON can write that changes what a resume's result would be."""
        self.folder = Path(folder or os.environ.get("RESUME_PROGRESS_DIR") or Path.home() / ".resume-tool" / "progress")
        self.settings = json.dumps(settings, sort_keys=True, default=str)
        self.reuse = True                    # False: save, but read every resume again
        self.reused: list[str] = []          # links answered from saved progress in this run
        self.version = version
        self.older: list[str] = []           # ... of those, read by another version of the tool
        self._delete_old()

    def _path(self, phone: str, link: str) -> Path:
        key = hashlib.sha256(json.dumps([self.settings, phone, link]).encode()).hexdigest()
        return self.folder / f"{key}.pkl"

    def _delete_old(self) -> None:
        limit = time.time() - KEEP_DAYS * 86400
        for path in self.folder.glob("*.pkl*"):
            try:
                if path.stat().st_mtime < limit:
                    path.unlink()
            except OSError:
                pass

    def load(self, phone: str, link: str) -> dict | None:
        if not self.reuse:
            return None
        try:
            with self._path(phone, link).open("rb") as handle:
                version, result = pickle.load(handle)
        except Exception:            # missing, half-written or no longer loadable: read the resume again
            return None
        if version != self.version:
            self.older.append(link)
        return result

    def save(self, phone: str, link: str, result: dict) -> None:
        path = self._path(phone, link)
        temporary = path.with_name(f"{path.name}.{threading.get_ident()}")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            with temporary.open("wb") as handle:
                pickle.dump((self.version, result), handle)
            os.replace(temporary, path)
        except Exception:            # a full disk must not fail the run
            temporary.unlink(missing_ok=True)
