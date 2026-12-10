"""Optional OCR for scanned (image-only) PDFs.

Only used as a fallback when a PDF has no text layer. It turns page images into plain text; all
section detection, technology matching and project extraction stay rule-based and unchanged, and
the offsets they report refer to this OCR text.

Kept in its own module (standard library + optional PyMuPDF / RapidOCR) so it can run in the
parse worker processes, like ``pdf_parse``. The OCR engine is created lazily, once per process.

    available() -> bool
    ocr_pdf_text(data, max_pages) -> str

Install the engine with ``pip install rapidocr-onnxruntime``. Without it ``available()`` is False
and the caller keeps its normal "no extractable text" error.
"""

from __future__ import annotations

import importlib.util
import statistics
from typing import Any, Sequence

OCR_DPI = 200
MIN_CONFIDENCE = 0.5          # drop recognised fragments the engine itself doubts
MAX_SIDE_PX = 3200            # downscale huge pages so one scan cannot exhaust memory

_engine: Any = None


def available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("pymupdf", "rapidocr_onnxruntime"))


def _get_engine() -> Any:
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def boxes_to_text(items: Sequence[Sequence[Any]] | None, min_confidence: float = MIN_CONFIDENCE) -> str:
    """Rebuild reading-order text from OCR results ``[[box, text, score], ...]``.

    ``box`` is four (x, y) corner points. Fragments are grouped into a line when their vertical
    centres are within 60% of the median fragment height, then ordered left to right; fragments on one
    line are separated by a wide gap so two-column layouts stay recognisable to the section detector.
    """
    frags: list[tuple[float, float, float, str]] = []     # (centre_y, left_x, height, text)
    for item in items or ():
        box, text, score = item[0], str(item[1]).strip(), float(item[2])
        if not text or score < min_confidence:
            continue
        ys = [float(p[1]) for p in box]
        xs = [float(p[0]) for p in box]
        frags.append(((min(ys) + max(ys)) / 2, min(xs), max(ys) - min(ys), text))
    if not frags:
        return ""
    tolerance = 0.6 * statistics.median(h for _, _, h, _ in frags if h > 0) if any(h > 0 for _, _, h, _ in frags) else 1.0
    frags.sort(key=lambda f: (f[0], f[1]))

    lines: list[list[tuple[float, float, float, str]]] = []
    for frag in frags:
        if lines and abs(frag[0] - statistics.fmean(f[0] for f in lines[-1])) <= tolerance:
            lines[-1].append(frag)
        else:
            lines.append([frag])
    return "\n".join("    ".join(f[3] for f in sorted(line, key=lambda f: f[1])) for line in lines)


def ocr_pdf_text(data: bytes, max_pages: int = 4) -> str:
    """OCR the first ``max_pages`` pages of a PDF. Raises ValueError if the PDF cannot be opened/rendered."""
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{type(e).__name__}: {str(e)[:120]}") from None
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("PDF is password protected")
        engine = _get_engine()
        pages: list[str] = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            try:
                scale = min(OCR_DPI / 72, MAX_SIDE_PX / max(page.rect.width, page.rect.height, 1))
                png = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False).tobytes("png")
                result, _ = engine(png)
            except Exception as e:  # noqa: BLE001
                raise ValueError(f"OCR failed on page {i + 1}: {type(e).__name__}: {str(e)[:100]}") from None
            pages.append(boxes_to_text(result))
        return "\n".join(p for p in pages if p)
    finally:
        doc.close()
