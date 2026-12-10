"""Fast PDF reading: text AND hyperlinks in a single pass with PyMuPDF.

Kept in its own module (standard library + PyMuPDF only) so it can run in worker processes:
PDF parsing is CPU work, and Python threads cannot run it in parallel. A worker process
imports only this file, never Streamlit or app.py.

    pdf_text_and_links(data, max_pages) -> (text, links)

Raises ImportError when PyMuPDF is not installed (the caller then falls back to
pdfplumber / pypdf) and ValueError when the PDF cannot be read.
"""

from __future__ import annotations


def available() -> bool:
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        return False
    return True


MIN_GUTTER = 6.0            # points of empty vertical space that can separate two columns
MIN_COLUMN_SHARE = 0.05     # each column must hold at least this share of the page's characters
MIN_COLUMN_BLOCKS = 3       # ... and at least this many text blocks
MAX_CROSSING_SHARE = 0.25   # blocks spanning the gutter (name/contact header) may hold at most this share


def column_order(blocks: list, page_width: float) -> list | None:
    """Reading order for a two-column page, or None when the page is not clearly two columns.

    ``blocks`` are PyMuPDF text blocks ``(x0, y0, x1, y1, text, ...)``. A gutter is a vertical strip crossed by
    (almost) no block; blocks that span it (a header with the name and contacts) stay where they are, and
    between them the left column is read completely before the right one. Plain ``sort=True`` order mixes the
    two columns line by line, which glues unrelated sections together (and hides headings that sit at the end
    of a line of the other column's text).
    """
    sized = [(b, len(b[4].strip())) for b in blocks if b[4].strip()]
    total = sum(n for _, n in sized)
    if len(sized) < 6 or total == 0 or page_width <= 0:
        return None

    def crossing(x: float) -> int:
        return sum(n for b, n in sized if b[0] < x < b[2])

    lo, hi = int(page_width * 0.2), int(page_width * 0.8)
    scores = [(x, crossing(x)) for x in range(lo, hi + 1)]
    best = min(score for _, score in scores)
    if best > MAX_CROSSING_SHARE * total:
        return None
    run: list[int] = []
    runs: list[list[int]] = []
    for x, score in scores:
        if score <= best:
            run.append(x)
        else:
            if run:
                runs.append(run)
            run = []
    if run:
        runs.append(run)
    widest = max(runs, key=len)
    if widest[-1] - widest[0] < MIN_GUTTER:
        return None
    gutter = (widest[0] + widest[-1]) / 2

    def side(block: tuple) -> str:
        if block[2] <= gutter + 2:
            return "L"
        if block[0] >= gutter - 2:
            return "R"
        return "F"

    left = sum(n for b, n in sized if side(b) == "L")
    right = sum(n for b, n in sized if side(b) == "R")
    if min(left, right) < MIN_COLUMN_SHARE * total:
        return None
    # A real column is left-aligned: right-aligned dates or page numbers start at varying x and are not a column.
    for kind in ("L", "R"):
        starts = [round(b[0]) for b, _ in sized if side(b) == kind]
        if len(starts) < MIN_COLUMN_BLOCKS:
            return None
        common = max(sum(abs(y - x) <= 5 for y in starts) for x in set(starts))
        if common < 0.5 * len(starts):
            return None

    ordered: list = []
    left_blocks: list = []
    right_blocks: list = []

    def flush() -> None:
        ordered.extend(sorted(left_blocks, key=lambda b: (b[1], b[0])))
        ordered.extend(sorted(right_blocks, key=lambda b: (b[1], b[0])))
        left_blocks.clear()
        right_blocks.clear()

    for block, _ in sorted(sized, key=lambda item: (item[0][1], item[0][0])):
        kind = side(block)
        if kind == "F":
            flush()
            ordered.append(block)
        elif kind == "L":
            left_blocks.append(block)
        else:
            right_blocks.append(block)
    flush()
    return ordered


def page_text(page, flags: int) -> str:
    """Text of one page in reading order; two-column pages are read column by column."""
    try:
        blocks = [b for b in page.get_text("blocks", flags=flags) if b[6] == 0]
        ordered = column_order(blocks, page.rect.width)
    except Exception:  # noqa: BLE001 - never let layout analysis break text extraction
        ordered = None
    if ordered is None:
        # sort=True: top-to-bottom, left-to-right reading order (as pdfplumber does).
        return page.get_text("text", flags=flags, sort=True) or ""
    return "".join(b[4] if b[4].endswith("\n") else b[4] + "\n" for b in ordered)


def pdf_stored_text(data: bytes, max_pages: int = 20) -> str:
    """Text in the order the PDF stores it, which usually keeps a side column in one piece even when the page layout
    mixes it into the lines of the main column. Raises ValueError when the PDF cannot be read."""
    import pymupdf

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
            return "\n".join(page.get_text("text", flags=flags) for i, page in enumerate(doc) if i < max_pages)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{type(e).__name__}: {str(e)[:120]}") from None


def pdf_text_and_links(data: bytes, max_pages: int = 20) -> tuple[str, list[str]]:
    import pymupdf

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"{type(e).__name__}: {str(e)[:120]}") from None
    try:
        if doc.needs_pass and not doc.authenticate(""):
            raise ValueError("PDF is password protected")
        # Expand ligatures ("ﬁ" -> "fi") so words such as "Firebase" are matched.
        flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
        texts: list[str] = []
        links: list[str] = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            texts.append(page_text(page, flags))
            # Hyperlinks whose visible text is just "GitHub" only exist as link annotations.
            for link in page.get_links():
                uri = link.get("uri")
                if uri:
                    links.append(str(uri))
        return "\n".join(texts), links
    finally:
        doc.close()
