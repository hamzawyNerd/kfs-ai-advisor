"""Turn the bylaw documents into chunks that can be cited to an article and a page.

PDF pages that carry no text layer are OCR'd with tesseract (ara) and marked
as scanned, so the answer can warn that the passage came from a scan.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import unicodedata
from bisect import bisect_right
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf

from .arabic import clean_text, load_lexicon, merge_split_letters, repair_text, tidy

HEAD_RE = re.compile(r"(?:ال)?ما(?:دة|ده)\s*[\(\[]?\s*(\d{1,3})\s*[\)\]]?")
TOC_MARKERS = ("الفهرس", "المحتويات", "Contents", "فهرس المحتويات")
MAX_CHARS = 700
LONG_ARTICLE = 3000          # curriculum articles become per-page chunks
OCR_MIN_CHARS = 80
TESSDATA = os.environ.get("ADVISOR_TESSDATA", "/tmp/tessdata")


@dataclass
class Chunk:
    id: str
    kind: str            # article | page | scan | front
    text: str
    page_start: int
    page_end: int
    corpus: str = ""
    doc_title: str = ""
    article_no: int | None = None
    title: str = ""
    part: int = 1
    ocr: bool = False

    @property
    def label(self) -> str:
        if self.article_no is not None:
            head = f"المادة {self.article_no}"
        else:
            head = "مقدمة"
        if self.title:
            head += f" - {self.title}"
        if self.kind in ("page", "scan") or self.part > 1:
            head += f" (صفحة {self.page_start})"
        return head


# --------------------------------------------------------------------------- text
def _ocr_page(page: "pymupdf.Page") -> str:
    try:
        pix = page.get_pixmap(dpi=300)
        tmp = f"/tmp/_ocr_{page.number}.png"
        pix.save(tmp)
        env = dict(os.environ, TESSDATA_PREFIX=TESSDATA)
        out = subprocess.run(["tesseract", tmp, "stdout", "-l", "ara", "--psm", "6"],
                             capture_output=True, text=True, env=env, timeout=180)
        return unicodedata.normalize("NFKC", out.stdout)
    except Exception:
        return ""


def read_pdf_pages(path: str | Path, lexicon: frozenset[str] | None = None) -> list[tuple[int, str, bool]]:
    lex = load_lexicon() if lexicon is None else lexicon
    doc = pymupdf.open(str(path))
    pages: list[tuple[int, str, bool]] = []
    for page in doc:
        raw = clean_text(page.get_text("text"))
        scanned = False
        if len(raw.strip()) < OCR_MIN_CHARS and page.get_images(full=True):
            ocr = _ocr_page(page)
            if len(ocr.strip()) > len(raw.strip()):
                raw, scanned = clean_text(ocr), True
        text = repair_text(merge_split_letters(raw, lex), lex)
        pages.append((page.number + 1, text, scanned))
    return pages


def _docx_blocks(path: str | Path) -> list[str]:
    import docx
    from docx.oxml.ns import qn

    document = docx.Document(str(path))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = "".join(node.text or "" for node in child.iter(qn("w:t"))).strip()
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            for row in child.iter(qn("w:tr")):
                cells = []
                for cell in row.iter(qn("w:tc")):
                    cells.append(" ".join("".join(n.text or "" for n in p.iter(qn("w:t")))
                                          for p in cell.iter(qn("w:p"))).strip())
                line = " | ".join(c for c in cells if c)
                if line.strip(" |"):
                    blocks.append(line)
    return blocks


def read_docx_pages(path: str | Path, lexicon: frozenset[str] | None = None,
                    chars_per_page: int = 2000) -> list[tuple[int, str, bool]]:
    """Word files have no pages; split the text into virtual pages for anchors."""
    lex = load_lexicon() if lexicon is None else lexicon
    blocks = _docx_blocks(path)
    pages: list[tuple[int, str, bool]] = []
    buf, pno = "", 1
    for block in blocks:
        buf = f"{buf}\n{block}".strip()
        if len(buf) >= chars_per_page:
            pages.append((pno, buf, False))
            buf, pno = "", pno + 1
    if buf:
        pages.append((pno, buf, False))
    out = []
    for pno, text, _ in pages:
        raw = clean_text(text)
        out.append((pno, repair_text(merge_split_letters(raw, lex), lex), False))
    return out


def read_document(path: str | Path, lexicon: frozenset[str] | None = None) -> list[tuple[int, str, bool]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".docx":
        return read_docx_pages(path, lexicon)
    return read_pdf_pages(path, lexicon)


# --------------------------------------------------------------------------- chunking
def _flow(pages: list[tuple[int, str, bool]]) -> tuple[str, list[tuple[int, int, int, bool]]]:
    """Join the text pages into one flow; scanned pages stay out of it.

    Their OCR text has no reliable article heading, so it is chunked on its own
    instead of being attributed to whichever article happens to precede it.
    """
    flow, spans = "", []
    for pno, text, scanned in pages:
        if scanned:
            continue
        body = tidy(" ".join(ln.strip() for ln in text.splitlines() if ln.strip()))
        start = len(flow)
        flow += body + " \n"
        spans.append((pno, start, len(flow), scanned))
    return flow, spans


def _page_at(offset: int, spans: list[tuple[int, int, int, bool]]) -> int:
    starts = [s[1] for s in spans]
    return spans[max(0, bisect_right(starts, offset) - 1)][0]


def _split_long(text: str, max_chars: int) -> list[str]:
    text = tidy(text)
    if len(text) <= max_chars:
        return [text] if text else []
    pieces, buf = [], ""
    for block in re.split(r"(?<=[.؟!:])\s+", text):
        block = block.strip()
        if not block:
            continue
        if buf and len(buf) + len(block) + 1 > max_chars:
            pieces.append(buf.strip())
            buf = block
        else:
            buf = f"{buf} {block}".strip()
    if buf:
        pieces.append(buf.strip())
    return pieces


def _article_heads(flow: str) -> list[tuple[int, int, str]]:
    """Article headings, taking the longest in-order run (1, 2, 3 ...).

    Every one of these documents repeats its article list in a table of
    contents, so the same numbers appear twice; the longest run wins and, on a
    tie, the later one, which is the body.
    """
    runs: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    for m in HEAD_RE.finditer(flow):
        no = int(m.group(1))
        if no == 1:
            if current:
                runs.append(current)
            current = [(m.start(), 1)]
        elif current and no == current[-1][1] + 1:
            current.append((m.start(), no))
    if current:
        runs.append(current)
    if not runs:
        return []
    best = max(runs, key=lambda run: (len(run), run[0][0]))
    return [(pos, no, "") for pos, no in best]


def build_chunks(pages: list[tuple[int, str, bool]], corpus: str = "", doc_title: str = "",
                 max_chars: int = MAX_CHARS):
    flow, spans = _flow(pages)
    heads = _article_heads(flow)
    chunks: list[Chunk] = []
    articles: dict[str, str] = {}

    def add(kind: str, text: str, p0: int, p1: int, no: int | None, title: str, part: int, ocr: bool):
        chunks.append(Chunk(id=f"{corpus}:{no if no is not None else kind}-{p0}-{part}", kind=kind, text=text,
                            page_start=p0, page_end=p1, corpus=corpus, doc_title=doc_title,
                            article_no=no, title=title, part=part, ocr=ocr))

    for pno, text, scanned in pages:
        if not scanned:
            continue
        body = tidy(" ".join(ln.strip() for ln in text.splitlines() if ln.strip()))
        for i, piece in enumerate(_split_long(body, max_chars), start=1):
            add("scan", piece, pno, pno, None, "صفحة ممسوحة", i, True)

    if not heads:
        for pno, text, scanned in pages:
            body = tidy(" ".join(ln.strip() for ln in text.splitlines() if ln.strip()))
            for i, piece in enumerate(_split_long(body, max_chars), start=1):
                add("page", piece, pno, pno, None, "", i, scanned)
        return chunks, articles

    if heads:
        front = tidy(flow[: heads[0][0]])
        if front:
            for i, piece in enumerate(_split_long(front, max_chars), start=1):
                add("front", piece, 1, _page_at(heads[0][0], spans), None, "مقدمة", i, False)
    for k, (pos, no, _) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(flow)
        tail = HEAD_RE.sub("", flow[pos: pos + 120]).strip(" .:،-)(")
        title = " ".join(re.split(r"[:：.،]", tail)[0].split()[:5])[:42].strip()
        body = tidy(flow[pos:end])
        articles[str(no)] = body
        p0, p1 = _page_at(pos, spans), _page_at(max(pos, end - 1), spans)
        ocr = any(s[3] for s in spans if p0 <= s[0] <= p1)
        if len(body) > LONG_ARTICLE:
            for s_pno, s_start, s_end, s_ocr in spans:
                if s_pno < p0 or s_pno > p1:
                    continue
                piece = tidy(flow[max(pos, s_start): min(end, s_end)])
                if piece:
                    add("page", piece, s_pno, s_pno, no, title, 1, s_ocr)
        else:
            for i, piece in enumerate(_split_long(body, max_chars), start=1):
                add("article", piece, p0, p1, no, title, i, ocr)
    return chunks, articles


def save_chunks(chunks: list[Chunk], articles: dict[str, str], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for ch in chunks:
            record = asdict(ch)
            record["label"] = ch.label
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out / "articles.json").write_text(json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8")


def load_chunks(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
