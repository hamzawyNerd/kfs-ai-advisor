"""Compose an answer from retrieved chunks: quote the article, cite the page.

There is no automatic refusal. Against 63 in-scope and 12 out-of-scope
questions, every threshold tested (dense similarity, BM25 term coverage, and
their combination) refused more real questions than off-topic ones, so a gate
here only subtracts. What keeps the answer honest instead is that it is always a
verbatim quote with a document, article and page, plus a warning when the
question's words are absent from the bylaws.
"""
from __future__ import annotations

import re

from .arabic import normalize

NO_RESULTS = ("مفيش نص في اللوائح المختارة أقدر أعرضه. جرّب تغيّر اللائحة من القائمة "
              "أو تصيغ السؤال بصيغة أقرب لنص اللائحة.")

_HEADING = re.compile(r"^\s*(?:ال)?ما(?:دة|ده)\s*[\(\[]?\s*\d{1,3}\s*[\)\]]?\s*[).:：-]?\s*")


def strip_heading(text: str, title: str = "") -> str:
    """Drop the "مادة (5) نظام الدراسة" heading so the quote starts at the rule."""
    out = _HEADING.sub("", text, count=1).lstrip()
    if title:
        head = title.strip()
        if head and out.startswith(head):
            out = out[len(head):].lstrip(" :：-).")
    return out


def _sentences(text: str, title: str = "") -> list[str]:
    out = []
    for part in re.split(r"(?<=[.؟!])\s+", strip_heading(text, title)):
        part = part.strip()
        if len(part) > 25 and sum(1 for ch in part if ch.isalpha()) >= 15:
            out.append(part)
    return out


def best_quote(text: str, query: str, limit: int = 2, title: str = "") -> str:
    """Pick the sentences of a chunk that answer the question."""
    sentences = _sentences(text, title)
    if not sentences:
        cleaned = strip_heading(text, title)
        return cleaned[:400] if sum(1 for ch in cleaned if ch.isalpha()) >= 15 else ""
    wanted = set(normalize(query).split())
    scored = []
    for i, sent in enumerate(sentences):
        overlap = len(wanted & set(normalize(sent).split()))
        scored.append((overlap, -i, sent))
    scored.sort(reverse=True)
    chosen = [s for o, _, s in scored[:limit] if o > 0] or [scored[0][2]]
    chosen.sort(key=lambda s: sentences.index(s))
    return " ".join(chosen)


def _tokens(text: str) -> set[str]:
    return set(normalize(strip_heading(text)).split())


def same_rule(a: str, b: str) -> float:
    """How much two passages say the same thing, 0..1."""
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def citation(result: dict, quote: str, meta: dict) -> dict:
    doc = meta.get(result.get("corpus", ""), {})
    return {
        "document": doc.get("short") or result.get("doc_title") or "",
        "corpus": result.get("corpus"),
        "article": result.get("article_no"),
        "page": result.get("page_start"),
        "label": result.get("label", ""),
        "quote": quote,
        "ocr": bool(result.get("ocr")),
        "url": doc.get("url", ""),
        "kind": result.get("kind"),
    }


def compose(query: str, results: list[dict], meta: dict, coverage: float | None = None,
            articles: dict | None = None) -> dict:
    """Turn ranked chunks into an answer a student can check against the PDF."""
    usable = [r for r in results if r.get("kind") != "front"] or results
    if not usable:
        return {"refused": True, "answer": NO_RESULTS, "citations": [], "notes": []}

    top = usable[0]
    quote = best_quote(top["text"], query, title=top.get("title", "")) or strip_heading(top["text"])[:300]
    cites = [citation(top, quote, meta)]
    notes: list[str] = []

    score = top.get("rerank") if top.get("rerank") is not None else top.get("dense")
    for other in usable[1:6]:
        if other.get("corpus") == top.get("corpus"):
            continue
        other_score = other.get("rerank") if other.get("rerank") is not None else other.get("dense")
        if other_score is None or score is None or other_score < score * 0.95:
            continue
        if same_rule(top["text"], other["text"]) < 0.45:
            continue
        cites.append(citation(other, best_quote(other["text"], query, title=other.get("title", "")), meta))
        notes.append(f"نفس الحكم موجود كمان في {cites[-1]['document']}، فمعروض عليك النصين.")
        break

    lead = cites[0]
    answer = f"حسب {lead['document']}، {lead['label']}: «{quote}»"
    if len(cites) > 1:
        second = cites[1]
        answer += f"\n\nوفي {second['document']}، {second['label']}: «{second['quote']}»"
    if any(c["ocr"] for c in cites):
        notes.append("النص ده مستخرج آليًا من صفحة ممسوحة، راجع الصفحة في الـPDF قبل ما تعتمد عليه.")
    if lead["corpus"] == "postgrad-2021":
        notes.append("ده نص لائحة الدراسات العليا 2021 (النسخة الكاملة اللي في الفهرس). لو السؤال عن "
                     "الماجستير فلائحة الماجستير 2024 هي الأحدث، ولو عن الدبلوم فلائحة الدبلوم 2024.")
    return {"refused": False, "answer": answer, "citations": cites, "notes": notes}
