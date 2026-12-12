"""Build the index from every document in data/corpus/manifest.json.

    python scripts/ingest.py                       # everything in the manifest
    python scripts/ingest.py --only faculty-2019   # one corpus
    python scripts/ingest.py path/to/new.pdf --id my-corpus --title "..."

The index is rebuilt from scratch each run, so ingesting a new document is one
command: drop the file in data/corpus, add a manifest entry (or pass --id and
--title), run this.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.extract import build_chunks, read_document  # noqa: E402
from rag.index import build_bm25, save_bm25  # noqa: E402

CORPUS = ROOT / "data" / "corpus"
DEFAULT_INDEX = ROOT / "data" / "index"


def load_manifest() -> list[dict]:
    return json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("documents", nargs="*", help="extra files to ingest")
    ap.add_argument("--id", help="corpus id for an extra file")
    ap.add_argument("--title", help="document title for an extra file")
    ap.add_argument("--level", default="undergraduate")
    ap.add_argument("--only", nargs="*", help="ingest only these corpus ids")
    ap.add_argument("--out", default=str(DEFAULT_INDEX))
    ap.add_argument("--no-dense", action="store_true")
    args = ap.parse_args()

    entries = load_manifest()
    for extra in args.documents:
        entries.append({
            "id": args.id or Path(extra).stem,
            "file": extra,
            "title": args.title or Path(extra).stem,
            "short": args.title or Path(extra).stem,
            "level": args.level, "scope": "", "year": "", "authority": "primary", "note": "",
        })
    if args.only:
        entries = [e for e in entries if e["id"] in args.only]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    chunks, articles, report = [], {}, []

    for entry in entries:
        path = Path(entry["file"])
        if not path.is_absolute():
            path = CORPUS / path
        pages = read_document(path)
        doc_chunks, doc_articles = build_chunks(pages, corpus=entry["id"], doc_title=entry.get("short") or entry["title"])
        chunks.extend(doc_chunks)
        articles[entry["id"]] = doc_articles
        scanned = sorted({p for p, _, s in pages if s})
        report.append({"id": entry["id"], "pages": len(pages), "chunks": len(doc_chunks),
                       "articles": len(doc_articles), "scanned_pages": scanned})
        print(f"{entry['id']}: {len(pages)} pages, {len(doc_chunks)} chunks, "
              f"{len(doc_articles)} articles" + (f", OCR pages {scanned}" if scanned else ""))

    with (out / "chunks.jsonl").open("w", encoding="utf-8") as fh:
        for ch in chunks:
            record = dict(ch.__dict__)
            record["label"] = ch.label
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out / "articles.json").write_text(json.dumps(articles, ensure_ascii=False), encoding="utf-8")

    print("building BM25")
    save_bm25(build_bm25([{"text": f"{c.doc_title} {c.label} {c.text}"} for c in chunks]), out / "bm25.json")

    config = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_chunks": len(chunks),
        "corpora": [{k: e.get(k) for k in ("id", "title", "short", "level", "scope", "year", "authority", "note", "url")} for e in entries],
        "documents": report,
        "dense": False,
        "embed_model": None,
    }
    if not args.no_dense:
        print("embedding chunks")
        import numpy as np

        from rag.retrieve import EMBED_MODEL, embed_texts

        vectors = embed_texts([f"{c.doc_title} | {c.label}. {c.text}" for c in chunks])
        np.save(out / "embeddings.npy", vectors)
        config["dense"] = True
        config["embed_model"] = EMBED_MODEL
        print(f"  embeddings {vectors.shape}")

    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
