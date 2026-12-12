"""Measure retrieval on the labelled student questions.

    python eval/run_eval.py --mode embed
    python eval/run_eval.py --mode bm25 --filtered
    python eval/run_eval.py --mode hybrid --mixed
    python eval/run_eval.py --mode report

--filtered restricts the search to the document a question belongs to, which is
what the app does when a student picks a program. --mixed searches every
document at once, which is the harder question of "which bylaw is this from".
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.retrieve import Retriever  # noqa: E402

GOLD = ROOT / "eval" / "gold.jsonl"
OOS = ROOT / "eval" / "out_of_scope.jsonl"
VECTORS = ROOT / "eval" / "query_vectors.npz"
INDEX = ROOT / "data" / "index"
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_relevant(chunk: dict, gold: dict) -> bool:
    if chunk.get("corpus") != gold.get("corpus"):
        return False
    if chunk.get("article_no") is not None and chunk["article_no"] in (gold.get("gold_articles") or []):
        return True
    return chunk.get("kind") == "page" and chunk.get("page_start") in (gold.get("gold_pages") or [])


def run_mode(mode: str, filtered: bool) -> dict:
    retriever = Retriever(INDEX, use_dense=mode != "bm25", use_rerank=mode == "hybrid_rerank")
    gold, oos = load_jsonl(GOLD), load_jsonl(OOS)
    vectors = np.load(VECTORS) if VECTORS.exists() else None
    names = list(vectors.keys()) if vectors is not None else []

    rows = []
    for i, item in enumerate(gold):
        qvec = vectors[names[i]] if i < len(names) else None
        ranked = retriever.search(item["q"], k=10, mode=mode, qvec=qvec,
                                  corpora=[item["corpus"]] if filtered else None)
        hit = next((r for r, ch in enumerate(ranked, start=1) if is_relevant(ch, item)), None)
        top = ranked[0] if ranked else {}
        rows.append({
            "q": item["q"], "corpus": item["corpus"], "first_hit": hit,
            "top1": top.get("chunk_id"), "top1_corpus": top.get("corpus"),
            "top1_article": top.get("article_no"),
            "top1_score": top.get("rerank", top.get("dense", top.get("bm25"))),
        })

    oos_rows = []
    for j, item in enumerate(oos):
        qvec = vectors[names[len(gold) + j]] if len(names) > len(gold) + j else None
        ranked = retriever.search(item["q"], k=5, mode=mode, qvec=qvec)
        top = ranked[0] if ranked else {}
        oos_rows.append({"q": item["q"], "top1": top.get("chunk_id"),
                         "top1_score": top.get("rerank", top.get("dense", top.get("bm25")))})

    hits = [r["first_hit"] for r in rows]
    n = len(rows)
    summary = {
        "mode": mode, "filtered": filtered, "n": n,
        "recall@1": sum(1 for h in hits if h == 1) / n,
        "recall@3": sum(1 for h in hits if h and h <= 3) / n,
        "recall@5": sum(1 for h in hits if h and h <= 5) / n,
        "mrr@10": sum(1 / h for h in hits if h) / n,
        "ndcg@10": sum(1 / math.log2(h + 1) for h in hits if h and h <= 10) / n,
        "rerank_active": retriever.use_rerank, "dense_active": retriever._dense_ok,
    }
    tag = f"{mode}_{'filtered' if filtered else 'mixed'}"
    (ROOT / "eval" / f"results_{tag}.json").write_text(
        json.dumps({"summary": summary, "questions": rows, "out_of_scope": oos_rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def embed_queries() -> None:
    from rag.retrieve import embed_texts

    qs = [g["q"] for g in load_jsonl(GOLD)] + [g["q"] for g in load_jsonl(OOS)]
    vectors = embed_texts(qs)
    np.savez(VECTORS, **{f"q{i}": v for i, v in enumerate(vectors)})
    print(f"cached {vectors.shape[0]} question vectors")


def report() -> None:
    lines = ["| configuration | set | Recall@1 | Recall@3 | Recall@5 | MRR@10 | nDCG@10 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for path in sorted((ROOT / "eval").glob("results_*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))["summary"]
        lines.append(f"| {s['mode']} | {'filtered' if s['filtered'] else 'mixed'} | {s['recall@1']:.3f} | "
                     f"{s['recall@3']:.3f} | {s['recall@5']:.3f} | {s['mrr@10']:.3f} | {s['ndcg@10']:.3f} |")
    print("\n".join(lines))
    (ROOT / "eval" / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=list(MODES) + ["embed", "report"])
    ap.add_argument("--filtered", action="store_true")
    ap.add_argument("--mixed", action="store_true")
    args = ap.parse_args()
    if args.mode == "embed":
        embed_queries()
    elif args.mode == "report":
        report()
    else:
        run_mode(args.mode, filtered=args.filtered)
