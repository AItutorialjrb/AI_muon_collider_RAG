#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
check_chunk_truth.py

Purpose
-------
Before trusting any retrieval metric, verify that the chunk IDs in queries_eval*.json
still refer to the intended chunks in the current chunks.json.

This script checks:
1. Whether every annotated chunk_id exists in chunks.json.
2. Whether the annotated chunk text/source looks relevant to the query.
3. Whether Dense/BM25/Hybrid retrieval retrieves the annotated chunks.
4. Whether retrieved chunks are from the same source as the annotated chunks.
5. Whether chunk-level failure is actually source-level success.
6. Produces CSV files for manual relevance relabelling.

Recommended usage
-----------------
cd /eos/home-r/rjiang/RAG_muon_collider

python check_chunk_truth.py \
  --query_file data/eval/queries_eval_v4_jinst_60.json \
  --out_dir data/eval/chunk_truth_audit \
  --top_k 50

Then inspect:
- data/eval/chunk_truth_audit/gold_chunk_preview.csv
- data/eval/chunk_truth_audit/retrieval_candidate_review.csv

Use retrieval_candidate_review.csv to manually assign relevance:
3 = directly answers the query
2 = strongly supports the answer
1 = relevant background
0 = not relevant
"""

import os
import re
import csv
import json
import pickle
import argparse
from pathlib import Path
from typing import Dict, List, Any, Set

import faiss
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


BASE_DIR = Path("/eos/home-r/rjiang/RAG_muon_collider")
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

INDEX_DIR = BASE_DIR / "data" / "index"
FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"

LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

RRF_K = 60


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text.lower())


def flatten_queries(query_data: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows = []
    for set_name, items in query_data.items():
        for i, item in enumerate(items):
            item = dict(item)
            item["_set_name"] = set_name
            item["_query_index"] = i
            rows.append(item)
    return rows


def get_relevance_dict(item: Dict[str, Any]) -> Dict[int, int]:
    if "relevance" in item and isinstance(item["relevance"], dict):
        return {int(k): int(v) for k, v in item["relevance"].items() if int(v) > 0}
    return {int(x): 3 for x in item.get("relevant_chunk_ids", [])}


def is_unanswerable(item: Dict[str, Any]) -> bool:
    return item.get("query_type") == "unanswerable" or len(get_relevance_dict(item)) == 0


def preview(text: str, n: int = 500) -> str:
    return " ".join((text or "").replace("\n", " ").split())[:n]


def lexical_overlap(query: str, text: str) -> float:
    q = set(tokenize(query))
    if not q:
        return 0.0
    t = set(tokenize(text))
    return len(q & t) / len(q)


class Dense:
    def __init__(self, index, chunks, model_name):
        self.index = index
        self.chunks = chunks
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)

    def search(self, query: str, top_k: int):
        emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")
        scores, idxs = self.index.search(emb, top_k)
        out = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            r = self.chunks[int(idx)]
            out.append({
                "chunk_id": int(r["chunk_id"]),
                "source": r["source"],
                "title": r.get("title", ""),
                "text": r["text"],
                "score": float(score),
                "channel": "dense",
            })
        return out


class BM25:
    def __init__(self, bm25, chunks):
        self.bm25 = bm25
        self.chunks = chunks

    def search(self, query: str, top_k: int):
        scores = self.bm25.get_scores(tokenize(query))
        idxs = np.argsort(scores)[::-1][:top_k]
        out = []
        for idx in idxs:
            r = self.chunks[int(idx)]
            out.append({
                "chunk_id": int(r["chunk_id"]),
                "source": r["source"],
                "title": r.get("title", ""),
                "text": r["text"],
                "score": float(scores[idx]),
                "channel": "bm25",
            })
        return out


def rrf_fuse(dense_results, bm25_results, top_k: int, dense_weight: float = 0.5, bm25_weight: float = 0.5):
    merged = {}

    def add(results, weight, channel):
        for rank, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            if cid not in merged:
                merged[cid] = {
                    **item,
                    "rrf_score": 0.0,
                    "channels": set(),
                    "dense_rank": None,
                    "bm25_rank": None,
                }
            merged[cid]["rrf_score"] += weight / (RRF_K + rank)
            merged[cid]["channels"].add(channel)
            merged[cid][f"{channel}_rank"] = rank

    add(dense_results, dense_weight, "dense")
    add(bm25_results, bm25_weight, "bm25")

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    out = []
    for x in ranked[:top_k]:
        x = dict(x)
        x["score"] = x["rrf_score"]
        x["channel"] = "+".join(sorted(x["channels"]))
        x.pop("channels", None)
        out.append(x)
    return out


def dedupe_sources(sources: List[str]) -> List[str]:
    seen = set()
    out = []
    for s in sources:
        if s not in seen:
            out.append(s)
            seen.add(s)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_file", required=True)
    parser.add_argument("--out_dir", default=str(BASE_DIR / "data" / "eval" / "chunk_truth_audit"))
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--dense_weight", type=float, default=0.5)
    parser.add_argument("--bm25_weight", type=float, default=0.5)
    args = parser.parse_args()

    query_file = Path(args.query_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    query_data = load_json(query_file)
    queries = flatten_queries(query_data)

    chunks = load_json(CHUNKS_PATH)
    chunk_by_id = {int(c["chunk_id"]): c for c in chunks}

    build_report = load_json(BUILD_REPORT_PATH) if BUILD_REPORT_PATH.exists() else {}
    build_model = build_report.get("local_embed_model")
    if build_model and build_model != LOCAL_EMBED_MODEL:
        raise RuntimeError(
            f"Embedding model mismatch: build={build_model}, current={LOCAL_EMBED_MODEL}. "
            "Rebuild or set LOCAL_EMBED_MODEL consistently."
        )

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    if index.ntotal != len(chunks):
        raise RuntimeError(f"FAISS index vectors={index.ntotal}, chunks={len(chunks)}. Rebuild index.")

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    bm25 = bm25_data["bm25"]

    dense = Dense(index, chunks, LOCAL_EMBED_MODEL)
    sparse = BM25(bm25, chunks)

    summary_rows = []
    gold_preview_rows = []
    candidate_rows = []

    for qi, item in enumerate(queries):
        query = item["query"]
        rel = get_relevance_dict(item)
        answerable = not is_unanswerable(item)

        invalid_gold = [cid for cid in rel if cid not in chunk_by_id]

        gold_sources = []
        for cid, grade in rel.items():
            if cid not in chunk_by_id:
                gold_preview_rows.append({
                    "query_index": qi,
                    "set": item.get("_set_name", ""),
                    "query": query,
                    "gold_chunk_id": cid,
                    "gold_grade": grade,
                    "gold_exists": False,
                    "source": "",
                    "title": "",
                    "query_gold_lexical_overlap": "",
                    "text_preview": "",
                })
                continue

            c = chunk_by_id[cid]
            gold_sources.append(c["source"])
            gold_preview_rows.append({
                "query_index": qi,
                "set": item.get("_set_name", ""),
                "query": query,
                "gold_chunk_id": cid,
                "gold_grade": grade,
                "gold_exists": True,
                "source": c["source"],
                "title": c.get("title", ""),
                "query_gold_lexical_overlap": lexical_overlap(query, c["text"]),
                "text_preview": preview(c["text"], 700),
            })

        dense_results = dense.search(query, args.top_k)
        bm25_results = sparse.search(query, args.top_k)
        hybrid_results = rrf_fuse(
            dense_results,
            bm25_results,
            args.top_k,
            dense_weight=args.dense_weight,
            bm25_weight=args.bm25_weight,
        )

        systems = {
            "dense": dense_results,
            "bm25": bm25_results,
            "hybrid": hybrid_results,
        }

        gold_set = set(rel.keys())
        gold_source_set = set(gold_sources)

        for system_name, results in systems.items():
            retrieved_ids = [r["chunk_id"] for r in results]
            retrieved_sources = [r["source"] for r in results]
            retrieved_sources_dedup = dedupe_sources(retrieved_sources)

            first_gold_rank = None
            for rank, cid in enumerate(retrieved_ids, start=1):
                if cid in gold_set:
                    first_gold_rank = rank
                    break

            first_source_rank = None
            for rank, src in enumerate(retrieved_sources_dedup, start=1):
                if src in gold_source_set:
                    first_source_rank = rank
                    break

            summary_rows.append({
                "query_index": qi,
                "set": item.get("_set_name", ""),
                "query_type": item.get("query_type", ""),
                "difficulty": item.get("difficulty", ""),
                "answerable": answerable,
                "query": query,
                "system": system_name,
                "n_gold_chunks": len(gold_set),
                "n_invalid_gold": len(invalid_gold),
                "chunk_hit_top10": int(any(cid in gold_set for cid in retrieved_ids[:10])),
                "chunk_hit_top50": int(any(cid in gold_set for cid in retrieved_ids[:50])),
                "first_gold_chunk_rank": first_gold_rank if first_gold_rank is not None else "",
                "source_hit_top10": int(any(src in gold_source_set for src in retrieved_sources_dedup[:10])),
                "source_hit_top50": int(any(src in gold_source_set for src in retrieved_sources_dedup[:50])),
                "first_gold_source_rank": first_source_rank if first_source_rank is not None else "",
                "gold_sources": " || ".join(sorted(gold_source_set)),
                "top5_chunks": " ".join(str(x) for x in retrieved_ids[:5]),
                "top5_sources": " || ".join(retrieved_sources_dedup[:5]),
            })

        # Candidate review file. One row per retrieved candidate, from hybrid top-k.
        for rank, r in enumerate(hybrid_results, start=1):
            cid = r["chunk_id"]
            candidate_rows.append({
                "query_index": qi,
                "set": item.get("_set_name", ""),
                "query_type": item.get("query_type", ""),
                "difficulty": item.get("difficulty", ""),
                "query": query,
                "ground_truth_answer": item.get("ground_truth_answer", item.get("answer", "")),
                "key_points": " || ".join(item.get("key_points", item.get("answer_points", item.get("reference_points", [])))),
                "candidate_rank": rank,
                "candidate_chunk_id": cid,
                "candidate_source": r["source"],
                "candidate_title": r.get("title", ""),
                "candidate_channel": r.get("channel", ""),
                "candidate_score": r.get("score", ""),
                "is_existing_gold": int(cid in gold_set),
                "existing_gold_grade": rel.get(cid, 0),
                "same_source_as_gold": int(r["source"] in gold_source_set),
                "query_candidate_lexical_overlap": lexical_overlap(query, r["text"]),
                "ASSIGN_RELEVANCE_0_1_2_3": "",
                "candidate_text_preview": preview(r["text"], 900),
            })

    def write_csv(path: Path, rows: List[Dict[str, Any]]):
        if not rows:
            return
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(out_dir / "chunk_id_audit_summary.csv", summary_rows)
    write_csv(out_dir / "gold_chunk_preview.csv", gold_preview_rows)
    write_csv(out_dir / "retrieval_candidate_review.csv", candidate_rows)

    # Compact JSON summary
    n_answerable = sum(1 for q in queries if not is_unanswerable(q))
    invalid_total = sum(1 for q in queries for cid in get_relevance_dict(q) if cid not in chunk_by_id)

    compact = {
        "query_file": str(query_file),
        "n_queries_total": len(queries),
        "n_answerable": n_answerable,
        "n_unanswerable": len(queries) - n_answerable,
        "n_chunks": len(chunks),
        "faiss_vectors": int(index.ntotal),
        "embedding_model": LOCAL_EMBED_MODEL,
        "invalid_gold_chunk_ids_total": invalid_total,
        "outputs": {
            "chunk_id_audit_summary": str(out_dir / "chunk_id_audit_summary.csv"),
            "gold_chunk_preview": str(out_dir / "gold_chunk_preview.csv"),
            "retrieval_candidate_review": str(out_dir / "retrieval_candidate_review.csv"),
        },
        "manual_annotation_instruction": {
            "file_to_edit": str(out_dir / "retrieval_candidate_review.csv"),
            "column": "ASSIGN_RELEVANCE_0_1_2_3",
            "grade_3": "directly answers the query",
            "grade_2": "strongly supports the answer",
            "grade_1": "relevant background or same-document context",
            "grade_0": "not relevant"
        }
    }
    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(compact, f, ensure_ascii=False, indent=2)

    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()

