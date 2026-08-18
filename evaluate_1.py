import os
import re
import json
import math
import pickle
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple, Optional

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# =================================
# 0. Paths and config
# =================================

BASE_DIR = Path("/eos/home-r/rjiang/RAG_muon_collider")
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

INDEX_DIR = BASE_DIR / "data" / "index"
EVAL_DIR = BASE_DIR / "data" / "eval"

FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"

EVAL_QUERY_PATH = EVAL_DIR / "queries_eval.json"
RESULT_PATH = EVAL_DIR / "eval_results.json"

TOP_K_LIST = [1, 3, 5]
SEARCH_TOP_K = 5

LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")

# EOS cache
os.environ["HF_HOME"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache/hub"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache/sentence_transformers"

CLIENT = None
EMBED_MODEL = None


# =================================
# 1. Data structure
# =================================

@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    text: str
    score: float


# =================================
# 2. Helpers
# =================================

def get_client() -> Optional[OpenAI]:
    global CLIENT
    if CLIENT is None and OPENROUTER_API_KEY:
        CLIENT = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )
    return CLIENT


def get_local_model() -> SentenceTransformer:
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL


def tokenize_for_bm25(text: str) -> List[str]:
    text = text.lower()
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text)


def get_query_embedding(query: str) -> np.ndarray:
    model = get_local_model()
    vec = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    return vec


def load_artifacts():
    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")
    if not BM25_PATH.exists():
        raise FileNotFoundError(f"BM25 file not found: {BM25_PATH}")

    index = faiss.read_index(str(FAISS_INDEX_PATH))

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunk_records = json.load(f)

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)

    bm25 = bm25_data["bm25"]
    return index, chunk_records, bm25


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text.strip())
        text = re.sub(r"\s*```$", "", text.strip())
    return text.strip()


def extract_json_object(text: str) -> Optional[str]:
    text = strip_json_fence(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return None


def safe_parse_judge_json(raw: str) -> Dict[str, Any]:
    raw = raw.strip()

    try:
        return json.loads(raw)
    except Exception:
        pass

    stripped = strip_json_fence(raw)
    try:
        return json.loads(stripped)
    except Exception:
        pass

    obj = extract_json_object(raw)
    if obj:
        try:
            return json.loads(obj)
        except Exception:
            pass

    return {
        "grade": "ParseError",
        "justification": raw
    }


# =================================
# 3. Retrievers
# =================================

class DenseRetriever:
    def __init__(self, index, chunk_records: List[Dict[str, Any]]):
        self.index = index
        self.chunk_records = chunk_records

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        q_emb = get_query_embedding(query)
        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunk_records):
                continue
            rec = self.chunk_records[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=int(rec["chunk_id"]),
                    source=rec["source"],
                    text=rec["text"],
                    score=float(score)
                )
            )
        return results


class BM25Retriever:
    def __init__(self, bm25, chunk_records: List[Dict[str, Any]]):
        self.bm25 = bm25
        self.chunk_records = chunk_records

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked_idx = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in ranked_idx:
            rec = self.chunk_records[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=int(rec["chunk_id"]),
                    source=rec["source"],
                    text=rec["text"],
                    score=float(scores[idx])
                )
            )
        return results


class HybridRetriever:
    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever):
        self.dense = dense
        self.bm25 = bm25

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        dense_results = self.dense.search(query, top_k=top_k)
        bm25_results = self.bm25.search(query, top_k=top_k)

        merged = {}

        for rank, item in enumerate(dense_results, start=1):
            merged[item.chunk_id] = {
                "score": 1.0 / (60 + rank),
                "chunk": item,
            }

        for rank, item in enumerate(bm25_results, start=1):
            if item.chunk_id not in merged:
                merged[item.chunk_id] = {
                    "score": 1.0 / (60 + rank),
                    "chunk": item,
                }
            else:
                merged[item.chunk_id]["score"] += 1.0 / (60 + rank)

        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

        return [
            RetrievedChunk(
                chunk_id=r["chunk"].chunk_id,
                source=r["chunk"].source,
                text=r["chunk"].text,
                score=float(r["score"])
            )
            for r in ranked[:top_k]
        ]


# =================================
# 4. Metrics
# =================================

def precision_at_k(retrieved: List[Any], relevant: Set[Any], k: int) -> float:
    hits = sum(1 for x in retrieved[:k] if x in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: List[Any], relevant: Set[Any], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for x in retrieved[:k] if x in relevant)
    return hits / len(relevant)


def reciprocal_rank(retrieved: List[Any], relevant: Set[Any]) -> float:
    for rank, x in enumerate(retrieved, start=1):
        if x in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(retrieved: List[Any], relevant: Set[Any], k: int) -> float:
    score = 0.0
    for i, x in enumerate(retrieved[:k], start=1):
        rel = 1 if x in relevant else 0
        if rel:
            score += rel / math.log2(i + 1)
    return score


def ndcg_at_k(retrieved: List[Any], relevant: Set[Any], k: int) -> float:
    if not relevant:
        return 0.0
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    dcg = dcg_at_k(retrieved, relevant, k)
    return dcg / idcg if idcg > 0 else 0.0


def compute_metrics(retrieved_list: List[Any], relevant_set: Set[Any]) -> Dict[str, float]:
    out = {}
    for k in TOP_K_LIST:
        out[f"P@{k}"] = precision_at_k(retrieved_list, relevant_set, k)
        out[f"R@{k}"] = recall_at_k(retrieved_list, relevant_set, k)

    out["MRR"] = reciprocal_rank(retrieved_list, relevant_set)
    out["NDCG@3"] = ndcg_at_k(retrieved_list, relevant_set, 3)
    out["NDCG@5"] = ndcg_at_k(retrieved_list, relevant_set, 5)
    return out


def average_metrics(metric_list: List[Dict[str, float]]) -> Dict[str, float]:
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


# =================================
# 5. Retrieval evaluation
# =================================

def evaluate_retriever(
    retriever,
    queries: List[Dict[str, Any]],
    valid_chunk_ids: Set[int],
    chunk_id_to_source: Dict[int, str],
    system_name: str
) -> Tuple[Dict[str, float], Dict[str, float], List[Dict[str, Any]]]:
    chunk_metrics_all = []
    source_metrics_all = []
    debug_rows = []

    for item in queries:
        query = item["query"]

        gold_chunk_ids = set(int(x) for x in item.get("relevant_chunk_ids", []))
        gold_chunk_ids_valid = set(x for x in gold_chunk_ids if x in valid_chunk_ids)
        gold_sources = set(chunk_id_to_source[x] for x in gold_chunk_ids_valid)

        results = retriever.search(query, top_k=SEARCH_TOP_K)

        retrieved_chunk_ids = [r.chunk_id for r in results]
        retrieved_sources = [r.source for r in results]

        chunk_metrics = compute_metrics(retrieved_chunk_ids, gold_chunk_ids_valid)
        source_metrics = compute_metrics(retrieved_sources, gold_sources)

        chunk_metrics_all.append(chunk_metrics)
        source_metrics_all.append(source_metrics)

        debug_rows.append({
            "query": query,
            "query_type": item.get("query_type", "unspecified"),
            "system": system_name,
            "gold_chunk_ids_raw": sorted(list(gold_chunk_ids)),
            "gold_chunk_ids_valid": sorted(list(gold_chunk_ids_valid)),
            "gold_sources": sorted(list(gold_sources)),
            "retrieved": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "score": r.score
                }
                for i, r in enumerate(results)
            ],
            "chunk_metrics": chunk_metrics,
            "source_metrics": source_metrics
        })

    return average_metrics(chunk_metrics_all), average_metrics(source_metrics_all), debug_rows


# =================================
# 6. Answer-level evaluation
# =================================

def build_context(results: List[RetrievedChunk]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[Context {i}]\n"
            f"Source: {r.source}\n"
            f"Chunk ID: {r.chunk_id}\n"
            f"Text:\n{r.text}\n"
        )
    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)


def answer_with_context(query: str, results: List[RetrievedChunk]) -> str:
    client = get_client()
    if client is None:
        raise RuntimeError("OPENROUTER_API_KEY missing, cannot run answer generation.")

    context = build_context(results)

    system_prompt = (
        "You are a careful research assistant. "
        "Answer only using the provided context. "
        "If the context is insufficient, say so clearly."
    )

    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Provide a concise answer grounded only in the context."
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content


def judge_answer_with_rubric(
    query: str,
    answer: str,
    rubric: str,
    reference_points: List[str]
) -> Dict[str, Any]:
    client = get_client()
    if client is None:
        raise RuntimeError("OPENROUTER_API_KEY missing, cannot run judge evaluation.")

    judge_system = (
        "You are an evaluator for a retrieval-augmented QA system. "
        "Grade the answer using exactly one of these labels: "
        "Poor, Below Average, Satisfactory, Good. "
        "Use the rubric and reference points. "
        "Return JSON only with keys: grade, justification."
    )

    judge_user = (
        f"Query:\n{query}\n\n"
        f"Answer:\n{answer}\n\n"
        f"Rubric:\n{rubric}\n\n"
        f"Reference points:\n{json.dumps(reference_points, ensure_ascii=False, indent=2)}\n\n"
        "Return valid JSON only."
    )

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": judge_system},
            {"role": "user", "content": judge_user},
        ],
        temperature=0.0,
    )

    raw = response.choices[0].message.content.strip()
    return safe_parse_judge_json(raw)


def evaluate_llm_judge(
    retriever,
    queries: List[Dict[str, Any]],
    system_name: str
) -> Dict[str, Any]:
    rows = []
    grade_counts = {
        "Poor": 0,
        "Below Average": 0,
        "Satisfactory": 0,
        "Good": 0,
        "ParseError": 0,
    }

    for item in queries:
        query = item["query"]
        rubric = item.get("rubric", "")
        reference_points = item.get("reference_points", [])

        results = retriever.search(query, top_k=SEARCH_TOP_K)
        answer = answer_with_context(query, results)
        judged = judge_answer_with_rubric(query, answer, rubric, reference_points)

        grade = judged.get("grade", "ParseError")
        if grade not in grade_counts:
            grade = "ParseError"
        grade_counts[grade] += 1

        rows.append({
            "query": query,
            "query_type": item.get("query_type", "unspecified"),
            "system": system_name,
            "answer": answer,
            "judge": judged,
            "retrieved": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "score": r.score
                }
                for i, r in enumerate(results)
            ]
        })

    total = max(1, len(rows))
    grade_fractions = {k: v / total for k, v in grade_counts.items()}

    return {
        "grade_counts": grade_counts,
        "grade_fractions": grade_fractions,
        "examples": rows
    }


# =================================
# 7. Summaries by query type
# =================================

def summarize_by_query_type(debug_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped = {}
    for row in debug_rows:
        qtype = row.get("query_type", "unspecified")
        grouped.setdefault(qtype, {"chunk": [], "source": []})
        grouped[qtype]["chunk"].append(row["chunk_metrics"])
        grouped[qtype]["source"].append(row["source_metrics"])

    out = {}
    for qtype, vals in grouped.items():
        out[qtype] = {
            "chunk_level": average_metrics(vals["chunk"]),
            "source_level": average_metrics(vals["source"]),
            "n_queries": len(vals["chunk"]),
        }
    return out


# =================================
# 8. Main
# =================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--judge_answers",
        action="store_true",
        help="Also run LLM-as-judge answer grading."
    )
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading artifacts...")
    index, chunk_records, bm25 = load_artifacts()

    dense = DenseRetriever(index, chunk_records)
    sparse = BM25Retriever(bm25, chunk_records)
    hybrid = HybridRetriever(dense, sparse)

    print("Loading evaluation queries...")
    with open(EVAL_QUERY_PATH, "r", encoding="utf-8") as f:
        query_data = json.load(f)

    valid_chunk_ids = set(int(x["chunk_id"]) for x in chunk_records)
    chunk_id_to_source = {int(x["chunk_id"]): x["source"] for x in chunk_records}

    all_results = {}

    for set_name in ["set1_exact_match", "set2_paraphrase"]:
        print(f"Evaluating Dense on {set_name} ...")
        dense_chunk_avg, dense_source_avg, dense_debug = evaluate_retriever(
            dense, query_data[set_name], valid_chunk_ids, chunk_id_to_source, "Dense"
        )

        print(f"Evaluating BM25 on {set_name} ...")
        bm25_chunk_avg, bm25_source_avg, bm25_debug = evaluate_retriever(
            sparse, query_data[set_name], valid_chunk_ids, chunk_id_to_source, "BM25"
        )

        print(f"Evaluating Hybrid on {set_name} ...")
        hybrid_chunk_avg, hybrid_source_avg, hybrid_debug = evaluate_retriever(
            hybrid, query_data[set_name], valid_chunk_ids, chunk_id_to_source, "Hybrid"
        )

        all_results[set_name] = {
            "Dense": {
                "chunk_level": dense_chunk_avg,
                "source_level": dense_source_avg
            },
            "BM25": {
                "chunk_level": bm25_chunk_avg,
                "source_level": bm25_source_avg
            },
            "Hybrid": {
                "chunk_level": hybrid_chunk_avg,
                "source_level": hybrid_source_avg
            },
            "by_query_type": {
                "Dense": summarize_by_query_type(dense_debug),
                "BM25": summarize_by_query_type(bm25_debug),
                "Hybrid": summarize_by_query_type(hybrid_debug),
            },
            "debug_examples": {
                "Dense": dense_debug,
                "BM25": bm25_debug,
                "Hybrid": hybrid_debug
            }
        }

        if args.judge_answers:
            print(f"Running LLM-as-judge on {set_name} ...")
            all_results[set_name]["llm_judge"] = {
                "Dense": evaluate_llm_judge(dense, query_data[set_name], "Dense"),
                "BM25": evaluate_llm_judge(sparse, query_data[set_name], "BM25"),
                "Hybrid": evaluate_llm_judge(hybrid, query_data[set_name], "Hybrid"),
            }

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("\n===== Evaluation Results =====")
    print(json.dumps(all_results, ensure_ascii=False, indent=2))
    print(f"\nSaved to: {RESULT_PATH}")


if __name__ == "__main__":
    main()
