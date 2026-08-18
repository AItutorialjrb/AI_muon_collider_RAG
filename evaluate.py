import os
import re
import json
import math
import pickle
import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple, Optional

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# ============================================================
# 0. Config
# ============================================================

BASE_DIR = Path("/eos/home-r/rjiang/RAG_muon_collider")
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

INDEX_DIR = BASE_DIR / "data" / "index"
EVAL_DIR = BASE_DIR / "data" / "eval"

FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"

EVAL_QUERY_PATH = EVAL_DIR / "queries_eval_v4_template.json"
RESULT_PATH = EVAL_DIR / "eval_results_v4.json"

LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)

TOP_K_LIST = [1, 3, 5, 10]
SEARCH_TOP_K = 50
FINAL_TOP_K = 10
RRF_K = 60
BOOTSTRAP_N = 2000
RANDOM_SEED = 42

os.environ["HF_HOME"] = str(BASE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "hf_cache" / "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(BASE_DIR / "hf_cache" / "sentence_transformers")

CLIENT = None
EMBED_MODEL = None


# ============================================================
# 1. Structures
# ============================================================

@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    title: str
    text: str
    score: float
    channel: str = "unknown"


# ============================================================
# 2. Utilities
# ============================================================

def seed_everything(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_client() -> Optional[OpenAI]:
    global CLIENT
    if CLIENT is None and OPENROUTER_API_KEY:
        CLIENT = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    return CLIENT


def get_local_model() -> SentenceTransformer:
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text.lower())


def get_query_embedding(query: str) -> np.ndarray:
    model = get_local_model()
    return model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_json_object(text: str) -> Optional[str]:
    text = strip_json_fence(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start:end + 1]
    return None


def safe_parse_json(raw: str) -> Dict[str, Any]:
    for cand in [raw, strip_json_fence(raw), extract_json_object(raw)]:
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            pass
    return {
        "grade": "ParseError",
        "key_point_coverage": 0.0,
        "hallucination": True,
        "unsupported_claims": ["Could not parse judge output."],
        "missing_key_points": [],
        "justification": raw.strip(),
    }


# ============================================================
# 3. Artifact loading and validation
# ============================================================

def load_artifacts():
    for p in [FAISS_INDEX_PATH, CHUNKS_PATH, BM25_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    chunks = load_json(CHUNKS_PATH)

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)
    bm25 = bm25_data["bm25"]

    build_report = load_json(BUILD_REPORT_PATH) if BUILD_REPORT_PATH.exists() else {}
    validate_artifacts(index, chunks, bm25, build_report)
    return index, chunks, bm25, build_report


def validate_artifacts(index, chunks, bm25, build_report):
    errors = []

    if index.ntotal != len(chunks):
        errors.append(f"FAISS vectors={index.ntotal}, chunks={len(chunks)}")

    try:
        if len(bm25.doc_freqs) != len(chunks):
            errors.append(f"BM25 docs={len(bm25.doc_freqs)}, chunks={len(chunks)}")
    except Exception:
        pass

    build_model = build_report.get("local_embed_model")
    if build_model and build_model != LOCAL_EMBED_MODEL:
        errors.append(
            f"Embedding mismatch: build used {build_model}, evaluation uses {LOCAL_EMBED_MODEL}"
        )

    if errors:
        raise RuntimeError("Artifact validation failed:\n" + "\n".join("- " + e for e in errors))


# ============================================================
# 4. Benchmark parsing
# ============================================================

def get_relevance_dict(item: Dict[str, Any]) -> Dict[int, int]:
    """
    Supports both:
    1) old binary format:
       "relevant_chunk_ids": [1,2,3]
    2) preferred graded format:
       "relevance": {"1": 3, "2": 2, "3": 1}
    """
    if "relevance" in item and isinstance(item["relevance"], dict):
        return {int(k): int(v) for k, v in item["relevance"].items() if int(v) > 0}
    return {int(x): 3 for x in item.get("relevant_chunk_ids", [])}


def get_relevant_set(item: Dict[str, Any], min_grade: int = 1) -> Set[int]:
    rel = get_relevance_dict(item)
    return {cid for cid, grade in rel.items() if grade >= min_grade}


def is_unanswerable(item: Dict[str, Any]) -> bool:
    return item.get("query_type") == "unanswerable" or len(get_relevance_dict(item)) == 0


def flatten_answerable_queries(query_data: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows = []
    for set_name, qs in query_data.items():
        for item in qs:
            item = dict(item)
            item["_set_name"] = set_name
            if not is_unanswerable(item):
                rows.append(item)
    return rows


def flatten_all_queries(query_data: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows = []
    for set_name, qs in query_data.items():
        for item in qs:
            item = dict(item)
            item["_set_name"] = set_name
            rows.append(item)
    return rows


def validate_benchmark(query_data, valid_chunk_ids: Set[int]) -> Dict[str, Any]:
    report = {"sets": {}, "warnings": []}
    for set_name, rows in query_data.items():
        invalid = []
        missing_truth = []
        unanswerable_count = 0

        for i, item in enumerate(rows):
            rel = get_relevance_dict(item)
            bad = [cid for cid in rel if cid not in valid_chunk_ids]
            if bad:
                invalid.append({"index": i, "bad_chunk_ids": bad})
            if is_unanswerable(item):
                unanswerable_count += 1
            elif not item.get("ground_truth_answer"):
                missing_truth.append(i)

        report["sets"][set_name] = {
            "n_queries": len(rows),
            "n_answerable": len(rows) - unanswerable_count,
            "n_unanswerable": unanswerable_count,
            "n_invalid_gold": len(invalid),
            "n_missing_truth": len(missing_truth),
            "invalid_examples": invalid[:5],
            "missing_truth_examples": missing_truth[:5],
        }
        if invalid:
            report["warnings"].append(f"{set_name}: invalid gold chunk IDs found.")
        if missing_truth:
            report["warnings"].append(f"{set_name}: answerable queries missing ground_truth_answer.")

    return report


def query_gold_overlap_report(query_data, chunk_by_id) -> Dict[str, Any]:
    out = {}
    for set_name, rows in query_data.items():
        vals = []
        examples = []
        for item in rows:
            rel = get_relevance_dict(item)
            if not rel:
                continue
            qtok = set(tokenize(item["query"]))
            if not qtok:
                continue
            best = 0.0
            for cid in rel:
                if cid not in chunk_by_id:
                    continue
                ttok = set(tokenize(chunk_by_id[cid]["text"]))
                best = max(best, len(qtok & ttok) / len(qtok))
            vals.append(best)
            if best > 0.8:
                examples.append({"query": item["query"], "overlap": best})
        out[set_name] = {
            "mean_max_query_token_overlap": float(np.mean(vals)) if vals else None,
            "median_max_query_token_overlap": float(np.median(vals)) if vals else None,
            "high_overlap_examples": examples[:10],
        }
    return out


# ============================================================
# 5. Retrievers
# ============================================================

class DenseRetriever:
    def __init__(self, index, chunks):
        self.index = index
        self.chunks = chunks

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        emb = get_query_embedding(query)
        scores, indices = self.index.search(emb, top_k)
        results = []
        for s, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            r = self.chunks[int(idx)]
            results.append(RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                source=r["source"],
                title=r.get("title", ""),
                text=r["text"],
                score=float(s),
                channel="dense",
            ))
        return results


class BM25Retriever:
    def __init__(self, bm25, chunks):
        self.bm25 = bm25
        self.chunks = chunks

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        scores = self.bm25.get_scores(tokenize(query))
        idxs = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in idxs:
            r = self.chunks[int(idx)]
            results.append(RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                source=r["source"],
                title=r.get("title", ""),
                text=r["text"],
                score=float(scores[idx]),
                channel="bm25",
            ))
        return results


class WeightedRRFRetriever:
    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = RRF_K,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = FINAL_TOP_K) -> List[RetrievedChunk]:
        dense_results = self.dense.search(query, top_k=SEARCH_TOP_K)
        bm25_results = self.bm25.search(query, top_k=SEARCH_TOP_K)
        merged: Dict[int, Dict[str, Any]] = {}

        def add(results, channel, weight):
            for rank, item in enumerate(results, start=1):
                if item.chunk_id not in merged:
                    merged[item.chunk_id] = {
                        "score": 0.0,
                        "chunk": item,
                        "channels": set(),
                    }
                merged[item.chunk_id]["score"] += weight / (self.rrf_k + rank)
                merged[item.chunk_id]["channels"].add(channel)

        add(dense_results, "dense", self.dense_weight)
        add(bm25_results, "bm25", self.bm25_weight)

        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        out = []
        for r in ranked[:top_k]:
            c = r["chunk"]
            out.append(RetrievedChunk(
                chunk_id=c.chunk_id,
                source=c.source,
                title=c.title,
                text=c.text,
                score=float(r["score"]),
                channel="+".join(sorted(r["channels"])),
            ))
        return out


class RandomRetriever:
    def __init__(self, chunks, seed: int = RANDOM_SEED):
        self.chunks = chunks
        self.rng = random.Random(seed)

    def search(self, query: str, top_k: int = FINAL_TOP_K) -> List[RetrievedChunk]:
        idxs = self.rng.sample(range(len(self.chunks)), min(top_k, len(self.chunks)))
        out = []
        for idx in idxs:
            r = self.chunks[idx]
            out.append(RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                source=r["source"],
                title=r.get("title", ""),
                text=r["text"],
                score=0.0,
                channel="random",
            ))
        return out


class OracleRetriever:
    def __init__(self, chunk_by_id):
        self.chunk_by_id = chunk_by_id

    def search_with_gold(self, item: Dict[str, Any], top_k: int = FINAL_TOP_K) -> List[RetrievedChunk]:
        rel = get_relevance_dict(item)
        ranked = sorted(rel.items(), key=lambda x: x[1], reverse=True)
        out = []
        for cid, grade in ranked[:top_k]:
            if cid not in self.chunk_by_id:
                continue
            r = self.chunk_by_id[cid]
            out.append(RetrievedChunk(
                chunk_id=int(r["chunk_id"]),
                source=r["source"],
                title=r.get("title", ""),
                text=r["text"],
                score=float(grade),
                channel="oracle",
            ))
        return out


# ============================================================
# 6. Retrieval metrics, binary and graded
# ============================================================

def precision_at_k(ret, relset, k):
    return sum(x in relset for x in ret[:k]) / k if k else 0.0


def recall_at_k(ret, relset, k):
    return sum(x in relset for x in ret[:k]) / len(relset) if relset else 0.0


def hit_at_k(ret, relset, k):
    return 1.0 if any(x in relset for x in ret[:k]) else 0.0


def reciprocal_rank(ret, relset):
    for i, x in enumerate(ret, start=1):
        if x in relset:
            return 1.0 / i
    return 0.0


def average_precision_at_k(ret, relset, k):
    if not relset:
        return 0.0
    hits = 0
    score = 0.0
    for i, x in enumerate(ret[:k], start=1):
        if x in relset:
            hits += 1
            score += hits / i
    return score / min(len(relset), k)


def dcg_binary(ret, relset, k):
    return sum((1.0 / math.log2(i + 1)) for i, x in enumerate(ret[:k], start=1) if x in relset)


def ndcg_binary(ret, relset, k):
    if not relset:
        return 0.0
    ideal_hits = min(len(relset), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg_binary(ret, relset, k) / idcg if idcg else 0.0


def dcg_graded(ret, relevance: Dict[int, int], k):
    score = 0.0
    for i, x in enumerate(ret[:k], start=1):
        grade = relevance.get(x, 0)
        if grade > 0:
            score += ((2 ** grade) - 1) / math.log2(i + 1)
    return score


def ndcg_graded(ret, relevance: Dict[int, int], k):
    if not relevance:
        return 0.0
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(((2 ** g) - 1) / math.log2(i + 1) for i, g in enumerate(ideal, start=1))
    return dcg_graded(ret, relevance, k) / idcg if idcg else 0.0


def compute_metrics(retrieved_ids: List[int], relevance: Dict[int, int]) -> Dict[str, float]:
    relset = {cid for cid, g in relevance.items() if g > 0}
    out = {}
    for k in TOP_K_LIST:
        out[f"P@{k}"] = precision_at_k(retrieved_ids, relset, k)
        out[f"R@{k}"] = recall_at_k(retrieved_ids, relset, k)
        out[f"Hit@{k}"] = hit_at_k(retrieved_ids, relset, k)
        out[f"MAP@{k}"] = average_precision_at_k(retrieved_ids, relset, k)
        out[f"NDCG@{k}"] = ndcg_binary(retrieved_ids, relset, k)
        out[f"gNDCG@{k}"] = ndcg_graded(retrieved_ids, relevance, k)
    out["MRR"] = reciprocal_rank(retrieved_ids, relset)
    return out


def average_metrics(rows: List[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def bootstrap_ci(rows: List[Dict[str, float]], n_bootstrap: int = BOOTSTRAP_N):
    if not rows:
        return {}
    rng = np.random.default_rng(RANDOM_SEED)
    keys = list(rows[0].keys())
    n = len(rows)
    out = {}
    for key in keys:
        vals = np.array([r[key] for r in rows], dtype=float)
        means = [np.mean(rng.choice(vals, size=n, replace=True)) for _ in range(n_bootstrap)]
        out[key] = {
            "mean": float(np.mean(vals)),
            "ci95_low": float(np.percentile(means, 2.5)),
            "ci95_high": float(np.percentile(means, 97.5)),
        }
    return out


def paired_randomisation(a_vals, b_vals, n_perm=10000):
    a = np.array(a_vals, dtype=float)
    b = np.array(b_vals, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return float("nan")
    diff = a - b
    obs = abs(np.mean(diff))
    rng = np.random.default_rng(RANDOM_SEED)
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1, 1], size=len(diff))
        if abs(np.mean(diff * signs)) >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


# ============================================================
# 7. Retrieval evaluation
# ============================================================

def source_relevance(item: Dict[str, Any], chunk_by_id: Dict[int, Dict[str, Any]]) -> Dict[str, int]:
    rel = get_relevance_dict(item)
    out = {}
    for cid, grade in rel.items():
        if cid not in chunk_by_id:
            continue
        src = chunk_by_id[cid]["source"]
        out[src] = max(out.get(src, 0), grade)
    return out


def evaluate_retriever_on_items(
    retriever,
    items: List[Dict[str, Any]],
    chunk_by_id: Dict[int, Dict[str, Any]],
    system_name: str,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    chunk_rows = []
    source_rows = []
    debug = []

    for item in items:
        q = item["query"]
        results = retriever.search(q, top_k=FINAL_TOP_K)
        ret_ids = [r.chunk_id for r in results]
        ret_sources = [r.source for r in results]

        rel_chunk = get_relevance_dict(item)
        rel_source = source_relevance(item, chunk_by_id)

        chunk_metrics = compute_metrics(ret_ids, rel_chunk)
        # source-level uses source strings as IDs
        source_metrics = compute_metrics(ret_sources, rel_source)

        chunk_rows.append(chunk_metrics)
        source_rows.append(source_metrics)

        debug.append({
            "query": q,
            "set": item.get("_set_name"),
            "query_type": item.get("query_type"),
            "difficulty": item.get("difficulty"),
            "system": system_name,
            "gold_relevance": rel_chunk,
            "retrieved": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "source": r.source,
                    "title": r.title,
                    "score": r.score,
                    "channel": r.channel,
                    "text_preview": r.text[:300].replace("\n", " "),
                }
                for i, r in enumerate(results)
            ],
            "chunk_metrics": chunk_metrics,
            "source_metrics": source_metrics,
        })

    return {
        "chunk_level": {
            "mean": average_metrics(chunk_rows),
            "bootstrap_ci95": bootstrap_ci(chunk_rows),
        },
        "source_level": {
            "mean": average_metrics(source_rows),
            "bootstrap_ci95": bootstrap_ci(source_rows),
        },
    }, debug


def summarise_by(debug: List[Dict[str, Any]], key: str):
    groups = {}
    for r in debug:
        g = r.get(key, "unspecified")
        groups.setdefault(g, {"chunk": [], "source": []})
        groups[g]["chunk"].append(r["chunk_metrics"])
        groups[g]["source"].append(r["source_metrics"])
    out = {}
    for g, vals in groups.items():
        out[g] = {
            "n": len(vals["chunk"]),
            "chunk_level_mean": average_metrics(vals["chunk"]),
            "source_level_mean": average_metrics(vals["source"]),
        }
    return out


def system_comparison(debug_by_system, metric="gNDCG@5"):
    systems = list(debug_by_system.keys())
    out = {"metric": metric, "paired_randomisation_p_values": {}}
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            a, b = systems[i], systems[j]
            av = [x["chunk_metrics"][metric] for x in debug_by_system[a]]
            bv = [x["chunk_metrics"][metric] for x in debug_by_system[b]]
            out["paired_randomisation_p_values"][f"{a}_vs_{b}"] = paired_randomisation(av, bv)
    return out


# ============================================================
# 8. Weighted RRF sweep
# ============================================================

def sweep_rrf_weights(dense, bm25, items, chunk_by_id, weights):
    out = {}
    for dw in weights:
        bw = 1.0 - dw
        name = f"Hybrid_RRF_D{dw:.1f}_B{bw:.1f}"
        retriever = WeightedRRFRetriever(dense, bm25, dense_weight=dw, bm25_weight=bw)
        summary, _ = evaluate_retriever_on_items(retriever, items, chunk_by_id, name)
        out[name] = {
            "dense_weight": dw,
            "bm25_weight": bw,
            "chunk_gNDCG@5": summary["chunk_level"]["mean"].get("gNDCG@5"),
            "chunk_Hit@5": summary["chunk_level"]["mean"].get("Hit@5"),
            "chunk_MRR": summary["chunk_level"]["mean"].get("MRR"),
            "source_gNDCG@5": summary["source_level"]["mean"].get("gNDCG@5"),
        }
    best = max(out.items(), key=lambda kv: (kv[1]["chunk_gNDCG@5"], kv[1]["chunk_Hit@5"]))
    return {"results": out, "best": {"name": best[0], **best[1]}}


# ============================================================
# 9. QA evaluation
# ============================================================

def build_context(results: List[RetrievedChunk], max_chunks=5, max_chars=2500):
    blocks = []
    for i, r in enumerate(results[:max_chunks], start=1):
        blocks.append(
            f"[Context {i}]\n"
            f"Chunk ID: {r.chunk_id}\n"
            f"Title: {r.title}\n"
            f"Source: {r.source}\n"
            f"Channel: {r.channel}\n"
            f"Text:\n{r.text[:max_chars]}\n"
        )
    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)


def answer_with_context(query: str, results: List[RetrievedChunk]) -> str:
    client = get_client()
    if client is None:
        raise RuntimeError("OPENROUTER_API_KEY missing, cannot run QA evaluation.")
    context = build_context(results)
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful scientific RAG assistant. Answer only using the provided context. "
                    "If the context is insufficient, say that it is insufficient. Do not invent numbers or claims."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{query}\n\nRetrieved context:\n{context}\n\nProvide a concise grounded answer.",
            },
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


def judge_answer(item: Dict[str, Any], answer: str, results: List[RetrievedChunk]) -> Dict[str, Any]:
    client = get_client()
    if client is None:
        raise RuntimeError("OPENROUTER_API_KEY missing, cannot run judge.")
    context = build_context(results)
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an expert evaluator for RAG answers. Return JSON only. "
                    "Assess correctness, key point coverage, and hallucination."
                ),
            },
            {
                "role": "user",
                "content": f"""
Query:
{item["query"]}

Generated answer:
{answer}

Ground truth answer:
{item.get("ground_truth_answer", "")}

Required key points:
{json.dumps(item.get("key_points", item.get("reference_points", [])), ensure_ascii=False, indent=2)}

Forbidden / unsupported content:
{json.dumps(item.get("must_not_include", []), ensure_ascii=False, indent=2)}

Is query unanswerable?
{is_unanswerable(item)}

Retrieved context:
{context}

Return exactly:
{{
  "grade": "Poor | Below Average | Satisfactory | Good",
  "key_point_coverage": 0.0,
  "hallucination": false,
  "unsupported_claims": [],
  "missing_key_points": [],
  "abstained_correctly": false,
  "justification": "brief explanation"
}}
""",
            },
        ],
        temperature=0.0,
    )
    out = safe_parse_json(response.choices[0].message.content.strip())
    out.setdefault("grade", "ParseError")
    out.setdefault("key_point_coverage", 0.0)
    out.setdefault("hallucination", True)
    out.setdefault("unsupported_claims", [])
    out.setdefault("missing_key_points", [])
    out.setdefault("abstained_correctly", False)
    out.setdefault("justification", "")
    return out


def grade_score(g):
    return {
        "Poor": 0.0,
        "Below Average": 1/3,
        "Satisfactory": 2/3,
        "Good": 1.0,
        "ParseError": 0.0,
    }.get(g, 0.0)


def summarise_qa(rows):
    if not rows:
        return {}
    grades = [r["judge"].get("grade", "ParseError") for r in rows]
    return {
        "Good_rate": float(np.mean([g == "Good" for g in grades])),
        "Satisfactory_or_Good_rate": float(np.mean([g in {"Satisfactory", "Good"} for g in grades])),
        "Mean_grade_score": float(np.mean([grade_score(g) for g in grades])),
        "Mean_key_point_coverage": float(np.mean([float(r["judge"].get("key_point_coverage", 0) or 0) for r in rows])),
        "Hallucination_rate": float(np.mean([bool(r["judge"].get("hallucination", True)) for r in rows])),
        "Correct_abstention_rate": float(np.mean([bool(r["judge"].get("abstained_correctly", False)) for r in rows])),
        "ParseError_rate": float(np.mean([g == "ParseError" for g in grades])),
    }


def evaluate_qa(name, retriever, items, oracle=None):
    rows = []
    for item in items:
        if name == "Oracle":
            results = oracle.search_with_gold(item, top_k=FINAL_TOP_K)
        else:
            results = retriever.search(item["query"], top_k=FINAL_TOP_K)

        answer = answer_with_context(item["query"], results)
        judge = judge_answer(item, answer, results)

        rows.append({
            "query": item["query"],
            "set": item.get("_set_name"),
            "query_type": item.get("query_type"),
            "difficulty": item.get("difficulty"),
            "system": name,
            "retrieved_chunk_ids": [r.chunk_id for r in results],
            "generated_answer": answer,
            "ground_truth_answer": item.get("ground_truth_answer", ""),
            "judge": judge,
        })
    return {"scalar_metrics": summarise_qa(rows), "examples": rows}


# ============================================================
# 10. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_file", default=str(EVAL_QUERY_PATH))
    parser.add_argument("--output", default=str(RESULT_PATH))
    parser.add_argument("--judge_answers", action="store_true")
    parser.add_argument("--metric_for_significance", default="gNDCG@5")
    parser.add_argument("--dense_weight", type=float, default=0.5)
    parser.add_argument("--bm25_weight", type=float, default=0.5)
    parser.add_argument("--sweep_weights", action="store_true")
    args = parser.parse_args()

    seed_everything()

    index, chunks, bm25, build_report = load_artifacts()
    query_data = load_json(Path(args.query_file))

    valid_ids = {int(x["chunk_id"]) for x in chunks}
    chunk_by_id = {int(x["chunk_id"]): x for x in chunks}

    answerable_items = flatten_answerable_queries(query_data)
    all_items = flatten_all_queries(query_data)

    dense = DenseRetriever(index, chunks)
    sparse = BM25Retriever(bm25, chunks)
    hybrid = WeightedRRFRetriever(dense, sparse, dense_weight=args.dense_weight, bm25_weight=args.bm25_weight)
    random_ret = RandomRetriever(chunks)
    oracle = OracleRetriever(chunk_by_id)

    retrievers = {
        "Random": random_ret,
        "BM25": sparse,
        "Dense": dense,
        f"Hybrid_RRF_D{args.dense_weight:.2f}_B{args.bm25_weight:.2f}": hybrid,
    }

    results = {
        "metadata": {
            "base_dir": str(BASE_DIR),
            "query_file": str(args.query_file),
            "output": str(args.output),
            "n_chunks": len(chunks),
            "faiss_vectors": int(index.ntotal),
            "faiss_dimension": int(index.d),
            "embed_model_build": build_report.get("local_embed_model"),
            "embed_model_eval": LOCAL_EMBED_MODEL,
            "search_top_k": SEARCH_TOP_K,
            "final_top_k": FINAL_TOP_K,
            "top_k_list": TOP_K_LIST,
            "hybrid_dense_weight": args.dense_weight,
            "hybrid_bm25_weight": args.bm25_weight,
            "note": "Retrieval metrics exclude unanswerable queries. Unanswerable queries are evaluated only in QA/judge mode.",
        },
        "benchmark_validation": validate_benchmark(query_data, valid_ids),
        "leakage_diagnostics": query_gold_overlap_report(query_data, chunk_by_id),
        "retrieval": {},
    }

    debug_by_system = {}
    for name, ret in retrievers.items():
        print(f"Evaluating retrieval: {name}")
        summary, debug = evaluate_retriever_on_items(ret, answerable_items, chunk_by_id, name)
        debug_by_system[name] = debug
        results["retrieval"][name] = {
            **summary,
            "by_set": summarise_by(debug, "set"),
            "by_query_type": summarise_by(debug, "query_type"),
            "by_difficulty": summarise_by(debug, "difficulty"),
            "debug_examples": debug,
        }

    results["retrieval"]["system_comparison"] = system_comparison(
        debug_by_system,
        metric=args.metric_for_significance,
    )

    if args.sweep_weights:
        print("Sweeping weighted RRF...")
        weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        results["weighted_rrf_sweep"] = sweep_rrf_weights(dense, sparse, answerable_items, chunk_by_id, weights)

    if args.judge_answers:
        results["qa_evaluation"] = {}
        for name, ret in retrievers.items():
            print(f"Evaluating QA: {name}")
            results["qa_evaluation"][name] = evaluate_qa(name, ret, all_items)
        print("Evaluating QA: Oracle")
        results["qa_evaluation"]["Oracle"] = evaluate_qa("Oracle", hybrid, all_items, oracle=oracle)

    save_json(results, Path(args.output))

    print("\n=== Compact retrieval summary, answerable queries only ===")
    for name in retrievers:
        m = results["retrieval"][name]["chunk_level"]["mean"]
        print(
            f"{name:24s} "
            f"P@1={m.get('P@1',0):.3f} "
            f"Hit@5={m.get('Hit@5',0):.3f} "
            f"MRR={m.get('MRR',0):.3f} "
            f"gNDCG@5={m.get('gNDCG@5',0):.3f}"
        )

    if args.sweep_weights:
        print("\nBest RRF weight:")
        print(json.dumps(results["weighted_rrf_sweep"]["best"], indent=2))

    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()

