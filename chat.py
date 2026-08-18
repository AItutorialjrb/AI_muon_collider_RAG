import os
import re
import json
import pickle
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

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

FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"

LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)

SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "30"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "8"))
CONTEXT_TOP_K = int(os.getenv("CONTEXT_TOP_K", "5"))
RRF_K = int(os.getenv("RRF_K", "60"))
MAX_CHARS_PER_CHUNK = int(os.getenv("MAX_CHARS_PER_CHUNK", "2500"))

os.environ["HF_HOME"] = str(BASE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "hf_cache" / "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(BASE_DIR / "hf_cache" / "sentence_transformers")

CLIENT = None
EMBED_MODEL = None


# ============================================================
# 1. Data structures
# ============================================================

@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    title: str
    text: str
    score: float
    retrieval_channel: str = "unknown"


# ============================================================
# 2. Basic utilities
# ============================================================

def get_client() -> OpenAI:
    global CLIENT
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to your .env file.")
    if CLIENT is None:
        CLIENT = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    return CLIENT


def get_local_model() -> SentenceTransformer:
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize_for_bm25(text: str) -> List[str]:
    text = text.lower()
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text)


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
    for candidate in [raw, strip_json_fence(raw), extract_json_object(raw)]:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return {
        "grounded": False,
        "hallucination_risk": "high",
        "unsupported_claims": ["Could not parse judge output."],
        "missing_evidence": [],
        "confidence_adjustment": "down",
        "justification": raw.strip(),
    }


# ============================================================
# 3. Load artifacts and validate consistency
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


def validate_artifacts(index, chunks: List[Dict[str, Any]], bm25, build_report: Dict[str, Any]):
    errors = []

    if index.ntotal != len(chunks):
        errors.append(f"FAISS index has {index.ntotal} vectors, but chunks.json has {len(chunks)} chunks.")

    build_model = build_report.get("local_embed_model")
    if build_model and build_model != LOCAL_EMBED_MODEL:
        errors.append(
            f"Embedding model mismatch: build used {build_model!r}, chat uses {LOCAL_EMBED_MODEL!r}. "
            "Dense retrieval is invalid unless they match."
        )

    try:
        if len(bm25.doc_freqs) != len(chunks):
            errors.append(f"BM25 has {len(bm25.doc_freqs)} docs, but chunks.json has {len(chunks)} chunks.")
    except Exception:
        pass

    if errors:
        raise RuntimeError("Artifact validation failed:\n" + "\n".join(f"- {e}" for e in errors))


# ============================================================
# 4. Retrievers
# ============================================================

class DenseRetriever:
    def __init__(self, index, chunks: List[Dict[str, Any]]):
        self.index = index
        self.chunks = chunks

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        q_emb = get_query_embedding(query)
        scores, indices = self.index.search(q_emb, top_k)
        out = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            rec = self.chunks[int(idx)]
            out.append(RetrievedChunk(
                chunk_id=int(rec["chunk_id"]),
                source=rec["source"],
                title=rec.get("title", ""),
                text=rec["text"],
                score=float(score),
                retrieval_channel="dense",
            ))
        return out


class BM25Retriever:
    def __init__(self, bm25, chunks: List[Dict[str, Any]]):
        self.bm25 = bm25
        self.chunks = chunks

    def search(self, query: str, top_k: int = SEARCH_TOP_K) -> List[RetrievedChunk]:
        q_tokens = tokenize_for_bm25(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked = np.argsort(scores)[::-1][:top_k]
        out = []
        for idx in ranked:
            rec = self.chunks[int(idx)]
            out.append(RetrievedChunk(
                chunk_id=int(rec["chunk_id"]),
                source=rec["source"],
                title=rec.get("title", ""),
                text=rec["text"],
                score=float(scores[idx]),
                retrieval_channel="bm25",
            ))
        return out


class HybridRRFRetriever:
    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, rrf_k: int = RRF_K):
        self.dense = dense
        self.bm25 = bm25
        self.rrf_k = rrf_k

    def search(self, query: str, top_k: int = FINAL_TOP_K) -> List[RetrievedChunk]:
        dense_results = self.dense.search(query, top_k=SEARCH_TOP_K)
        bm25_results = self.bm25.search(query, top_k=SEARCH_TOP_K)
        merged: Dict[int, Dict[str, Any]] = {}

        def add(results: List[RetrievedChunk], channel: str):
            for rank, item in enumerate(results, start=1):
                if item.chunk_id not in merged:
                    merged[item.chunk_id] = {
                        "score": 0.0,
                        "chunk": item,
                        "dense_rank": None,
                        "bm25_rank": None,
                        "channels": set(),
                    }
                merged[item.chunk_id]["score"] += 1.0 / (self.rrf_k + rank)
                merged[item.chunk_id][f"{channel}_rank"] = rank
                merged[item.chunk_id]["channels"].add(channel)

        add(dense_results, "dense")
        add(bm25_results, "bm25")
        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

        out = []
        for r in ranked[:top_k]:
            chunk = r["chunk"]
            out.append(RetrievedChunk(
                chunk_id=chunk.chunk_id,
                source=chunk.source,
                title=chunk.title,
                text=chunk.text,
                score=float(r["score"]),
                retrieval_channel="+".join(sorted(r["channels"])),
            ))
        return out


# ============================================================
# 5. Context, confidence, answer generation
# ============================================================

def build_context(results: List[RetrievedChunk], max_chunks: int = CONTEXT_TOP_K) -> str:
    blocks = []
    for i, r in enumerate(results[:max_chunks], start=1):
        text = r.text[:MAX_CHARS_PER_CHUNK]
        blocks.append(
            f"[Evidence {i}]\n"
            f"Chunk ID: {r.chunk_id}\n"
            f"Title: {r.title}\n"
            f"Source: {r.source}\n"
            f"Retrieval channel: {r.retrieval_channel}\n"
            f"Retrieval score: {r.score:.6f}\n"
            f"Text:\n{text}\n"
        )
    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)


def compute_retrieval_confidence(results: List[RetrievedChunk]) -> Dict[str, Any]:
    if not results:
        return {
            "label": "low",
            "score": 0.0,
            "reason": "No retrieved evidence.",
        }

    top = results[0].score
    scores = np.array([r.score for r in results], dtype=float)
    unique_sources = len(set(r.source for r in results[:CONTEXT_TOP_K]))
    dual_channel_hits = sum(1 for r in results[:CONTEXT_TOP_K] if "+" in r.retrieval_channel)

    # RRF scores are small, dense cosine scores are not directly comparable to BM25.
    # This confidence is intentionally heuristic and should be reported as a support signal, not truth.
    if top <= 0:
        label = "low"
        base_score = 0.1
    else:
        spread = float(scores[0] - scores[min(len(scores) - 1, CONTEXT_TOP_K - 1)]) if len(scores) > 1 else float(scores[0])
        channel_bonus = min(0.25, 0.08 * dual_channel_hits)
        source_bonus = min(0.15, 0.03 * unique_sources)
        base_score = min(1.0, 0.45 + channel_bonus + source_bonus + min(0.25, 10.0 * max(spread, 0.0)))
        if base_score >= 0.75:
            label = "high"
        elif base_score >= 0.50:
            label = "medium"
        else:
            label = "low"

    return {
        "label": label,
        "score": float(base_score),
        "top_score": float(top),
        "unique_sources_in_context": unique_sources,
        "dual_channel_hits_in_context": dual_channel_hits,
        "reason": "Heuristic based on retrieval rank support, source diversity, and Dense/BM25 agreement.",
    }


def generate_answer(query: str, context: str) -> str:
    client = get_client()
    system_prompt = (
        "You are a careful scientific RAG assistant for muon-collider literature. "
        "Answer only using the provided evidence. "
        "If the evidence is insufficient, say so explicitly. "
        "Do not invent numbers, names, paper titles, detector parameters, or unsupported claims. "
        "When possible, refer to evidence by Chunk ID."
    )
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Evidence:\n{context}\n\n"
        "Write a concise answer. Use only the evidence above."
    )
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    return response.choices[0].message.content.strip()


# ============================================================
# 6. Grounding / hallucination judge
# ============================================================

def judge_grounding(query: str, answer: str, context: str) -> Dict[str, Any]:
    client = get_client()
    system_prompt = (
        "You are a strict grounding evaluator for a scientific RAG system. "
        "You must judge whether the answer is fully supported by the provided evidence. "
        "Return JSON only. Do not include markdown."
    )
    user_prompt = f"""
Question:
{query}

Answer:
{answer}

Evidence:
{context}

Evaluate grounding using these rules:
- grounded=true only if all substantive claims in the answer are supported by the evidence.
- If the answer says the evidence is insufficient and that is true, grounded=true.
- hallucination_risk must be one of: low, medium, high.
- unsupported_claims should list any claims that are not supported by the evidence.
- missing_evidence should list evidence needed to answer better, if any.
- confidence_adjustment must be one of: up, unchanged, down.

Return exactly this JSON schema:
{{
  "grounded": true,
  "hallucination_risk": "low | medium | high",
  "unsupported_claims": [],
  "missing_evidence": [],
  "confidence_adjustment": "up | unchanged | down",
  "justification": "brief explanation"
}}
"""
    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
    )
    judged = safe_parse_json(response.choices[0].message.content.strip())
    judged.setdefault("grounded", False)
    judged.setdefault("hallucination_risk", "high")
    judged.setdefault("unsupported_claims", [])
    judged.setdefault("missing_evidence", [])
    judged.setdefault("confidence_adjustment", "down")
    judged.setdefault("justification", "")
    return judged


def combine_confidence(retrieval_conf: Dict[str, Any], judge: Dict[str, Any]) -> Dict[str, Any]:
    score = float(retrieval_conf.get("score", 0.0))

    if judge.get("confidence_adjustment") == "up":
        score += 0.10
    elif judge.get("confidence_adjustment") == "down":
        score -= 0.25

    if not judge.get("grounded", False):
        score -= 0.25

    risk = judge.get("hallucination_risk", "high")
    if risk == "medium":
        score -= 0.10
    elif risk == "high":
        score -= 0.25

    score = max(0.0, min(1.0, score))

    if score >= 0.75:
        label = "high"
    elif score >= 0.50:
        label = "medium"
    else:
        label = "low"

    return {
        "label": label,
        "score": float(score),
        "retrieval_confidence": retrieval_conf,
        "grounding_adjustment": judge.get("confidence_adjustment", "down"),
        "reason": "Combined retrieval support with LLM grounding judgement.",
    }


# ============================================================
# 7. Main chat pipeline
# ============================================================

class ChatRAG:
    def __init__(self):
        index, chunks, bm25, build_report = load_artifacts()
        self.chunks = chunks
        self.dense = DenseRetriever(index, chunks)
        self.bm25 = BM25Retriever(bm25, chunks)
        self.hybrid = HybridRRFRetriever(self.dense, self.bm25)
        self.build_report = build_report

    def retrieve(self, query: str, mode: str = "hybrid") -> List[RetrievedChunk]:
        if mode == "dense":
            return self.dense.search(query, top_k=FINAL_TOP_K)
        if mode == "bm25":
            return self.bm25.search(query, top_k=FINAL_TOP_K)
        if mode == "hybrid":
            return self.hybrid.search(query, top_k=FINAL_TOP_K)
        raise ValueError("mode must be one of: dense, bm25, hybrid")

    def ask(self, query: str, mode: str = "hybrid", run_judge: bool = True) -> Dict[str, Any]:
        results = self.retrieve(query, mode=mode)
        context = build_context(results)
        retrieval_conf = compute_retrieval_confidence(results)
        answer = generate_answer(query, context)

        if run_judge:
            judge = judge_grounding(query, answer, context)
        else:
            judge = {
                "grounded": None,
                "hallucination_risk": "unknown",
                "unsupported_claims": [],
                "missing_evidence": [],
                "confidence_adjustment": "unchanged",
                "justification": "Judge disabled.",
            }

        final_conf = combine_confidence(retrieval_conf, judge) if run_judge else retrieval_conf

        return {
            "query": query,
            "mode": mode,
            "answer": answer,
            "final_confidence": final_conf,
            "grounding_judge": judge,
            "evidence": [
                {
                    "rank": i + 1,
                    "chunk_id": r.chunk_id,
                    "title": r.title,
                    "source": r.source,
                    "score": r.score,
                    "retrieval_channel": r.retrieval_channel,
                    "preview": r.text[:500].replace("\n", " "),
                }
                for i, r in enumerate(results[:CONTEXT_TOP_K])
            ],
        }


def print_response(obj: Dict[str, Any], show_evidence: bool = True):
    print("\n" + "=" * 90)
    print("ANSWER")
    print("=" * 90)
    print(obj["answer"])

    conf = obj["final_confidence"]
    judge = obj["grounding_judge"]
    print("\n" + "=" * 90)
    print("RELIABILITY")
    print("=" * 90)
    print(f"Confidence: {conf.get('label')} ({conf.get('score', 0):.2f})")
    print(f"Grounded: {judge.get('grounded')}")
    print(f"Hallucination risk: {judge.get('hallucination_risk')}")
    if judge.get("unsupported_claims"):
        print("Unsupported claims:")
        for x in judge["unsupported_claims"]:
            print(f"  - {x}")
    if judge.get("missing_evidence"):
        print("Missing evidence:")
        for x in judge["missing_evidence"]:
            print(f"  - {x}")
    print(f"Judge note: {judge.get('justification', '')}")

    if show_evidence:
        print("\n" + "=" * 90)
        print("EVIDENCE")
        print("=" * 90)
        for ev in obj["evidence"]:
            print(f"[{ev['rank']}] Chunk {ev['chunk_id']} | {ev['retrieval_channel']} | score={ev['score']:.6f}")
            print(f"    Title: {ev['title']}")
            print(f"    Source: {ev['source']}")
            print(f"    Preview: {ev['preview'][:350]}...")
            print()


# ============================================================
# 8. CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", type=str, default=None, help="Ask one question and exit.")
    parser.add_argument("--mode", type=str, default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--no_judge", action="store_true", help="Disable grounding judge.")
    parser.add_argument("--hide_evidence", action="store_true", help="Do not print evidence previews.")
    args = parser.parse_args()

    rag = ChatRAG()

    if args.query:
        obj = rag.ask(args.query, mode=args.mode, run_judge=not args.no_judge)
        print_response(obj, show_evidence=not args.hide_evidence)
        return

    print("Interactive RAG chat. Type 'exit' or 'quit' to stop.")
    print(f"Mode: {args.mode}; Judge: {not args.no_judge}")
    while True:
        try:
            query = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue
        obj = rag.ask(query, mode=args.mode, run_judge=not args.no_judge)
        print_response(obj, show_evidence=not args.hide_evidence)


if __name__ == "__main__":
    main()

