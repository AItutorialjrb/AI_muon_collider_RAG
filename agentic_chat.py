#!/usr/bin/env python3
"""
Agentic RAG chat for RAG_muon_collider.
Reuses build_rag.py artifacts: FAISS, chunks.json and BM25.
"""

import os, re, json, time, pickle, argparse
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(os.getenv("RAG_BASE_DIR", "/eos/home-r/rjiang/RAG_muon_collider"))
load_dotenv(dotenv_path=BASE_DIR / ".env")
INDEX_DIR = BASE_DIR / "data" / "index"
FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"

LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)

SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "50"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "10"))
CONTEXT_TOP_K = int(os.getenv("CONTEXT_TOP_K", "6"))
MAX_CHARS_PER_CHUNK = int(os.getenv("MAX_CHARS_PER_CHUNK", "2600"))
RRF_K = int(os.getenv("RRF_K", "60"))
DEFAULT_DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.9"))
DEFAULT_BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.1"))

os.environ["HF_HOME"] = str(BASE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "hf_cache" / "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(BASE_DIR / "hf_cache" / "sentence_transformers")

CLIENT = None
EMBED_MODEL = None

@dataclass
class RetrievedChunk:
    chunk_id: int
    source: str
    title: str
    text: str
    score: float
    channel: str = "unknown"

@dataclass
class Plan:
    query: str
    query_type: str
    domain_tags: List[str]
    subqueries: List[str]
    dense_weight: float
    bm25_weight: float
    search_top_k: int
    final_top_k: int
    context_top_k: int
    requires_synthesis: bool
    should_abstain_if_weak: bool

def get_client() -> OpenAI:
    global CLIENT
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is missing. Add it to .env")
    if CLIENT is None:
        CLIENT = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
    return CLIENT

def call_chat_with_retry(model, messages, temperature=0.0, max_retries=5):
    client = get_client()
    last = None
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(model=model, messages=messages, temperature=temperature)
        except Exception as e:
            last = e
            wait = min(30, 2 ** attempt)
            print(f"[WARN] LLM call failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"LLM call failed after {max_retries} retries: {last}")

def get_local_model():
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def tokenize(text):
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text.lower())

def query_embedding(query):
    return get_local_model().encode([query], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")

def strip_json_fence(text):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()

def extract_json_object(text):
    text = strip_json_fence(text)
    s, e = text.find("{"), text.rfind("}")
    return text[s:e+1] if s != -1 and e != -1 and e > s else None

def safe_parse_json(raw):
    for cand in [raw, strip_json_fence(raw), extract_json_object(raw)]:
        if not cand:
            continue
        try:
            return json.loads(cand)
        except Exception:
            pass
    return {"grounded": False, "hallucination_risk": "high", "unsupported_claims": ["Could not parse judge output."], "missing_evidence": [], "confidence_adjustment": "down", "justification": raw.strip()}

def load_artifacts():
    for p in [FAISS_INDEX_PATH, CHUNKS_PATH, BM25_PATH]:
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact: {p}")
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    chunks = load_json(CHUNKS_PATH)
    with open(BM25_PATH, "rb") as f:
        bm25 = pickle.load(f)["bm25"]
    report = load_json(BUILD_REPORT_PATH) if BUILD_REPORT_PATH.exists() else {}
    if index.ntotal != len(chunks):
        raise RuntimeError(f"FAISS vectors={index.ntotal}, chunks={len(chunks)}")
    if report.get("local_embed_model") and report["local_embed_model"] != LOCAL_EMBED_MODEL:
        raise RuntimeError(f"Embedding mismatch: build={report['local_embed_model']}, chat={LOCAL_EMBED_MODEL}")
    return index, chunks, bm25, report

class DenseRetriever:
    def __init__(self, index, chunks):
        self.index, self.chunks = index, chunks
    def search(self, query, top_k=SEARCH_TOP_K):
        scores, idxs = self.index.search(query_embedding(query), top_k)
        out = []
        for s, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(self.chunks):
                r = self.chunks[int(idx)]
                out.append(RetrievedChunk(int(r["chunk_id"]), r["source"], r.get("title", ""), r["text"], float(s), "dense"))
        return out

class BM25Retriever:
    def __init__(self, bm25, chunks):
        self.bm25, self.chunks = bm25, chunks
    def search(self, query, top_k=SEARCH_TOP_K):
        scores = self.bm25.get_scores(tokenize(query))
        idxs = np.argsort(scores)[::-1][:top_k]
        out = []
        for idx in idxs:
            r = self.chunks[int(idx)]
            out.append(RetrievedChunk(int(r["chunk_id"]), r["source"], r.get("title", ""), r["text"], float(scores[idx]), "bm25"))
        return out

class WeightedRRFRetriever:
    def __init__(self, dense, bm25, rrf_k=RRF_K):
        self.dense, self.bm25, self.rrf_k = dense, bm25, rrf_k
    def search(self, query, top_k=FINAL_TOP_K, dense_weight=DEFAULT_DENSE_WEIGHT, bm25_weight=DEFAULT_BM25_WEIGHT, search_top_k=SEARCH_TOP_K):
        merged = {}
        def add(results, channel, weight):
            for rank, item in enumerate(results, 1):
                row = merged.setdefault(item.chunk_id, {"score": 0.0, "chunk": item, "channels": set()})
                row["score"] += weight / (self.rrf_k + rank)
                row["channels"].add(channel)
        add(self.dense.search(query, search_top_k), "dense", dense_weight)
        add(self.bm25.search(query, search_top_k), "bm25", bm25_weight)
        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        out = []
        for row in ranked[:top_k]:
            c = row["chunk"]
            out.append(RetrievedChunk(c.chunk_id, c.source, c.title, c.text, float(row["score"]), "+".join(sorted(row["channels"]))))
        return out

DOMAIN_KEYWORDS = {
    "higgs": ["higgs", "scalar", "s-channel", "coupling"],
    "multiboson": ["multiboson", "multi-boson", "triboson", "tri-boson", "diboson", "zzz", "www", "wwz", "multi-z"],
    "vbs": ["vbs", "vector boson scattering", "vector-boson scattering", "vector boson fusion", "vbf"],
    "aqgc": ["aqgc", "anomalous quartic", "quartic gauge", "atgc", "triple gauge"],
    "detector": ["detector", "bib", "beam-induced", "background", "timing", "granularity", "mdi", "shielding", "nozzle", "calorimetry", "tracking"],
    "machine": ["power", "luminosity", "compact", "sustainable", "energy frontier", "machine", "accelerator"],
    "benchmark": ["benchmark", "retrieval", "rag", "graphrag", "agentic", "source-level", "chunk-level"],
}

def detect_domain_tags(query):
    q = query.lower()
    tags = [tag for tag, words in DOMAIN_KEYWORDS.items() if any(w in q for w in words)]
    return tags or ["general"]

def classify_query_type(query, tags):
    q = query.lower()
    if any(w in q for w in ["why", "how", "explain", "connect", "compare", "complement", "influence", "affect", "role"]):
        return "reasoning" if len(tags) >= 2 or any(w in q for w in ["together", "connect", "complement", "influence", "affect"]) else "broad_synthesis"
    if any(w in q for w in ["what", "which", "when", "where", "exact", "specific", "cross section"]):
        return "precise_fact"
    return "broad_synthesis"

def expand_subqueries(query, tags, qtype):
    out = [query]
    if "multiboson" in tags:
        out += ["multi-boson production at a muon collider", "ZZZ WWW WWZ triboson muon collider", "multi-Z boson production anomalous gauge couplings muon collider"]
    if "vbs" in tags:
        out += ["vector boson scattering at a muon collider", "vector boson fusion high energy muon collider", "VBS anomalous quartic gauge couplings muon collider"]
    if "aqgc" in tags:
        out += ["anomalous quartic gauge couplings muon collider", "aQGC EFT dimension-8 operators muon collider"]
    if "higgs" in tags:
        out += ["Higgs precision measurements at a muon collider", "s-channel Higgs production muon collider", "Higgs physics clean lepton collider environment"]
    if "detector" in tags:
        out += ["beam-induced background muon collider detector", "timing cuts asynchronous background muon collider", "machine detector interface shielding nozzles muon collider"]
    if "machine" in tags:
        out += ["muon collider power per luminosity", "muon collider compact footprint sustainability", "energy frontier shortest distances highest energies muon collider"]
    if qtype == "reasoning":
        out += [query + " physics motivation", query + " detector challenge", query + " experimental limitation"]
    seen, final = set(), []
    for s in out:
        k = s.lower().strip()
        if k not in seen:
            seen.add(k); final.append(s)
    return final[:10]

def build_plan(query):
    tags = detect_domain_tags(query)
    qtype = classify_query_type(query, tags)
    dw, bw, stk, ftk, ctk = DEFAULT_DENSE_WEIGHT, DEFAULT_BM25_WEIGHT, SEARCH_TOP_K, FINAL_TOP_K, CONTEXT_TOP_K
    if qtype == "precise_fact":
        dw, bw, stk, ftk, ctk = 0.65, 0.35, 40, 8, 5
    elif qtype == "reasoning":
        dw, bw, stk, ftk, ctk = 0.90, 0.10, 60, 14, 7
    elif qtype == "broad_synthesis":
        dw, bw, stk, ftk, ctk = 0.85, 0.15, 50, 12, 6
    if any(t in tags for t in ["multiboson", "vbs", "aqgc", "detector"]):
        bw = max(bw, 0.20); dw = 1.0 - bw
    return Plan(query, qtype, tags, expand_subqueries(query, tags, qtype), dw, bw, stk, ftk, ctk, qtype in {"broad_synthesis", "reasoning"}, True)

def merge_subquery_results(runs, top_k):
    merged = {}
    for subq, results in runs:
        for rank, item in enumerate(results, 1):
            row = merged.setdefault(item.chunk_id, {"score": 0.0, "chunk": item, "subqueries": set(), "channels": set()})
            row["score"] += 1.0 / (RRF_K + rank)
            row["subqueries"].add(subq)
            for c in item.channel.split("+"):
                row["channels"].add(c)
    ranked = sorted(merged.values(), key=lambda x: (x["score"], len(x["subqueries"])), reverse=True)
    out = []
    for row in ranked[:top_k]:
        c = row["chunk"]
        out.append(RetrievedChunk(c.chunk_id, c.source, c.title, c.text, float(row["score"]), "agentic:" + "+".join(sorted(row["channels"]))))
    return out

def lexical_overlap_score(query, text):
    q, t = set(tokenize(query)), set(tokenize(text[:4000]))
    return len(q & t) / len(q) if q else 0.0

def select_evidence(query, candidates, top_k):
    if not candidates: return []
    scores = np.array([c.score for c in candidates], dtype=float)
    norm = (scores - scores.min()) / (scores.max() - scores.min()) if scores.max() > scores.min() else np.ones_like(scores) * 0.5
    rows = []
    for i, c in enumerate(candidates):
        rows.append((0.75 * float(norm[i]) + 0.20 * lexical_overlap_score(query, c.text), c))
    rows.sort(key=lambda x: x[0], reverse=True)
    selected, source_counts = [], {}
    for _, c in rows:
        cnt = source_counts.get(c.source, 0)
        if cnt >= 3 and len(selected) >= max(3, top_k // 2):
            continue
        selected.append(c); source_counts[c.source] = cnt + 1
        if len(selected) >= top_k: break
    return selected

def build_context(results, max_chunks, max_chars=MAX_CHARS_PER_CHUNK):
    blocks = []
    for i, r in enumerate(results[:max_chunks], 1):
        blocks.append(f"[Evidence {i}]\nChunk ID: {r.chunk_id}\nTitle: {r.title}\nSource: {r.source}\nRetrieval channel: {r.channel}\nRetrieval score: {r.score:.6f}\nText:\n{r.text[:max_chars]}\n")
    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)

def retrieval_confidence(results):
    if not results: return {"label": "low", "score": 0.0, "reason": "No evidence retrieved."}
    unique_sources = len(set(r.source for r in results))
    agentic_hits = sum(1 for r in results if r.channel.startswith("agentic"))
    scores = np.array([r.score for r in results], dtype=float)
    score = min(1.0, 0.35 + min(0.25, 0.04 * unique_sources) + min(0.20, 0.03 * agentic_hits) + min(0.20, max(0, float(scores[0] - scores[-1])) * 8 if len(scores) > 1 else 0))
    return {"label": "high" if score >= 0.75 else "medium" if score >= 0.50 else "low", "score": float(score), "unique_sources": unique_sources}

def generate_answer(query, plan, evidence):
    context = build_context(evidence, plan.context_top_k)
    system = "You are a careful scientific assistant for HEP literature. Answer only using the evidence. If insufficient, say so. Do not invent numbers, cross sections, detector requirements, paper titles, or claims."
    user = f"Original question:\n{query}\n\nAgentic plan:\nquery_type={plan.query_type}\ndomain_tags={plan.domain_tags}\nsubqueries={json.dumps(plan.subqueries, ensure_ascii=False)}\n\nEvidence:\n{context}\n\nWrite a concise, grounded answer."
    response = call_chat_with_retry(CHAT_MODEL, [{"role": "system", "content": system}, {"role": "user", "content": user}], 0.0)
    return response.choices[0].message.content.strip()

def judge_grounding(query, answer, evidence):
    context = build_context(evidence, min(len(evidence), CONTEXT_TOP_K))
    user = f"""Question:\n{query}\n\nAnswer:\n{answer}\n\nEvidence:\n{context}\n\nReturn JSON only with: grounded(bool), hallucination_risk(low/medium/high), unsupported_claims(list), missing_evidence(list), confidence_adjustment(up/unchanged/down), justification(str)."""
    response = call_chat_with_retry(JUDGE_MODEL, [{"role": "system", "content": "You are a strict grounding evaluator. Return valid JSON only."}, {"role": "user", "content": user}], 0.0)
    obj = safe_parse_json(response.choices[0].message.content.strip())
    obj.setdefault("grounded", False); obj.setdefault("hallucination_risk", "high"); obj.setdefault("unsupported_claims", []); obj.setdefault("missing_evidence", []); obj.setdefault("confidence_adjustment", "down"); obj.setdefault("justification", "")
    return obj

def combine_confidence(rc, judge):
    score = float(rc.get("score", 0.0))
    if judge:
        if judge.get("confidence_adjustment") == "up": score += 0.10
        elif judge.get("confidence_adjustment") == "down": score -= 0.20
        if not judge.get("grounded", False): score -= 0.20
        if judge.get("hallucination_risk") == "medium": score -= 0.10
        elif judge.get("hallucination_risk") == "high": score -= 0.20
    score = max(0.0, min(1.0, score))
    return {"label": "high" if score >= 0.75 else "medium" if score >= 0.50 else "low", "score": float(score), "retrieval_confidence": rc}

class AgenticRAG:
    def __init__(self):
        index, chunks, bm25, report = load_artifacts()
        self.chunks = chunks
        self.dense = DenseRetriever(index, chunks)
        self.bm25 = BM25Retriever(bm25, chunks)
        self.hybrid = WeightedRRFRetriever(self.dense, self.bm25)
    def retrieve_vanilla(self, query):
        return self.hybrid.search(query, FINAL_TOP_K, DEFAULT_DENSE_WEIGHT, DEFAULT_BM25_WEIGHT, SEARCH_TOP_K)
    def retrieve_agentic(self, query):
        plan = build_plan(query)
        runs = []
        for sq in plan.subqueries:
            res = self.hybrid.search(sq, plan.final_top_k, plan.dense_weight, plan.bm25_weight, plan.search_top_k)
            runs.append((sq, res))
        merged = merge_subquery_results(runs, max(plan.final_top_k * 2, 20))
        selected = select_evidence(query, merged, plan.final_top_k)
        trace = [{"subquery": sq, "top_chunks": [{"rank": i+1, "chunk_id": r.chunk_id, "source": r.source, "score": r.score, "channel": r.channel} for i, r in enumerate(res[:5])]} for sq, res in runs]
        return plan, selected, trace
    def ask(self, query, mode="agentic", run_judge=True):
        if mode == "vanilla":
            plan = build_plan(query); evidence = self.retrieve_vanilla(query); trace = []
        elif mode == "agentic":
            plan, evidence, trace = self.retrieve_agentic(query)
        else:
            raise ValueError("mode must be vanilla or agentic")
        answer = generate_answer(query, plan, evidence)
        rc = retrieval_confidence(evidence)
        judge = judge_grounding(query, answer, evidence) if run_judge else None
        return {"query": query, "mode": mode, "plan": asdict(plan), "answer": answer, "final_confidence": combine_confidence(rc, judge), "grounding_judge": judge, "evidence": [{"rank": i+1, "chunk_id": r.chunk_id, "title": r.title, "source": r.source, "score": r.score, "channel": r.channel, "preview": r.text[:500].replace("\n", " ")} for i, r in enumerate(evidence[:plan.context_top_k])], "trace": trace}

def print_response(obj, show_trace=False):
    print("\n" + "="*90 + "\nPLAN\n" + "="*90)
    p = obj["plan"]
    print(f"Query type: {p['query_type']}")
    print(f"Domain tags: {', '.join(p['domain_tags'])}")
    print(f"Dense/BM25 weight: {p['dense_weight']:.2f}/{p['bm25_weight']:.2f}")
    print("Subqueries:")
    for q in p["subqueries"]: print(f"  - {q}")
    print("\n" + "="*90 + "\nANSWER\n" + "="*90)
    print(obj["answer"])
    print("\n" + "="*90 + "\nRELIABILITY\n" + "="*90)
    c = obj["final_confidence"]; print(f"Confidence: {c['label']} ({c['score']:.2f})")
    j = obj.get("grounding_judge")
    if j:
        print(f"Grounded: {j.get('grounded')}")
        print(f"Hallucination risk: {j.get('hallucination_risk')}")
        print(f"Judge note: {j.get('justification', '')}")
    else: print("Judge: disabled")
    print("\n" + "="*90 + "\nEVIDENCE\n" + "="*90)
    for ev in obj["evidence"]:
        print(f"[{ev['rank']}] Chunk {ev['chunk_id']} | {ev['channel']} | score={ev['score']:.6f}")
        print(f"    Title: {ev['title']}")
        print(f"    Source: {ev['source']}")
        print(f"    Preview: {ev['preview'][:360]}...\n")
    if show_trace:
        print("\n" + "="*90 + "\nAGENT TRACE\n" + "="*90)
        for row in obj["trace"]:
            print(f"Subquery: {row['subquery']}")
            for c in row["top_chunks"]:
                print(f"  rank {c['rank']}: chunk {c['chunk_id']} | {c['channel']} | {c['score']:.6f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None)
    parser.add_argument("--mode", choices=["vanilla", "agentic"], default="agentic")
    parser.add_argument("--no_judge", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    rag = AgenticRAG()
    if args.query:
        print_response(rag.ask(args.query, args.mode, not args.no_judge), args.trace)
        return
    print("Interactive Agentic RAG chat. Type 'exit' or 'quit' to stop.")
    print(f"Mode: {args.mode}; Judge: {not args.no_judge}")
    while True:
        try: q = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt): print("\nExiting."); break
        if q.lower() in {"exit", "quit"}: break
        if q: print_response(rag.ask(q, args.mode, not args.no_judge), args.trace)

if __name__ == "__main__":
    main()
