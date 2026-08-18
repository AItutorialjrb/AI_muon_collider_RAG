#!/usr/bin/env python3
"""
evaluate_agentic_v3.py

Robust evaluation for HEP / muon-collider RAG.

v3 idea: Hybrid-protected Agentic RAG.
Hybrid top ranks are preserved. Agentic subqueries only add expansion candidates.
Optional reranking then selects the final tail evidence.
"""

import os, re, json, math, time, pickle, random, hashlib, argparse
from pathlib import Path
from typing import List, Dict
import numpy as np
import faiss
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import urllib.request, urllib.error
try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None

BASE_DIR = Path(os.getenv("RAG_BASE_DIR", "/eos/home-r/rjiang/RAG_muon_collider"))
load_dotenv(BASE_DIR / ".env")
INDEX_DIR = BASE_DIR / "data" / "index"
EVAL_DIR = BASE_DIR / "data" / "eval"
FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"
LOCAL_EMBED_MODEL = os.getenv("LOCAL_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CHAT_MODEL)
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "50"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "10"))
RRF_K = int(os.getenv("RRF_K", "60"))
BOOTSTRAP_N = 1000
RANDOM_SEED = 42
CACHE_DIR = EVAL_DIR / "llm_cache_v3"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(BASE_DIR / "hf_cache")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE_DIR / "hf_cache" / "hub")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(BASE_DIR / "hf_cache" / "sentence_transformers")
CLIENT = None
EMBED_MODEL = None
RERANKER = None

def to_float_safe(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return default
def load_json(path):
    with open(path, "r", encoding="utf-8") as f: return json.load(f)
def save_json(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=2)
    tmp.replace(path)
def tokenize(text): return re.findall(r"[a-zA-Z0-9_+\-\.]+", text.lower())
def get_client():
    if not OPENROUTER_API_KEY:
        return None
    return True

def cache_key(model, messages, temperature):
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def call_chat_cached(model, messages, temperature=0.0, max_retries=5, use_cache=True):
    key = cache_key(model, messages, temperature)
    cpath = CACHE_DIR / f"{key}.json"
    if use_cache and cpath.exists():
        try:
            obj = load_json(cpath)
            if obj.get("content"):
                return obj["content"]
        except Exception:
            pass

    if get_client() is None:
        raise RuntimeError("OPENROUTER_API_KEY missing. Run retrieval-only or set API key.")

    url = OPENROUTER_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            content = obj["choices"][0]["message"]["content"]
            if content is None or not str(content).strip():
                raise RuntimeError("LLM returned empty content")
            content = content.strip()
            if use_cache:
                save_json({"content": content}, cpath)
            return content
        except Exception as e:
            last_error = e
            wait = min(60, 2 ** attempt)
            print(f"[WARN] LLM call failed: {e}. Retry in {wait}s")
            time.sleep(wait)

    fallback = f"[ERROR] LLM call failed after retries: {last_error}"
    if use_cache:
        save_json({"content": fallback}, cpath)
    return fallback

def get_embed_model():
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL

def embed_query(q):
    return get_embed_model().encode([q], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype("float32")

def get_reranker():
    global RERANKER
    if CrossEncoder is None: return None
    if RERANKER is None:
        try:
            print(f"Loading reranker: {RERANKER_MODEL}")
            RERANKER = CrossEncoder(RERANKER_MODEL)
        except Exception as e:
            print(f"[WARN] Could not load reranker: {e}")
            RERANKER = False
    return None if RERANKER is False else RERANKER

def load_artifacts():
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    chunks = load_json(CHUNKS_PATH)
    with open(BM25_PATH, "rb") as f: bm25 = pickle.load(f)["bm25"]
    build = load_json(BUILD_REPORT_PATH) if BUILD_REPORT_PATH.exists() else {}
    errors = []
    if index.ntotal != len(chunks): errors.append(f"FAISS vectors={index.ntotal}, chunks={len(chunks)}")
    try:
        if len(bm25.doc_freqs) != len(chunks): errors.append(f"BM25 docs={len(bm25.doc_freqs)}, chunks={len(chunks)}")
    except Exception: pass
    if build.get("local_embed_model") and build["local_embed_model"] != LOCAL_EMBED_MODEL:
        errors.append(f"Embedding mismatch: build={build['local_embed_model']}, current={LOCAL_EMBED_MODEL}")
    if errors: raise RuntimeError("Artifact validation failed:\n" + "\n".join(errors))
    return index, chunks, bm25, build

def get_relevance(item):
    if isinstance(item.get("relevance"), dict):
        return {int(k): int(v) for k, v in item["relevance"].items() if int(v) > 0}
    return {int(x): 3 for x in item.get("relevant_chunk_ids", [])}
def is_unanswerable(item):
    return item.get("query_type") == "unanswerable" or item.get("unanswerable") is True or len(get_relevance(item)) == 0
def flatten(qdata):
    rows = []
    for set_name, arr in qdata.items():
        for item in arr:
            x = dict(item); x["_set_name"] = set_name; rows.append(x)
    return rows

def validate_benchmark(qdata, valid_ids):
    out = {"sets": {}, "warnings": []}
    for set_name, arr in qdata.items():
        invalid, missing_truth, n_un = [], [], 0
        for i, item in enumerate(arr):
            rel = get_relevance(item)
            bad = [cid for cid in rel if cid not in valid_ids]
            if bad: invalid.append({"index": i, "bad_chunk_ids": bad})
            if is_unanswerable(item): n_un += 1
            elif not (item.get("ground_truth_answer") or item.get("answer")): missing_truth.append(i)
        out["sets"][set_name] = {"n_queries": len(arr), "n_answerable": len(arr)-n_un, "n_unanswerable": n_un, "n_invalid_gold": len(invalid), "n_missing_truth": len(missing_truth), "invalid_examples": invalid[:5], "missing_truth_examples": missing_truth[:5]}
    return out

def leakage(qdata, chunk_by_id):
    out = {}
    for set_name, arr in qdata.items():
        vals, examples = [], []
        for item in arr:
            rel = get_relevance(item)
            if not rel: continue
            qt = set(tokenize(item["query"]))
            if not qt: continue
            best = 0.0
            for cid in rel:
                if cid in chunk_by_id:
                    tt = set(tokenize(chunk_by_id[cid]["text"]))
                    best = max(best, len(qt & tt) / len(qt))
            vals.append(best)
            if best > 0.8: examples.append({"query": item["query"], "overlap": best})
        out[set_name] = {"mean_max_query_token_overlap": float(np.mean(vals)) if vals else None, "median_max_query_token_overlap": float(np.median(vals)) if vals else None, "high_overlap_examples": examples[:10]}
    return out

class Retrieved:
    def __init__(self, chunk_id, source, title, text, score, channel):
        self.chunk_id = int(chunk_id); self.source = source; self.title = title; self.text = text; self.score = float(score); self.channel = channel
class DenseRetriever:
    def __init__(self, index, chunks): self.index = index; self.chunks = chunks
    def search(self, q, top_k=SEARCH_TOP_K, **kwargs):
        scores, idxs = self.index.search(embed_query(q), top_k)
        out = []
        for s, idx in zip(scores[0], idxs[0]):
            if 0 <= idx < len(self.chunks):
                rec = self.chunks[int(idx)]
                out.append(Retrieved(rec["chunk_id"], rec["source"], rec.get("title", ""), rec["text"], s, "dense"))
        return out
class BM25Retriever:
    def __init__(self, bm25, chunks): self.bm25 = bm25; self.chunks = chunks
    def search(self, q, top_k=SEARCH_TOP_K, **kwargs):
        scores = self.bm25.get_scores(tokenize(q)); idxs = np.argsort(scores)[::-1][:top_k]
        out = []
        for idx in idxs:
            rec = self.chunks[int(idx)]
            out.append(Retrieved(rec["chunk_id"], rec["source"], rec.get("title", ""), rec["text"], scores[idx], "bm25"))
        return out
class HybridRetriever:
    def __init__(self, dense, bm25, dense_weight=0.9, bm25_weight=0.1): self.dense = dense; self.bm25 = bm25; self.dw = dense_weight; self.bw = bm25_weight
    def search(self, q, top_k=FINAL_TOP_K, search_top_k=SEARCH_TOP_K, **kwargs):
        merged = {}
        def add(results, weight, channel):
            for rank, it in enumerate(results, 1):
                if it.chunk_id not in merged: merged[it.chunk_id] = {"score": 0.0, "item": it, "channels": set()}
                merged[it.chunk_id]["score"] += weight / (RRF_K + rank); merged[it.chunk_id]["channels"].add(channel)
        add(self.dense.search(q, search_top_k), self.dw, "dense"); add(self.bm25.search(q, search_top_k), self.bw, "bm25")
        ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        out = []
        for row in ranked[:top_k]:
            it = row["item"]
            out.append(Retrieved(it.chunk_id, it.source, it.title, it.text, row["score"], "+".join(sorted(row["channels"]))))
        return out
class RandomRetriever:
    def __init__(self, chunks): self.chunks = chunks; self.rng = random.Random(RANDOM_SEED)
    def search(self, q, top_k=FINAL_TOP_K, **kwargs):
        out = []
        for idx in self.rng.sample(range(len(self.chunks)), min(top_k, len(self.chunks))):
            rec = self.chunks[idx]
            out.append(Retrieved(rec["chunk_id"], rec["source"], rec.get("title", ""), rec["text"], 0, "random"))
        return out

DOMAIN = {
    "higgs": ["higgs", "scalar", "s-channel", "coupling"],
    "multiboson": ["multiboson", "multi-boson", "triboson", "tri-boson", "diboson", "zzz", "www", "wwz", "multi-z"],
    "vbs": ["vbs", "vector boson scattering", "vector-boson scattering", "vector boson fusion", "vbf"],
    "aqgc": ["aqgc", "anomalous quartic", "quartic gauge", "atgc", "triple gauge"],
    "detector": ["detector", "bib", "beam-induced", "background", "timing", "granularity", "mdi", "shielding", "nozzle", "calorimetry", "tracking"],
    "machine": ["power", "luminosity", "compact", "sustainable", "energy frontier", "machine", "accelerator"],
}
def detect_tags(q):
    l = q.lower(); return [tag for tag, ws in DOMAIN.items() if any(w in l for w in ws)] or ["general"]
def classify_query(q, item=None):
    if item and item.get("query_type"): return item["query_type"]
    l = q.lower(); tags = detect_tags(q)
    if any(w in l for w in ["why", "how", "explain", "connect", "compare", "affect", "influence", "complement"]):
        return "reasoning" if len(tags) >= 2 or any(w in l for w in ["connect", "together", "affect", "influence"]) else "broad_synthesis"
    if any(w in l for w in ["what", "which", "exact", "specific", "cross section"]): return "precise_fact"
    return "broad_synthesis"
def make_subqueries(q, tags, qtype):
    out = [q]
    if "multiboson" in tags: out += ["multi-boson production at a muon collider", "ZZZ WWW WWZ triboson muon collider", "multi-Z boson anomalous gauge couplings muon collider"]
    if "vbs" in tags: out += ["vector boson scattering at a muon collider", "vector boson fusion high energy muon collider", "VBS anomalous quartic gauge couplings muon collider"]
    if "aqgc" in tags: out += ["anomalous quartic gauge couplings muon collider", "aQGC dimension-8 operators muon collider"]
    if "higgs" in tags: out += ["Higgs precision measurements at a muon collider", "s-channel Higgs production muon collider"]
    if "detector" in tags: out += ["beam-induced background muon collider detector", "timing cuts asynchronous background muon collider", "MDI shielding nozzles muon collider"]
    if "machine" in tags: out += ["muon collider power per luminosity", "compact footprint sustainability muon collider"]
    if qtype == "reasoning": out += [q + " physics motivation", q + " detector limitation"]
    seen, final = set(), []
    for x in out:
        k = x.lower()
        if k not in seen: seen.add(k); final.append(x)
    return final[:8]
class AgenticOnlyRetriever:
    def __init__(self, dense, bm25): self.dense = dense; self.bm25 = bm25
    def search(self, q, top_k=FINAL_TOP_K, item=None, qtype=None):
        tags = detect_tags(q); qtype = qtype or classify_query(q, item)
        if qtype == "precise_fact": dw, bw, stk, ftk = 0.65, 0.35, 40, 8
        elif qtype == "broad_synthesis": dw, bw, stk, ftk = 0.85, 0.15, 50, 12
        else: dw, bw, stk, ftk = 0.90, 0.10, 60, 14
        if any(t in tags for t in ["multiboson", "vbs", "aqgc", "detector"]): bw = max(bw, 0.2); dw = 1 - bw
        hybrid = HybridRetriever(self.dense, self.bm25, dw, bw); merged = {}
        for sq in make_subqueries(q, tags, qtype):
            for rank, it in enumerate(hybrid.search(sq, ftk, stk), 1):
                if it.chunk_id not in merged: merged[it.chunk_id] = {"score": 0.0, "item": it, "n": 0, "channels": set()}
                merged[it.chunk_id]["score"] += 1 / (RRF_K + rank); merged[it.chunk_id]["n"] += 1
                for c in it.channel.split("+"): merged[it.chunk_id]["channels"].add(c)
        ranked = sorted(merged.values(), key=lambda x: (x["score"], x["n"]), reverse=True)
        out = []
        for row in ranked[:top_k]:
            it = row["item"]
            out.append(Retrieved(it.chunk_id, it.source, it.title, it.text, row["score"], "agentic:" + "+".join(sorted(row["channels"]))))
        return out
class PolicyAgenticV2Retriever:
    def __init__(self, hybrid, agentic): self.hybrid = hybrid; self.agentic = agentic
    def search(self, q, top_k=FINAL_TOP_K, item=None):
        qtype = classify_query(q, item); tags = detect_tags(q)
        if qtype in {"precise_fact", "paraphrase"}: return self.hybrid.search(q, top_k)
        if qtype == "reasoning": return self.agentic.search(q, top_k, item=item, qtype=qtype)
        if qtype == "broad_synthesis" and len(set(tags) & {"higgs", "multiboson", "vbs", "aqgc", "detector"}) >= 2: return self.agentic.search(q, top_k, item=item, qtype=qtype)
        return self.hybrid.search(q, top_k)
def lexical_overlap(q, text):
    qt = set(tokenize(q)); tt = set(tokenize(text[:3500])); return len(qt & tt) / len(qt) if qt else 0.0
def rerank_candidates(q, candidates, top_k=FINAL_TOP_K, use_cross_encoder=False):
    seen, unique = set(), []
    for c in candidates:
        if c.chunk_id not in seen: seen.add(c.chunk_id); unique.append(c)
    if not unique: return []
    reranker = get_reranker() if use_cross_encoder else None
    if reranker is not None:
        try:
            scores = reranker.predict([(q, c.text[:3000]) for c in unique])
            scored = sorted(zip(scores, unique), key=lambda x: x[0], reverse=True)
            return [Retrieved(c.chunk_id, c.source, c.title, c.text, float(s), c.channel + "+reranked") for s, c in scored[:top_k]]
        except Exception as e: print(f"[WARN] CrossEncoder reranking failed: {e}; lexical fallback.")
    raw = np.array([c.score for c in unique], dtype=float)
    norm = (raw - raw.min()) / (raw.max() - raw.min()) if raw.max() > raw.min() else np.ones_like(raw) * 0.5
    scored = sorted([(0.75 * float(norm[i]) + 0.25 * lexical_overlap(q, c.text), c) for i, c in enumerate(unique)], key=lambda x: x[0], reverse=True)
    return [Retrieved(c.chunk_id, c.source, c.title, c.text, float(s), c.channel + "+lexreranked") for s, c in scored[:top_k]]
class HybridProtectedAgenticV3Retriever:
    def __init__(self, hybrid, agentic, protect_k=5, candidate_k=30, use_cross_encoder=False):
        self.hybrid = hybrid; self.agentic = agentic; self.protect_k = protect_k; self.candidate_k = candidate_k; self.use_cross_encoder = use_cross_encoder
    def search(self, q, top_k=FINAL_TOP_K, item=None):
        qtype = classify_query(q, item); tags = detect_tags(q)
        hybrid_res = self.hybrid.search(q, top_k=max(top_k, self.protect_k), search_top_k=SEARCH_TOP_K)
        if qtype in {"precise_fact", "paraphrase"}: return hybrid_res[:top_k]
        complex_query = qtype == "reasoning" or (qtype == "broad_synthesis" and len(set(tags) & {"higgs", "multiboson", "vbs", "aqgc", "detector", "machine"}) >= 2)
        if not complex_query: return hybrid_res[:top_k]
        agentic_res = self.agentic.search(q, top_k=self.candidate_k, item=item, qtype=qtype)
        protected = hybrid_res[:self.protect_k]; protected_ids = {x.chunk_id for x in protected}
        pool = [c for c in hybrid_res + agentic_res if c.chunk_id not in protected_ids]
        tail = rerank_candidates(q, pool, top_k=max(0, top_k - len(protected)), use_cross_encoder=self.use_cross_encoder)
        return (protected + tail)[:top_k]
class OracleRetriever:
    def __init__(self, chunk_by_id): self.chunk_by_id = chunk_by_id
    def search_with_gold(self, item, top_k=FINAL_TOP_K):
        rel = sorted(get_relevance(item).items(), key=lambda x: x[1], reverse=True); out = []
        for cid, g in rel[:top_k]:
            if cid in self.chunk_by_id:
                rec = self.chunk_by_id[cid]
                out.append(Retrieved(rec["chunk_id"], rec["source"], rec.get("title", ""), rec["text"], g, "oracle"))
        return out

def p_at(ret, rel, k): return sum(x in rel for x in ret[:k]) / k
def r_at(ret, rel, k): return sum(x in rel for x in ret[:k]) / len(rel) if rel else 0.0
def hit_at(ret, rel, k): return 1.0 if any(x in rel for x in ret[:k]) else 0.0
def rr(ret, rel):
    for i, x in enumerate(ret, 1):
        if x in rel: return 1.0 / i
    return 0.0
def ap_at(ret, rel, k):
    if not rel: return 0.0
    h, s = 0, 0.0
    for i, x in enumerate(ret[:k], 1):
        if x in rel: h += 1; s += h / i
    return s / min(len(rel), k)
def ndcg_bin(ret, rel, k):
    if not rel: return 0.0
    dcg = sum(1 / math.log2(i + 1) for i, x in enumerate(ret[:k], 1) if x in rel)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), k) + 1))
    return dcg / idcg if idcg else 0.0
def gndcg(ret, relevance, k):
    if not relevance: return 0.0
    dcg = 0.0
    for i, x in enumerate(ret[:k], 1):
        g = relevance.get(x, 0)
        if g > 0: dcg += ((2 ** g) - 1) / math.log2(i + 1)
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(((2 ** g) - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0
def metrics(ret, relevance):
    rel = {cid for cid, g in relevance.items() if g > 0}; out = {}
    for k in [1, 3, 5, 10]:
        out[f"P@{k}"] = p_at(ret, rel, k); out[f"R@{k}"] = r_at(ret, rel, k); out[f"Hit@{k}"] = hit_at(ret, rel, k)
        out[f"MAP@{k}"] = ap_at(ret, rel, k); out[f"NDCG@{k}"] = ndcg_bin(ret, rel, k); out[f"gNDCG@{k}"] = gndcg(ret, relevance, k)
    out["MRR"] = rr(ret, rel); return out
def avg(rows): return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}
def boot(rows):
    if not rows: return {}
    rng = np.random.default_rng(RANDOM_SEED); n = len(rows); out = {}
    for k in rows[0]:
        vals = np.array([r[k] for r in rows]); means = [np.mean(rng.choice(vals, n, replace=True)) for _ in range(BOOTSTRAP_N)]
        out[k] = {"mean": float(np.mean(vals)), "ci95_low": float(np.percentile(means, 2.5)), "ci95_high": float(np.percentile(means, 97.5))}
    return out
def source_rel(item, chunk_by_id):
    out = {}
    for cid, g in get_relevance(item).items():
        if cid in chunk_by_id:
            src = chunk_by_id[cid]["source"]; out[src] = max(out.get(src, 0), g)
    return out
def dedup_sources(res):
    seen, out = set(), []
    for r in res:
        if r.source not in seen: seen.add(r.source); out.append(r.source)
    return out
def evaluate_retriever(name, retriever, items, chunk_by_id):
    cr, sr, debug = [], [], []
    for item in items:
        try: res = retriever.search(item["query"], FINAL_TOP_K, item=item)
        except TypeError: res = retriever.search(item["query"], FINAL_TOP_K)
        rid = [r.chunk_id for r in res]; rsrc = dedup_sources(res)
        cm = metrics(rid, get_relevance(item)); sm = metrics(rsrc, source_rel(item, chunk_by_id))
        cr.append(cm); sr.append(sm)
        debug.append({"query": item["query"], "set": item.get("_set_name"), "query_type": item.get("query_type"), "difficulty": item.get("difficulty"), "system": name, "gold_relevance": get_relevance(item), "retrieved": [{"rank": i + 1, "chunk_id": r.chunk_id, "source": r.source, "title": r.title, "score": r.score, "channel": r.channel, "preview": r.text[:300].replace("\n", " ")} for i, r in enumerate(res)], "chunk_metrics": cm, "source_metrics": sm})
    return {"chunk_level": {"mean": avg(cr), "bootstrap_ci95": boot(cr)}, "source_level": {"mean": avg(sr), "bootstrap_ci95": boot(sr)}}, debug
def summarise_by(debug, key):
    groups = {}
    for r in debug:
        g = r.get(key, "unspecified"); groups.setdefault(g, {"chunk": [], "source": []}); groups[g]["chunk"].append(r["chunk_metrics"]); groups[g]["source"].append(r["source_metrics"])
    return {g: {"n": len(v["chunk"]), "chunk_level_mean": avg(v["chunk"]), "source_level_mean": avg(v["source"])} for g, v in groups.items()}
def paired_p(a, b, n_perm=5000):
    a = np.array(a); b = np.array(b)
    if len(a) == 0 or len(a) != len(b): return float("nan")
    d = a - b; obs = abs(np.mean(d)); rng = np.random.default_rng(RANDOM_SEED); c = 0
    for _ in range(n_perm):
        if abs(np.mean(d * rng.choice([-1, 1], size=len(d)))) >= obs: c += 1
    return float((c + 1) / (n_perm + 1))
def compare(debug_by, metric="gNDCG@5"):
    systems = list(debug_by); out = {"metric": metric, "paired_randomisation_p_values": {}}
    for i in range(len(systems)):
        for j in range(i + 1, len(systems)):
            a, b = systems[i], systems[j]
            out["paired_randomisation_p_values"][f"{a}_vs_{b}"] = paired_p([x["chunk_metrics"][metric] for x in debug_by[a]], [x["chunk_metrics"][metric] for x in debug_by[b]])
    return out

def build_context(res, max_chunks=6, max_chars=2500):
    blocks = []
    for i, r in enumerate(res[:max_chunks], 1):
        blocks.append(f"[Context {i}]\nChunk ID: {r.chunk_id}\nTitle: {r.title}\nSource: {r.source}\nChannel: {r.channel}\nText:\n{r.text[:max_chars]}\n")
    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)
def answer_context(q, res):
    return call_chat_cached(CHAT_MODEL, [{"role": "system", "content": "You are a careful HEP RAG assistant. Answer only using the context. If insufficient, say so explicitly. Do not invent numbers or paper-specific claims."}, {"role": "user", "content": f"Question:\n{q}\n\nContext:\n{build_context(res)}\n\nGive a concise grounded answer."}])
def safe_json(raw):
    raw = raw.strip()
    if raw.startswith("```"): raw = re.sub(r"^```(?:json)?\s*", "", raw); raw = re.sub(r"\s*```$", "", raw)
    try: return json.loads(raw)
    except Exception:
        s = raw.find("{"); e = raw.rfind("}")
        if s != -1 and e > s:
            try: return json.loads(raw[s:e + 1])
            except Exception: pass
    return {"grade": "ParseError", "key_point_coverage": 0.0, "hallucination": True, "unsupported_claims": ["judge parse error"], "missing_key_points": [], "abstained_correctly": False, "justification": raw[:400]}
def token_f1(pred, truth):
    p = tokenize(pred); t = tokenize(truth)
    if not p or not t: return 0.0
    pc, tc = {}, {}
    for x in p: pc[x] = pc.get(x, 0) + 1
    for x in t: tc[x] = tc.get(x, 0) + 1
    common = sum(min(pc.get(x, 0), tc.get(x, 0)) for x in pc)
    if common == 0: return 0.0
    pr = common / len(p); rc = common / len(t); return 2 * pr * rc / (pr + rc)
def judge_item(item, ans, res):
    truth = item.get("ground_truth_answer", item.get("answer", "")); kp = item.get("key_points", item.get("answer_points", item.get("reference_points", [])))
    raw = call_chat_cached(JUDGE_MODEL, [{"role": "system", "content": "You are an expert evaluator for high-energy-physics RAG answers. Return JSON only."}, {"role": "user", "content": f'''Query:
{item["query"]}

Generated answer:
{ans}

Ground truth answer:
{truth}

Required key points:
{json.dumps(kp, ensure_ascii=False, indent=2)}

Forbidden / unsupported content:
{json.dumps(item.get("must_not_include", []), ensure_ascii=False, indent=2)}

Is query unanswerable?
{is_unanswerable(item)}

Retrieved context:
{build_context(res)}

Return exactly:
{{
  "grade": "Poor | Below Average | Satisfactory | Good",
  "key_point_coverage": 0.0,
  "hallucination": false,
  "unsupported_claims": [],
  "missing_key_points": [],
  "abstained_correctly": false,
  "justification": "brief explanation"
}}'''}])
    return safe_json(raw)
def grade_score(g): return {"Poor": 0, "Below Average": 1/3, "Satisfactory": 2/3, "Good": 1, "ParseError": 0}.get(g, 0)
def eval_qa(name, retriever, items, oracle=None, output_path=None, resume=False):
    rows = []; done = set()
    if resume and output_path and Path(output_path).exists():
        try:
            old = load_json(Path(output_path)); rows = old.get("qa_partial", {}).get(name, []); done = {(r["query"], r["system"]) for r in rows}
        except Exception: pass
    for idx, item in enumerate(items, 1):
        key = (item["query"], name)
        if key in done: continue
        print(f"QA {name}: {idx}/{len(items)} {item['query'][:80]}")
        if name == "Oracle": res = oracle.search_with_gold(item, FINAL_TOP_K)
        else:
            try: res = retriever.search(item["query"], FINAL_TOP_K, item=item)
            except TypeError: res = retriever.search(item["query"], FINAL_TOP_K)
        ans = answer_context(item["query"], res); j = judge_item(item, ans, res); truth = item.get("ground_truth_answer", item.get("answer", ""))
        row = {"query": item["query"], "set": item.get("_set_name"), "query_type": item.get("query_type"), "difficulty": item.get("difficulty"), "system": name, "is_unanswerable": is_unanswerable(item), "retrieved_chunk_ids": [r.chunk_id for r in res], "generated_answer": ans, "ground_truth_answer": truth, "answer_f1": token_f1(ans, truth), "judge": j}
        rows.append(row)
        if output_path:
            p = Path(output_path); partial = load_json(p) if p.exists() else {}; partial.setdefault("qa_partial", {}); partial["qa_partial"][name] = rows; save_json(partial, p)
    grades = [r["judge"].get("grade", "ParseError") for r in rows]; un = [r for r in rows if r["is_unanswerable"]]
    summary = {"Good_rate": float(np.mean([g == "Good" for g in grades])) if rows else 0, "Satisfactory_or_Good_rate": float(np.mean([g in {"Satisfactory", "Good"} for g in grades])) if rows else 0, "Mean_grade_score": float(np.mean([grade_score(g) for g in grades])) if rows else 0, "Mean_answer_token_F1": float(np.mean([r["answer_f1"] for r in rows])) if rows else 0, "Mean_key_point_coverage": float(np.mean([to_float_safe(r["judge"].get("key_point_coverage", 0), 0.0) for r in rows])) if rows else 0, "Hallucination_rate": float(np.mean([bool(r["judge"].get("hallucination", True)) for r in rows])) if rows else 0, "Correct_abstention_rate": float(np.mean([bool(r["judge"].get("abstained_correctly", False)) for r in un])) if un else None, "ParseError_rate": float(np.mean([g == "ParseError" for g in grades])) if rows else 0, "n": len(rows)}
    return {"scalar_metrics": summary, "examples": rows}
def sweep_weights(dense, bm25, agentic_v3, items, chunk_by_id):
    out = {}
    for dw in [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        ret = HybridRetriever(dense, bm25, dw, 1 - dw); summ, _ = evaluate_retriever(f"Hybrid_RRF_D{dw:.1f}_B{1-dw:.1f}", ret, items, chunk_by_id)
        out[f"Hybrid_RRF_D{dw:.1f}_B{1-dw:.1f}"] = {"dense_weight": dw, "bm25_weight": 1 - dw, "chunk_gNDCG@5": summ["chunk_level"]["mean"].get("gNDCG@5"), "chunk_Hit@5": summ["chunk_level"]["mean"].get("Hit@5"), "chunk_MRR": summ["chunk_level"]["mean"].get("MRR"), "source_gNDCG@5": summ["source_level"]["mean"].get("gNDCG@5")}
    vsumm, _ = evaluate_retriever("Agentic_v3_HybridProtected", agentic_v3, items, chunk_by_id)
    out["Agentic_v3_HybridProtected"] = {"dense_weight": None, "bm25_weight": None, "chunk_gNDCG@5": vsumm["chunk_level"]["mean"].get("gNDCG@5"), "chunk_Hit@5": vsumm["chunk_level"]["mean"].get("Hit@5"), "chunk_MRR": vsumm["chunk_level"]["mean"].get("MRR"), "source_gNDCG@5": vsumm["source_level"]["mean"].get("gNDCG@5")}
    weighted = {k: v for k, v in out.items() if v["dense_weight"] is not None}; best = max(weighted.items(), key=lambda kv: (kv[1]["chunk_gNDCG@5"], kv[1]["chunk_Hit@5"]))
    return {"results": out, "best_weighted_rrf": {"name": best[0], **best[1]}}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_file", default=str(EVAL_DIR / "queries_eval_v4_template.json")); parser.add_argument("--output", default=str(EVAL_DIR / "eval_results_agentic_v3.json"))
    parser.add_argument("--dense_weight", type=float, default=0.9); parser.add_argument("--bm25_weight", type=float, default=0.1); parser.add_argument("--sweep_weights", action="store_true")
    parser.add_argument("--judge_answers", action="store_true"); parser.add_argument("--qa_systems", default="hybrid,agentic_v3,oracle")
    parser.add_argument("--max_queries", type=int, default=None); parser.add_argument("--resume", action="store_true"); parser.add_argument("--use_cross_encoder", action="store_true"); parser.add_argument("--protect_k", type=int, default=5)
    args = parser.parse_args(); random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    index, chunks, bm25_obj, build = load_artifacts(); qdata = load_json(Path(args.query_file)); chunk_by_id = {int(x["chunk_id"]): x for x in chunks}
    all_items = flatten(qdata); answerable_items = [x for x in all_items if not is_unanswerable(x)]
    dense = DenseRetriever(index, chunks); bm25 = BM25Retriever(bm25_obj, chunks); hybrid = HybridRetriever(dense, bm25, args.dense_weight, args.bm25_weight)
    agentic_only = AgenticOnlyRetriever(dense, bm25); policy_v2 = PolicyAgenticV2Retriever(hybrid, agentic_only); agentic_v3 = HybridProtectedAgenticV3Retriever(hybrid, agentic_only, protect_k=args.protect_k, candidate_k=30, use_cross_encoder=args.use_cross_encoder); oracle = OracleRetriever(chunk_by_id)
    retrievers = {"Random": RandomRetriever(chunks), "BM25": bm25, "Dense": dense, f"Hybrid_RRF_D{args.dense_weight:.2f}_B{args.bm25_weight:.2f}": hybrid, "Agentic_Only": agentic_only, "Policy_Agentic_v2": policy_v2, "Agentic_v3_HybridProtected": agentic_v3}
    results = {"metadata": {"base_dir": str(BASE_DIR), "query_file": str(args.query_file), "output": str(args.output), "n_chunks": len(chunks), "faiss_vectors": int(index.ntotal), "faiss_dimension": int(index.d), "embed_model_build": build.get("local_embed_model"), "embed_model_eval": LOCAL_EMBED_MODEL, "hybrid_dense_weight": args.dense_weight, "hybrid_bm25_weight": args.bm25_weight, "agentic_v3_policy": "Hybrid top-k protected; Agentic subqueries are expansion candidates; optional reranking.", "protect_k": args.protect_k, "use_cross_encoder": args.use_cross_encoder}, "benchmark_validation": validate_benchmark(qdata, set(chunk_by_id)), "leakage_diagnostics": leakage(qdata, chunk_by_id), "retrieval": {}}
    debug_by = {}
    if not args.judge_answers:
        for name, ret in retrievers.items():
            print(f"Evaluating retrieval: {name}"); summ, dbg = evaluate_retriever(name, ret, answerable_items, chunk_by_id); debug_by[name] = dbg
            results["retrieval"][name] = {**summ, "by_set": summarise_by(dbg, "set"), "by_query_type": summarise_by(dbg, "query_type"), "by_difficulty": summarise_by(dbg, "difficulty"), "debug_examples": dbg}
        results["retrieval"]["system_comparison"] = compare(debug_by)
        if args.sweep_weights:
            print("Sweeping weighted RRF..."); results["weighted_rrf_sweep"] = sweep_weights(dense, bm25, agentic_v3, answerable_items, chunk_by_id)
    if args.judge_answers:
        qa_items = all_items[:args.max_queries] if args.max_queries else all_items; qs = {x.strip().lower() for x in args.qa_systems.split(",") if x.strip()}; results["qa_evaluation"] = {}; partial_path = Path(args.output).with_suffix(".qa_partial.json")
        if "bm25" in qs:
            print("Evaluating QA: BM25")
            results["qa_evaluation"]["BM25"] = eval_qa(
                "BM25", bm25, qa_items,
                output_path=partial_path,
                resume=args.resume
            )

        if "dense" in qs or "naive" in qs:
            print("Evaluating QA: Dense")
            results["qa_evaluation"]["Dense"] = eval_qa(
                "Dense", dense, qa_items,
                output_path=partial_path,
                resume=args.resume
            )
        if "hybrid" in qs:
            name = f"Hybrid_RRF_D{args.dense_weight:.2f}_B{args.bm25_weight:.2f}"; print(f"Evaluating QA: {name}"); results["qa_evaluation"][name] = eval_qa(name, hybrid, qa_items, output_path=partial_path, resume=args.resume)
        if "agentic_v3" in qs:
            print("Evaluating QA: Agentic_v3_HybridProtected"); results["qa_evaluation"]["Agentic_v3_HybridProtected"] = eval_qa("Agentic_v3_HybridProtected", agentic_v3, qa_items, output_path=partial_path, resume=args.resume)
        if "oracle" in qs:
            print("Evaluating QA: Oracle"); results["qa_evaluation"]["Oracle"] = eval_qa("Oracle", hybrid, qa_items, oracle=oracle, output_path=partial_path, resume=args.resume)
    save_json(results, Path(args.output))
    print("\n=== Compact retrieval summary, answerable queries only ===")
    for name in retrievers:
        m = results["retrieval"][name]["chunk_level"]["mean"]; print(f"{name:34s} P@1={m.get('P@1',0):.3f} Hit@5={m.get('Hit@5',0):.3f} MRR={m.get('MRR',0):.3f} gNDCG@5={m.get('gNDCG@5',0):.3f}")
    if args.sweep_weights:
        print("\nBest weighted RRF:"); print(json.dumps(results["weighted_rrf_sweep"]["best_weighted_rrf"], indent=2)); print("Agentic v3:"); print(json.dumps(results["weighted_rrf_sweep"]["results"]["Agentic_v3_HybridProtected"], indent=2))
    if args.judge_answers:
        print("\n=== QA summary ===")
        for name, obj in results.get("qa_evaluation", {}).items(): print(name, json.dumps(obj["scalar_metrics"], indent=2))
    print(f"\nSaved: {args.output}")
if __name__ == "__main__": main()
