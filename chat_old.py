import os
import re
import json
import pickle
from pathlib import Path
from typing import List, Dict

import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# =========================
# Config
# =========================
BASE_DIR = Path("/eos/home-r/rjiang/RAG_muon_collider")
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")
LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

if not OPENROUTER_API_KEY:
    raise ValueError("OPENROUTER_API_KEY not found in .env")

# EOS cache, avoid AFS corruption
os.environ["HF_HOME"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache/hub"
os.environ["TRANSFORMERS_CACHE"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache/transformers"
os.environ["SENTENCE_TRANSFORMERS_HOME"] = "/eos/home-r/rjiang/RAG_muon_collider/hf_cache/sentence_transformers"

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)

INDEX_DIR = BASE_DIR / "data" / "index"
FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"

EMBED_MODEL = None


# =========================
# Utilities
# =========================
def get_local_model() -> SentenceTransformer:
    global EMBED_MODEL
    if EMBED_MODEL is None:
        print(f"Loading local embedding model: {LOCAL_EMBED_MODEL}")
        EMBED_MODEL = SentenceTransformer(LOCAL_EMBED_MODEL)
    return EMBED_MODEL


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return x / norms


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
        chunks = json.load(f)

    with open(BM25_PATH, "rb") as f:
        bm25_data = pickle.load(f)

    bm25 = bm25_data["bm25"]
    return index, chunks, bm25


# =========================
# Retrieval
# =========================
def dense_search(index, chunks: List[Dict], query: str, top_k: int = 8):
    qvec = get_query_embedding(query)
    scores, indices = index.search(qvec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        results.append((float(score), chunks[idx]))
    return results


def bm25_search(bm25, chunks: List[Dict], query: str, top_k: int = 8):
    q_tokens = tokenize_for_bm25(query)
    scores = bm25.get_scores(q_tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append((float(scores[idx]), chunks[int(idx)]))
    return results


def hybrid_search(index, bm25, chunks: List[Dict], query: str, top_k_dense: int = 10, top_k_bm25: int = 10, final_k: int = 6):
    dense_results = dense_search(index, chunks, query, top_k=top_k_dense)
    bm25_results = bm25_search(bm25, chunks, query, top_k=top_k_bm25)

    merged = {}

    for rank, (score, chunk) in enumerate(dense_results, start=1):
        cid = chunk["chunk_id"]
        merged[cid] = {
            "score": 1.0 / (60 + rank),
            "dense_score": score,
            "bm25_score": None,
            "chunk": chunk
        }

    for rank, (score, chunk) in enumerate(bm25_results, start=1):
        cid = chunk["chunk_id"]
        if cid not in merged:
            merged[cid] = {
                "score": 1.0 / (60 + rank),
                "dense_score": None,
                "bm25_score": score,
                "chunk": chunk
            }
        else:
            merged[cid]["score"] += 1.0 / (60 + rank)
            merged[cid]["bm25_score"] = score

    ranked = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

    final_results = []
    per_doc_count = {}
    seen = set()

    for item in ranked:
        chunk = item["chunk"]
        source = chunk["source"]
        key = (source, chunk["chunk_index"])

        if key in seen:
            continue
        seen.add(key)

        per_doc_count.setdefault(source, 0)
        if per_doc_count[source] >= 3:
            continue

        per_doc_count[source] += 1
        final_results.append(item)

        if len(final_results) >= final_k:
            break

    return final_results


# =========================
# Prompt building
# =========================
def build_context(results: List[Dict]) -> str:
    blocks = []
    for i, item in enumerate(results, start=1):
        chunk = item["chunk"]
        block = (
            f"[Context {i}]\n"
            f"Title: {chunk.get('title', 'N/A')}\n"
            f"Source: {chunk.get('source', 'N/A')}\n"
            f"Type: {chunk.get('type', 'N/A')}\n"
            f"Ingest method: {chunk.get('ingest_method', 'N/A')}\n"
            f"Chunk index: {chunk.get('chunk_index', 'N/A')}\n"
            f"Text:\n{chunk['text']}\n"
        )
        blocks.append(block)

    return "\n" + ("\n" + "=" * 80 + "\n").join(blocks)


def build_messages(query: str, results: List[Dict], chat_history: List[Dict]) -> List[Dict]:
    context = build_context(results)

    system_prompt = (
        "You are a careful research assistant for a local OCR-based RAG system. "
        "Use the retrieved context as the main evidence base. "
        "If the context is insufficient, say so clearly. "
        "Do not fabricate citations. "
        "When you make factual claims from the retrieved context, cite them in square brackets "
        "using the source path or title. "
        "Prefer concise, technically accurate answers."
    )

    messages = [{"role": "system", "content": system_prompt}]

    if chat_history:
        messages.extend(chat_history[-8:])

    user_prompt = (
        f"User question:\n{query}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Answer the question using the retrieved context. "
        "If there are multiple relevant points from different sources, synthesise them clearly."
    )

    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_answer(query: str, results: List[Dict], chat_history: List[Dict]) -> str:
    messages = build_messages(query, results, chat_history)

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0.2,
    )
    return response.choices[0].message.content


def print_retrieval(results: List[Dict]):
    print("\nTop retrieved chunks:\n")
    for i, item in enumerate(results, start=1):
        chunk = item["chunk"]
        preview = chunk["text"][:220].replace("\n", " ")
        print(f"[{i}] score={item['score']:.4f}")
        print(f"    title  : {chunk.get('title', 'N/A')}")
        print(f"    source : {chunk.get('source', 'N/A')}")
        print(f"    type   : {chunk.get('type', 'N/A')}")
        print(f"    ingest : {chunk.get('ingest_method', 'N/A')}")
        print(f"    chunk  : {chunk.get('chunk_index', 'N/A')}")
        print(f"    preview: {preview}...")
        print()


# =========================
# Main chat loop
# =========================
def main():
    print("Loading RAG artifacts...")
    index, chunks, bm25 = load_artifacts()
    print(f"Loaded {len(chunks)} chunks.")
    print("Type your question. Type 'exit' or 'quit' to stop.\n")

    chat_history = []

    while True:
        try:
            query = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not query:
            continue

        if query.lower() in {"exit", "quit"}:
            print("Exiting.")
            break

        try:
            results = hybrid_search(
                index=index,
                bm25=bm25,
                chunks=chunks,
                query=query,
                top_k_dense=10,
                top_k_bm25=10,
                final_k=6,
            )

            print_retrieval(results)

            print("Assistant>\n")
            answer = generate_answer(query, results, chat_history)
            print(answer)
            print()

            chat_history.append({"role": "user", "content": query})
            chat_history.append({"role": "assistant", "content": answer})

        except Exception as e:
            print(f"[ERROR] {e}")


if __name__ == "__main__":
    main()
