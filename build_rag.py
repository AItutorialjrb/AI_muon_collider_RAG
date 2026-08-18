import os
import re
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
import numpy as np
from tqdm import tqdm
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer


# =========================
# Config
# =========================
BASE_DIR = Path("/eos/home-r/rjiang/RAG_muon_collider")
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

LOCAL_EMBED_MODEL = os.getenv(
    "LOCAL_EMBED_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

OCR_DIR = BASE_DIR / "main_markdown"
PDF_DIR = BASE_DIR / "main_pdf"
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = DATA_DIR / "index"

INDEX_DIR.mkdir(parents=True, exist_ok=True)

FAISS_INDEX_PATH = INDEX_DIR / "dense.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
BM25_PATH = INDEX_DIR / "bm25.pkl"
BUILD_REPORT_PATH = INDEX_DIR / "build_report.json"

CHUNK_SIZE = 2500
CHUNK_OVERLAP = 250
EMBED_BATCH_SIZE = 64


# =========================
# Utilities
# =========================
def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\ufeff", " ")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalise_stem(name: str) -> str:
    stem = Path(name).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_")
    return stem


def extract_text_from_pdf(pdf_path: Path) -> str:
    try:
        reader = PdfReader(str(pdf_path))
        pages = []
        for page in reader.pages:
            t = page.extract_text()
            if t:
                pages.append(t)
        return clean_text("\n".join(pages))
    except Exception as e:
        print(f"[WARN] Failed to read PDF {pdf_path.name}: {e}")
        return ""


def load_ocr_docs() -> Tuple[List[Dict], set]:
    docs = []
    used_stems = set()

    if not OCR_DIR.exists():
        print(f"[WARN] OCR directory does not exist: {OCR_DIR}")
        return docs, used_stems

    ocr_files = list(OCR_DIR.rglob("*.md")) + list(OCR_DIR.rglob("*.txt"))
    ocr_files = sorted(set(ocr_files))

    print(f"Found {len(ocr_files)} OCR text files in {OCR_DIR}")

    for path in ocr_files:
        try:
            txt = clean_text(path.read_text(encoding="utf-8", errors="ignore"))
            if len(txt) < 50:
                print(f"[WARN] OCR text too short, skipped: {path.name}")
                continue

            stem = normalise_stem(path.name)
            used_stems.add(stem)

            docs.append({
                "source": str(path),
                "title": path.stem,
                "text": txt,
                "type": path.suffix.lstrip("."),
                "ingest_method": "ocr_text"
            })
        except Exception as e:
            print(f"[WARN] Failed to read OCR file {path}: {e}")

    return docs, used_stems


def load_fallback_pdfs(already_used_stems: set) -> List[Dict]:
    docs = []

    if not PDF_DIR.exists():
        print(f"[WARN] PDF directory does not exist: {PDF_DIR}")
        return docs

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))
    print(f"Found {len(pdf_files)} PDFs in {PDF_DIR}")

    for path in pdf_files:
        stem = normalise_stem(path.name)

        if stem in already_used_stems:
            continue

        txt = extract_text_from_pdf(path)
        if len(txt) < 50:
            print(f"[WARN] PDF text too short, skipped: {path.name}")
            continue

        docs.append({
            "source": str(path),
            "title": path.stem,
            "text": txt,
            "type": "pdf",
            "ingest_method": "pdf_fallback"
        })

    return docs


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def build_chunks(docs: List[Dict]) -> List[Dict]:
    all_chunks = []

    for doc_id, doc in enumerate(docs):
        chunks = chunk_text(doc["text"])
        for i, c in enumerate(chunks):
            all_chunks.append({
                "chunk_id": len(all_chunks),
                "doc_id": doc_id,
                "title": doc["title"],
                "source": doc["source"],
                "type": doc["type"],
                "chunk_index": i,
                "ingest_method": doc.get("ingest_method", "unknown"),
                "text": c
            })

    return all_chunks


def tokenize_for_bm25(text: str) -> List[str]:
    text = text.lower()
    return re.findall(r"[a-zA-Z0-9_+\-\.]+", text)


def deduplicate_docs(docs: List[Dict]) -> List[Dict]:
    unique_docs = []
    seen = set()

    for d in docs:
        key = (d["title"], len(d["text"]), d.get("ingest_method", "unknown"))
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(d)

    return unique_docs


def get_local_embeddings(
    texts: List[str],
    model_name: str = LOCAL_EMBED_MODEL,
    batch_size: int = EMBED_BATCH_SIZE
) -> np.ndarray:
    print(f"Loading local embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    vectors = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i + batch_size]
        batch_vecs = model.encode(
            batch,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        vectors.append(batch_vecs)

    return np.vstack(vectors).astype("float32")


# =========================
# Main build
# =========================
def main():
    print("Loading OCR documents first...")
    ocr_docs, used_stems = load_ocr_docs()
    print(f"Loaded {len(ocr_docs)} OCR documents.")

    print("Loading fallback PDFs...")
    pdf_docs = load_fallback_pdfs(used_stems)
    print(f"Loaded {len(pdf_docs)} fallback PDF documents.")

    docs = deduplicate_docs(ocr_docs + pdf_docs)
    print(f"Total documents for indexing: {len(docs)}")

    if not docs:
        print("No usable documents found in main_markdown/ or main_pdf/.")
        return

    n_ocr = sum(1 for d in docs if d["ingest_method"] == "ocr_text")
    n_pdf = sum(1 for d in docs if d["ingest_method"] == "pdf_fallback")
    print(f"Using {n_ocr} OCR docs and {n_pdf} PDF fallback docs.")

    print("Chunking documents...")
    chunks = build_chunks(docs)
    print(f"Built {len(chunks)} chunks.")

    if not chunks:
        print("No chunks were created.")
        return

    texts = [c["text"] for c in chunks]

    print("Building BM25 index...")
    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    print("Computing local embeddings...")
    embeddings = get_local_embeddings(texts)

    dim = embeddings.shape[1]
    print(f"Embedding dimension: {dim}")

    print("Building FAISS index...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    print("Saving artifacts...")
    faiss.write_index(index, str(FAISS_INDEX_PATH))

    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    with open(BM25_PATH, "wb") as f:
        pickle.dump({
            "bm25": bm25,
            "tokenized_corpus": tokenized_corpus
        }, f)

    build_report = {
        "base_dir": str(BASE_DIR),
        "local_embed_model": LOCAL_EMBED_MODEL,
        "n_docs_total": len(docs),
        "n_docs_ocr": n_ocr,
        "n_docs_pdf_fallback": n_pdf,
        "n_chunks_total": len(chunks),
        "dense_index_built": True,
        "faiss_index_path": str(FAISS_INDEX_PATH),
        "chunks_path": str(CHUNKS_PATH),
        "bm25_path": str(BM25_PATH),
    }

    with open(BUILD_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(build_report, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Saved FAISS index to: {FAISS_INDEX_PATH}")
    print(f"Saved chunks metadata to: {CHUNKS_PATH}")
    print(f"Saved BM25 index to: {BM25_PATH}")
    print(f"Saved build report to: {BUILD_REPORT_PATH}")


if __name__ == "__main__":
    main()
