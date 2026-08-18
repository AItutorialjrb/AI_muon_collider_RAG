#!/usr/bin/env python3
"""Interactive chat for Hybrid-protected Agentic RAG v3."""
from evaluate_agentic_v3 import (
    load_artifacts, DenseRetriever, BM25Retriever, HybridRetriever,
    AgenticOnlyRetriever, HybridProtectedAgenticV3Retriever,
    classify_query, detect_tags, answer_context, build_context,
    call_chat_cached, JUDGE_MODEL, FINAL_TOP_K
)
import argparse, json

def judge_grounding(query, answer, evidence):
    raw = call_chat_cached(JUDGE_MODEL, [
        {"role": "system", "content": "You are a strict grounding evaluator for scientific RAG. Return JSON only."},
        {"role": "user", "content": f'''Question:
{query}

Answer:
{answer}

Evidence:
{build_context(evidence)}

Return exactly:
{{
  "grounded": true,
  "hallucination_risk": "low | medium | high",
  "unsupported_claims": [],
  "missing_evidence": [],
  "justification": "brief explanation"
}}'''}
    ])
    try: return json.loads(raw)
    except Exception: return {"grounded": False, "hallucination_risk": "high", "unsupported_claims": ["judge parse error"], "missing_evidence": [], "justification": raw[:300]}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default=None); parser.add_argument("--no_judge", action="store_true"); parser.add_argument("--trace", action="store_true")
    parser.add_argument("--dense_weight", type=float, default=0.9); parser.add_argument("--bm25_weight", type=float, default=0.1)
    parser.add_argument("--protect_k", type=int, default=5); parser.add_argument("--use_cross_encoder", action="store_true")
    args = parser.parse_args()
    index, chunks, bm25_obj, build = load_artifacts()
    dense = DenseRetriever(index, chunks); bm25 = BM25Retriever(bm25_obj, chunks); hybrid = HybridRetriever(dense, bm25, args.dense_weight, args.bm25_weight)
    agentic_only = AgenticOnlyRetriever(dense, bm25)
    agentic_v3 = HybridProtectedAgenticV3Retriever(hybrid, agentic_only, protect_k=args.protect_k, candidate_k=30, use_cross_encoder=args.use_cross_encoder)
    def run(q):
        qtype = classify_query(q); tags = detect_tags(q); evidence = agentic_v3.search(q, FINAL_TOP_K); answer = answer_context(q, evidence); judge = None if args.no_judge else judge_grounding(q, answer, evidence)
        print("\n" + "=" * 90); print("PLAN"); print("=" * 90)
        print(f"Query type: {qtype}"); print(f"Domain tags: {', '.join(tags)}"); print("Policy: Hybrid-protected Agentic v3"); print(f"Protected Hybrid top-k: {args.protect_k}"); print(f"Reranker: {'CrossEncoder' if args.use_cross_encoder else 'lexical fallback'}")
        print("\n" + "=" * 90); print("ANSWER"); print("=" * 90); print(answer)
        print("\n" + "=" * 90); print("RELIABILITY"); print("=" * 90)
        if judge:
            print(f"Grounded: {judge.get('grounded')}"); print(f"Hallucination risk: {judge.get('hallucination_risk')}"); print(f"Judge note: {judge.get('justification','')}")
        else: print("Judge: disabled")
        print("\n" + "=" * 90); print("EVIDENCE"); print("=" * 90)
        for i, r in enumerate(evidence[:6], 1):
            print(f"[{i}] Chunk {r.chunk_id} | {r.channel} | score={r.score:.6f}"); print(f"    Title: {r.title}"); print(f"    Source: {r.source}"); print(f"    Preview: {r.text[:360].replace(chr(10),' ')}..."); print()
        if args.trace: print("Trace: Hybrid top results are protected; Agentic only expands evidence candidates.")
    if args.query: run(args.query); return
    print("Interactive Agentic RAG v3. Type exit/quit to stop.")
    while True:
        q = input("\nQuestion> ").strip()
        if q.lower() in {"exit", "quit"}: break
        if q: run(q)
if __name__ == "__main__": main()
