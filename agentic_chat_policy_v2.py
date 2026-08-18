#!/usr/bin/env python3
from evaluate_agentic_policy_v2 import (
    load_artifacts, DenseRetriever, BM25Retriever, HybridRetriever,
    AgenticOnlyRetriever, PolicyAgenticRetriever, classify_query, detect_tags,
    answer_context, call_chat, JUDGE_MODEL, build_context, FINAL_TOP_K
)
import argparse, json, re

def parse_json(raw):
    raw = raw.strip()
    if raw.startswith('```'):
        raw = re.sub(r'^```(?:json)?\s*', '', raw)
        raw = re.sub(r'\s*```$', '', raw)
    try:
        return json.loads(raw)
    except Exception:
        s = raw.find('{'); e = raw.rfind('}')
        if s != -1 and e > s:
            try:
                return json.loads(raw[s:e+1])
            except Exception:
                pass
    return {'grounded': False, 'hallucination_risk': 'high', 'unsupported_claims': ['judge parse error'], 'missing_evidence': [], 'justification': raw[:300]}

def judge_grounding(query, answer, evidence):
    raw = call_chat(JUDGE_MODEL, [
        {'role': 'system', 'content': 'You are a strict grounding evaluator for scientific RAG. Return JSON only.'},
        {'role': 'user', 'content': f'''Question:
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
    return parse_json(raw)

def select_policy_branch(qtype, tags):
    if qtype in {'precise_fact', 'paraphrase'}:
        return 'Hybrid_RRF'
    if qtype == 'reasoning':
        return 'Agentic_RAG'
    if qtype == 'broad_synthesis' and len(set(tags) & {'higgs','multiboson','vbs','aqgc','detector'}) >= 2:
        return 'Agentic_RAG'
    return 'Hybrid_RRF'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--query', default=None)
    ap.add_argument('--no_judge', action='store_true')
    ap.add_argument('--dense_weight', type=float, default=0.9)
    ap.add_argument('--bm25_weight', type=float, default=0.1)
    args = ap.parse_args()

    index, chunks, bm25_obj, build = load_artifacts()
    dense = DenseRetriever(index, chunks)
    bm25 = BM25Retriever(bm25_obj, chunks)
    hybrid = HybridRetriever(dense, bm25, args.dense_weight, args.bm25_weight)
    agentic = AgenticOnlyRetriever(dense, bm25)
    policy = PolicyAgenticRetriever(hybrid, agentic)

    def run(q):
        qtype = classify_query(q)
        tags = detect_tags(q)
        branch = select_policy_branch(qtype, tags)
        evidence = policy.search(q, FINAL_TOP_K)
        answer = answer_context(q, evidence)
        judge = None if args.no_judge else judge_grounding(q, answer, evidence)

        print('\n' + '='*90)
        print('PLAN')
        print('='*90)
        print(f'Query type: {qtype}')
        print(f'Domain tags: {", ".join(tags)}')
        print(f'Policy branch: {branch}')

        print('\n' + '='*90)
        print('ANSWER')
        print('='*90)
        print(answer)

        print('\n' + '='*90)
        print('RELIABILITY')
        print('='*90)
        if judge:
            print(f"Grounded: {judge.get('grounded')}")
            print(f"Hallucination risk: {judge.get('hallucination_risk')}")
            print(f"Judge note: {judge.get('justification', '')}")
        else:
            print('Judge: disabled')

        print('\n' + '='*90)
        print('EVIDENCE')
        print('='*90)
        for i, r in enumerate(evidence[:6], 1):
            print(f'[{i}] Chunk {r.chunk_id} | {r.channel} | score={r.score:.6f}')
            print(f'    Title: {r.title}')
            print(f'    Source: {r.source}')
            print(f"    Preview: {r.text[:350].replace(chr(10), ' ')}...")
            print()

    if args.query:
        run(args.query)
        return

    print('Interactive Policy Agentic RAG. Type exit/quit to stop.')
    while True:
        try:
            q = input('\nQuestion> ').strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {'exit', 'quit'}:
            break
        if q:
            run(q)

if __name__ == '__main__':
    main()
