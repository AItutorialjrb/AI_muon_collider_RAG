#!/usr/bin/env bash
set -euo pipefail

# Run from /eos/home-r/rjiang/RAG_muon_collider

QUERY_FILE=${1:-data/eval/queries_eval_v4_template.json}
N=${2:-20}

python evaluate_agentic_v3.py \
  --query_file "$QUERY_FILE" \
  --dense_weight 0.9 \
  --bm25_weight 0.1 \
  --judge_answers \
  --qa_systems hybrid,agentic_v3,oracle \
  --max_queries "$N" \
  --output "data/eval/eval_results_agentic_v3_qa${N}.json"

python make_qa_paper_outputs.py \
  --input "data/eval/eval_results_agentic_v3_qa${N}.json" \
  --outdir "paper_outputs_qa${N}"

echo "Done. See paper_outputs_qa${N}/"
