# QA result to paper outputs

Copy both scripts into:

/eos/home-r/rjiang/RAG_muon_collider/

Then run:

```bash
chmod +x run_qa20_and_make_outputs.sh
./run_qa20_and_make_outputs.sh data/eval/queries_eval_v4_template.json 20
```

Or manually:

```bash
python evaluate_agentic_v3.py \
  --query_file data/eval/queries_eval_v4_template.json \
  --dense_weight 0.9 \
  --bm25_weight 0.1 \
  --judge_answers \
  --qa_systems hybrid,agentic_v3,oracle \
  --max_queries 20 \
  --output data/eval/eval_results_agentic_v3_qa20.json

python make_qa_paper_outputs.py \
  --input data/eval/eval_results_agentic_v3_qa20.json \
  --outdir paper_outputs_qa20
```

Outputs:

- paper_outputs_qa20/figures/*.png
- paper_outputs_qa20/tables_qa_results.tex
- paper_outputs_qa20/figures_include.tex
- paper_outputs_qa20/section_results_discussion.tex

Put the figures into Overleaf `figures/`, then paste the LaTeX tables and text into your paper.
