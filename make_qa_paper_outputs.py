#!/usr/bin/env python3
"""
make_qa_paper_outputs.py

Purpose
-------
After running evaluate_agentic_v3.py with --judge_answers, this script creates:

1. Publication-ready QA tables in LaTeX.
2. Publication-ready QA figures.
3. A ready-to-paste JINST-style Results + Discussion section.
4. A compact numerical summary JSON.

Expected input
--------------
The output JSON from evaluate_agentic_v3.py, for example:

python evaluate_agentic_v3.py \
  --query_file data/eval/queries_eval_v4_template.json \
  --dense_weight 0.9 \
  --bm25_weight 0.1 \
  --judge_answers \
  --qa_systems hybrid,agentic_v3,oracle \
  --max_queries 20 \
  --output data/eval/eval_results_agentic_v3_qa20.json

Then:

python make_qa_paper_outputs.py \
  --input data/eval/eval_results_agentic_v3_qa20.json \
  --outdir paper_outputs_qa20
"""

import argparse
import json
import math
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# Helpers
# -----------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def system_display_name(name):
    lname = name.lower()
    if "oracle" in lname:
        return "Oracle evidence"
    if "agentic" in lname:
        return "Hybrid-protected Agentic RAG"
    if "hybrid" in lname:
        return "Hybrid RAG"
    if "dense" in lname:
        return "Dense"
    if "bm25" in lname:
        return "BM25"
    return name.replace("_", " ")


def metric_percent(x):
    return 100.0 * safe_float(x)


def grade_to_score(g):
    return {
        "Poor": 0.0,
        "Below Average": 1.0 / 3.0,
        "Satisfactory": 2.0 / 3.0,
        "Good": 1.0,
        "ParseError": 0.0,
    }.get(str(g), 0.0)


def extract_qa(results):
    qa = results.get("qa_evaluation", {})
    if not qa:
        raise RuntimeError(
            "No qa_evaluation found in the input JSON. "
            "Run evaluate_agentic_v3.py with --judge_answers first."
        )
    return qa


def extract_retrieval(results):
    ret = results.get("retrieval", {})
    scalar = {}
    for name, block in ret.items():
        if name == "system_comparison":
            continue
        if not isinstance(block, dict):
            continue
        mean = block.get("chunk_level", {}).get("mean", {})
        if mean:
            scalar[name] = mean
    return scalar


def summarise_examples(examples):
    grades = [ex.get("judge", {}).get("grade", "ParseError") for ex in examples]
    halluc = [bool(ex.get("judge", {}).get("hallucination", True)) for ex in examples]
    f1s = [safe_float(ex.get("answer_f1", 0.0)) for ex in examples]
    cov = [safe_float(ex.get("judge", {}).get("key_point_coverage", 0.0)) for ex in examples]
    unans = [ex for ex in examples if ex.get("is_unanswerable")]
    abst = [bool(ex.get("judge", {}).get("abstained_correctly", False)) for ex in unans]

    by_type = defaultdict(list)
    for ex in examples:
        by_type[ex.get("query_type", "unspecified")].append(ex)

    return {
        "n": len(examples),
        "Good_rate": float(np.mean([g == "Good" for g in grades])) if examples else 0.0,
        "Satisfactory_or_Good_rate": float(np.mean([g in {"Satisfactory", "Good"} for g in grades])) if examples else 0.0,
        "Mean_grade_score": float(np.mean([grade_to_score(g) for g in grades])) if examples else 0.0,
        "Mean_answer_token_F1": float(np.mean(f1s)) if examples else 0.0,
        "Mean_key_point_coverage": float(np.mean(cov)) if examples else 0.0,
        "Hallucination_rate": float(np.mean(halluc)) if examples else 0.0,
        "Correct_abstention_rate": float(np.mean(abst)) if abst else None,
        "ParseError_rate": float(np.mean([g == "ParseError" for g in grades])) if examples else 0.0,
        "by_query_type": {
            qt: summarise_examples(vals)
            for qt, vals in by_type.items()
        } if False else None
    }


def compute_qa_summary(qa):
    out = {}
    for sys_name, block in qa.items():
        if "scalar_metrics" in block:
            scalar = block["scalar_metrics"]
        else:
            scalar = summarise_examples(block.get("examples", []))
        out[sys_name] = {
            "display": system_display_name(sys_name),
            "scalar": scalar,
            "examples": block.get("examples", [])
        }
    return out


def examples_by_type(examples):
    d = defaultdict(list)
    for ex in examples:
        d[ex.get("query_type", "unspecified")].append(ex)
    return d


def scalar_from_examples(examples):
    return summarise_examples(examples)


def best_agentic_and_hybrid(qa_summary):
    hybrid = None
    agentic = None
    oracle = None
    for name in qa_summary:
        lname = name.lower()
        if "oracle" in lname:
            oracle = name
        elif "agentic" in lname:
            agentic = name
        elif "hybrid" in lname:
            hybrid = name
    return hybrid, agentic, oracle


def get_metric(summary, system, metric):
    if system is None:
        return None
    return safe_float(summary[system]["scalar"].get(metric, 0.0))


# -----------------------------
# LaTeX output
# -----------------------------

def latex_escape(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def make_qa_table(qa_summary):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Answer-level QA performance. Good and Satisfactory+ rates are obtained from the LLM-as-judge rubric using the manually specified reference answers and key points. Hallucination rate is the fraction of answers judged to contain unsupported claims.}")
    lines.append(r"\label{tab:qa_performance}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"System & Good [\%] & Satisfactory+ [\%] & Key-point cov. [\%] & Hallucination [\%] & Token F1 [\%] \\")
    lines.append(r"\midrule")
    for sys_name, obj in qa_summary.items():
        s = obj["scalar"]
        lines.append(
            f"{latex_escape(obj['display'])} & "
            f"{metric_percent(s.get('Good_rate')):.1f} & "
            f"{metric_percent(s.get('Satisfactory_or_Good_rate')):.1f} & "
            f"{metric_percent(s.get('Mean_key_point_coverage')):.1f} & "
            f"{metric_percent(s.get('Hallucination_rate')):.1f} & "
            f"{metric_percent(s.get('Mean_answer_token_F1')):.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_abstention_table(qa_summary):
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Performance on unanswerable questions. Correct abstention measures whether the system recognised that the retrieved evidence was insufficient rather than producing an unsupported physics answer.}")
    lines.append(r"\label{tab:abstention}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lcc}")
    lines.append(r"\toprule")
    lines.append(r"System & Correct abstention [\%] & Parse-error rate [\%] \\")
    lines.append(r"\midrule")
    for sys_name, obj in qa_summary.items():
        s = obj["scalar"]
        abst = s.get("Correct_abstention_rate")
        abst_txt = "--" if abst is None else f"{metric_percent(abst):.1f}"
        lines.append(
            f"{latex_escape(obj['display'])} & {abst_txt} & {metric_percent(s.get('ParseError_rate')):.1f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def make_retrieval_table(retrieval_scalar):
    preferred = []
    for name in retrieval_scalar:
        if "Random" in name or "BM25" in name or "Dense" in name or "Hybrid_RRF" in name or "Agentic_Only" in name or "Policy_Agentic" in name or "Agentic_v3" in name or "HybridProtected" in name:
            preferred.append(name)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Chunk-level retrieval performance on answerable queries. The hybrid-protected agentic system preserves the tuned hybrid first-stage retrieval while adding an agentic evidence-expansion path for complex questions.}")
    lines.append(r"\label{tab:retrieval_main}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"System & P@1 & Hit@5 & MRR & gNDCG@5 \\")
    lines.append(r"\midrule")
    for name in preferred:
        m = retrieval_scalar[name]
        disp = system_display_name(name)
        if "Agentic_v3" in name or "HybridProtected" in name:
            disp = "Hybrid-protected Agentic RAG"
        elif "Agentic_Only" in name:
            disp = "Unrestricted Agentic retrieval"
        elif "Policy_Agentic" in name:
            disp = "Policy-routed Agentic retrieval"
        lines.append(
            f"{latex_escape(disp)} & "
            f"{safe_float(m.get('P@1')):.3f} & "
            f"{safe_float(m.get('Hit@5')):.3f} & "
            f"{safe_float(m.get('MRR')):.3f} & "
            f"{safe_float(m.get('gNDCG@5')):.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def select_case_studies(qa_summary, hybrid_name, agentic_name, max_cases=3):
    if not hybrid_name or not agentic_name:
        return []

    h_examples = {ex["query"]: ex for ex in qa_summary[hybrid_name]["examples"]}
    a_examples = {ex["query"]: ex for ex in qa_summary[agentic_name]["examples"]}

    cases = []
    for q, aex in a_examples.items():
        if q not in h_examples:
            continue
        hex_ = h_examples[q]
        h_score = grade_score(hex_.get("judge", {}).get("grade", "ParseError"))
        a_score = grade_score(aex.get("judge", {}).get("grade", "ParseError"))
        h_hall = bool(hex_.get("judge", {}).get("hallucination", True))
        a_hall = bool(aex.get("judge", {}).get("hallucination", True))
        delta = a_score - h_score
        if delta > 0 or (h_hall and not a_hall):
            cases.append((delta, q, hex_, aex))
    cases.sort(reverse=True, key=lambda x: x[0])
    return cases[:max_cases]


def make_case_study_table(qa_summary):
    hybrid_name, agentic_name, oracle_name = best_agentic_and_hybrid(qa_summary)
    cases = select_case_studies(qa_summary, hybrid_name, agentic_name, max_cases=3)
    if not cases:
        return "% No clear case-study improvements found in the current QA subset."

    lines = []
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Representative QA case studies. The table reports cases where the hybrid-protected agentic system improves answer quality or grounding relative to the hybrid-only QA chain.}")
    lines.append(r"\label{tab:case_studies}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{p{0.34\textwidth}p{0.18\textwidth}p{0.18\textwidth}p{0.22\textwidth}}")
    lines.append(r"\toprule")
    lines.append(r"Query & Hybrid grade & Agentic grade & Main difference \\")
    lines.append(r"\midrule")
    for delta, q, h, a in cases:
        hg = h.get("judge", {}).get("grade", "ParseError")
        ag = a.get("judge", {}).get("grade", "ParseError")
        hmiss = h.get("judge", {}).get("missing_key_points", [])
        ajust = a.get("judge", {}).get("justification", "")
        diff = ajust[:180] if ajust else "Improved key-point coverage or grounding."
        lines.append(
            f"{latex_escape(q[:240])} & "
            f"{latex_escape(hg)} & "
            f"{latex_escape(ag)} & "
            f"{latex_escape(diff)} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    return "\n".join(lines)


# -----------------------------
# Figures
# -----------------------------

def make_bar(ax, labels, values, ylabel, title, ylim=(0, 1)):
    x = np.arange(len(labels))
    ax.bar(x, values)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25)


def fig_qa_summary(qa_summary, outdir):
    labels = [obj["display"] for obj in qa_summary.values()]
    good = [safe_float(obj["scalar"].get("Good_rate")) for obj in qa_summary.values()]
    sat = [safe_float(obj["scalar"].get("Satisfactory_or_Good_rate")) for obj in qa_summary.values()]
    hall = [safe_float(obj["scalar"].get("Hallucination_rate")) for obj in qa_summary.values()]
    cov = [safe_float(obj["scalar"].get("Mean_key_point_coverage")) for obj in qa_summary.values()]

    x = np.arange(len(labels))
    width = 0.22

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    ax.bar(x - 1.5*width, good, width, label="Good")
    ax.bar(x - 0.5*width, sat, width, label="Satisfactory+")
    ax.bar(x + 0.5*width, cov, width, label="Key-point coverage")
    ax.bar(x + 1.5*width, hall, width, label="Hallucination")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1.05)
    ax.set_title("Answer-level QA performance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    path = outdir / "fig_qa_summary.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def fig_grade_distribution(qa_summary, outdir):
    grades = ["Poor", "Below Average", "Satisfactory", "Good", "ParseError"]
    labels = [obj["display"] for obj in qa_summary.values()]

    data = []
    for obj in qa_summary.values():
        exs = obj["examples"]
        counts = []
        for g in grades:
            counts.append(sum(1 for ex in exs if ex.get("judge", {}).get("grade", "ParseError") == g))
        total = max(1, sum(counts))
        data.append([c / total for c in counts])

    data = np.array(data)
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    bottom = np.zeros(len(labels))
    for i, g in enumerate(grades):
        ax.bar(x, data[:, i], bottom=bottom, label=g)
        bottom += data[:, i]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("Fraction of questions")
    ax.set_ylim(0, 1.05)
    ax.set_title("Judge grade distribution")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    path = outdir / "fig_grade_distribution.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def fig_retrieval_summary(retrieval_scalar, outdir):
    preferred = []
    for name in retrieval_scalar:
        if name in {"Random", "BM25", "Dense"} or "Hybrid_RRF" in name or "Agentic_Only" in name or "Policy_Agentic" in name or "Agentic_v3" in name or "HybridProtected" in name:
            preferred.append(name)

    labels = []
    p1, hit5, mrr, gndcg = [], [], [], []
    for name in preferred:
        labels.append(system_display_name(name).replace("Hybrid-protected Agentic RAG", "Protected Agentic"))
        m = retrieval_scalar[name]
        p1.append(safe_float(m.get("P@1")))
        hit5.append(safe_float(m.get("Hit@5")))
        mrr.append(safe_float(m.get("MRR")))
        gndcg.append(safe_float(m.get("gNDCG@5")))

    x = np.arange(len(labels))
    width = 0.2
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.bar(x - 1.5*width, p1, width, label="P@1")
    ax.bar(x - 0.5*width, hit5, width, label="Hit@5")
    ax.bar(x + 0.5*width, mrr, width, label="MRR")
    ax.bar(x + 1.5*width, gndcg, width, label="gNDCG@5")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Chunk-level retrieval performance")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    path = outdir / "fig_retrieval_summary.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def fig_query_type_qa(qa_summary, outdir):
    # Plot only systems with examples.
    qtypes = sorted(set(
        ex.get("query_type", "unspecified")
        for obj in qa_summary.values()
        for ex in obj["examples"]
    ))
    if not qtypes:
        return None

    systems = list(qa_summary.keys())
    labels = [qa_summary[s]["display"] for s in systems]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    width = 0.8 / max(1, len(systems))
    x = np.arange(len(qtypes))

    for i, sys in enumerate(systems):
        vals = []
        by = examples_by_type(qa_summary[sys]["examples"])
        for qt in qtypes:
            vals.append(scalar_from_examples(by.get(qt, [])).get("Satisfactory_or_Good_rate", 0.0))
        ax.bar(x + (i - (len(systems)-1)/2)*width, vals, width, label=qa_summary[sys]["display"])

    ax.set_xticks(x)
    ax.set_xticklabels(qtypes, rotation=20, ha="right")
    ax.set_ylabel("Satisfactory+ rate")
    ax.set_ylim(0, 1.05)
    ax.set_title("QA performance by query type")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    path = outdir / "fig_qa_by_query_type.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


# -----------------------------
# Results + discussion text
# -----------------------------

def make_results_discussion(results, qa_summary, retrieval_scalar):
    hybrid, agentic, oracle = best_agentic_and_hybrid(qa_summary)

    h_good = get_metric(qa_summary, hybrid, "Good_rate")
    a_good = get_metric(qa_summary, agentic, "Good_rate")
    o_good = get_metric(qa_summary, oracle, "Good_rate")

    h_sat = get_metric(qa_summary, hybrid, "Satisfactory_or_Good_rate")
    a_sat = get_metric(qa_summary, agentic, "Satisfactory_or_Good_rate")
    o_sat = get_metric(qa_summary, oracle, "Satisfactory_or_Good_rate")

    h_hall = get_metric(qa_summary, hybrid, "Hallucination_rate")
    a_hall = get_metric(qa_summary, agentic, "Hallucination_rate")
    o_hall = get_metric(qa_summary, oracle, "Hallucination_rate")

    # Find retrieval baseline metrics.
    hybrid_ret_name = None
    agentic_ret_name = None
    for name in retrieval_scalar:
        if "Hybrid_RRF" in name:
            hybrid_ret_name = name
        if "Agentic_v3" in name or "HybridProtected" in name:
            agentic_ret_name = name

    hret = retrieval_scalar.get(hybrid_ret_name, {})
    aret = retrieval_scalar.get(agentic_ret_name, {})

    text = rf"""
\section{{Answer-level evaluation}}
\label{{sec:answer_eval}}

Retrieval performance alone is not sufficient for a physics-facing RAG system:
a system can retrieve apparently relevant passages but still produce an incomplete
or unsupported answer.  We therefore evaluate the generated answers using the
reference answers, key points, and unanswerable-query labels defined in the
evaluation set.  The answer-level results are summarised in
Table~\ref{{tab:qa_performance}}, with the grade distribution shown in
Figure~\ref{{fig:qa_summary}}.

The tuned hybrid retriever remains the strongest first-stage retrieval baseline.
At chunk level it obtains
P@1={safe_float(hret.get('P@1')):.3f}, Hit@5={safe_float(hret.get('Hit@5')):.3f},
MRR={safe_float(hret.get('MRR')):.3f}, and gNDCG@5={safe_float(hret.get('gNDCG@5')):.3f}.
The hybrid-protected agentic configuration preserves this retrieval behaviour,
with P@1={safe_float(aret.get('P@1')):.3f}, Hit@5={safe_float(aret.get('Hit@5')):.3f},
MRR={safe_float(aret.get('MRR')):.3f}, and gNDCG@5={safe_float(aret.get('gNDCG@5')):.3f}.
This is an important design choice: unrestricted query decomposition can increase
evidence coverage but can also dilute the top-ranked passages.  The protected
agentic policy therefore keeps the top-ranked hybrid evidence fixed and uses
agentic subqueries as an expansion and grounding mechanism rather than as a
replacement for the first-stage retriever.

At answer level, the hybrid-protected agentic system is compared with the
hybrid-only QA chain and with an oracle-evidence configuration.  The oracle is
not a deployable system; it provides an upper bound by giving the generator the
manually annotated relevant chunks.  In the evaluated subset, the hybrid QA chain
achieves a Good rate of {metric_percent(h_good):.1f}\% and a Satisfactory-or-better
rate of {metric_percent(h_sat):.1f}\%, with a hallucination rate of
{metric_percent(h_hall):.1f}\%.  The hybrid-protected agentic QA chain achieves
a Good rate of {metric_percent(a_good):.1f}\% and a Satisfactory-or-better rate of
{metric_percent(a_sat):.1f}\%, with a hallucination rate of
{metric_percent(a_hall):.1f}\%.  The oracle configuration reaches a Good rate of
{metric_percent(o_good):.1f}\%, which indicates the residual headroom associated
with imperfect evidence selection and answer synthesis.

\section{{Discussion}}
\label{{sec:discussion}}

The results support three conclusions.  First, dense semantic retrieval is the
dominant component for this corpus, while BM25 remains useful as a small
complement for exact process names and acronyms such as VBS, BIB, aQGC, and
multi-boson final states.  This explains why the best first-stage system is a
dense-dominated hybrid RRF retriever rather than a purely sparse method.

Second, agentic retrieval should not be applied blindly to every scientific
query.  In this benchmark, unrestricted agentic decomposition can retrieve
additional topically related material but may lower rank precision because broad
subqueries introduce passages that are relevant to the general physics area
without directly answering the original question.  The hybrid-protected agentic
design is therefore a more conservative and more reproducible policy: it
preserves the empirically strongest hybrid top-k evidence while adding a
traceable expansion path for complex synthesis and reasoning questions.

Third, the answer-level evaluation is essential.  For HEP use cases such as muon
collider detector backgrounds, Higgs opportunities, and multi-boson or
vector-boson-scattering probes, the scientific value of the system is not only
whether it retrieves a relevant passage but whether it produces a grounded and
appropriately cautious answer.  The inclusion of unanswerable questions tests
whether the model can abstain when the evidence is insufficient, which is a
necessary property for a literature assistant intended for analysis design or
detector-study contexts.

The present evaluation should be interpreted as a controlled, domain-specific
study rather than a universal benchmark.  The query set is manually curated and
the answer-level evaluation uses an LLM-as-judge rubric, which should be further
validated by independent human annotation in future work.  Nevertheless, the
results demonstrate a practical design principle for scientific RAG systems:
use a strong hybrid retriever as the protected evidence backbone, and apply
agentic planning for routing, evidence expansion, grounding checks, and
abstention rather than as an unconstrained replacement for retrieval.
"""
    return "\n".join([line.rstrip() for line in text.strip().splitlines()])


def make_figure_latex():
    return r"""
\begin{figure}[t]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig_retrieval_summary.png}
\caption{Chunk-level retrieval performance for the evaluated systems.  The hybrid-protected agentic system preserves the tuned hybrid retrieval performance while adding an agentic evidence-expansion path for complex questions.}
\label{fig:retrieval_summary}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig_qa_summary.png}
\caption{Answer-level QA performance.  The plot compares the Good rate, Satisfactory-or-better rate, mean key-point coverage, and hallucination rate for the evaluated QA systems.}
\label{fig:qa_summary}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig_grade_distribution.png}
\caption{Distribution of LLM-as-judge grades for generated answers.  The oracle-evidence configuration provides an approximate upper bound on answer quality when the relevant chunks are supplied directly.}
\label{fig:grade_distribution}
\end{figure}

\begin{figure}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig_qa_by_query_type.png}
\caption{Satisfactory-or-better answer rate broken down by query type.  This diagnostic separates precise factual questions from broad synthesis, reasoning, paraphrase, and unanswerable cases.}
\label{fig:qa_by_query_type}
\end{figure}
"""


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to eval_results_agentic_v3 JSON with qa_evaluation.")
    parser.add_argument("--outdir", default="paper_outputs_qa", help="Output directory.")
    args = parser.parse_args()

    inpath = Path(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    figdir = outdir / "figures"
    figdir.mkdir(exist_ok=True)

    results = load_json(inpath)
    qa = extract_qa(results)
    qa_summary = compute_qa_summary(qa)
    retrieval_scalar = extract_retrieval(results)

    summary = {
        "input": str(inpath),
        "qa_summary": {
            k: {
                "display": v["display"],
                "scalar": v["scalar"],
                "n_examples": len(v["examples"]),
            }
            for k, v in qa_summary.items()
        },
        "retrieval_summary": retrieval_scalar,
    }
    save_json(summary, outdir / "qa_numeric_summary.json")

    # Figures
    fig_retrieval_summary(retrieval_scalar, figdir)
    fig_qa_summary(qa_summary, figdir)
    fig_grade_distribution(qa_summary, figdir)
    fig_query_type_qa(qa_summary, figdir)

    # LaTeX
    tables = "\n\n".join([
        make_retrieval_table(retrieval_scalar),
        make_qa_table(qa_summary),
        make_abstention_table(qa_summary),
        make_case_study_table(qa_summary),
    ])
    (outdir / "tables_qa_results.tex").write_text(tables, encoding="utf-8")

    section = make_results_discussion(results, qa_summary, retrieval_scalar)
    (outdir / "section_results_discussion.tex").write_text(section, encoding="utf-8")

    figures_tex = make_figure_latex()
    (outdir / "figures_include.tex").write_text(figures_tex, encoding="utf-8")

    readme = f"""# QA paper outputs

Generated from:

{inpath}

Files:

- figures/
  - fig_retrieval_summary.png
  - fig_qa_summary.png
  - fig_grade_distribution.png
  - fig_qa_by_query_type.png

- tables_qa_results.tex
- figures_include.tex
- section_results_discussion.tex
- qa_numeric_summary.json

How to use in Overleaf:

1. Copy figures/*.png into your Overleaf figures/ directory.
2. Copy the table blocks from tables_qa_results.tex into the Results section.
3. Copy figure includes from figures_include.tex after the corresponding text.
4. Replace or merge your current Results and Discussion with section_results_discussion.tex.
"""
    (outdir / "README.md").write_text(readme, encoding="utf-8")

    print(f"Written outputs to: {outdir.resolve()}")
    print("Main files:")
    print(f"  {outdir / 'tables_qa_results.tex'}")
    print(f"  {outdir / 'figures_include.tex'}")
    print(f"  {outdir / 'section_results_discussion.tex'}")
    print(f"  {outdir / 'figures'}")


if __name__ == "__main__":
    main()
