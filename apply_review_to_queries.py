#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
apply_review_to_queries.py

Purpose
-------
After manually filling retrieval_candidate_review.csv, this script writes a corrected
queries_eval_v4_relabelled.json with updated graded relevance labels.

Input CSV column:
ASSIGN_RELEVANCE_0_1_2_3

Usage
-----
python apply_review_to_queries.py \
  --query_file data/eval/queries_eval_v4_jinst_60.json \
  --review_csv data/eval/chunk_truth_audit/retrieval_candidate_review.csv \
  --output data/eval/queries_eval_v4_jinst_60_relabelled.json
"""

import csv
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def flatten_index(query_data):
    mapping = {}
    for set_name, rows in query_data.items():
        for i, item in enumerate(rows):
            mapping[(set_name, i)] = item
    return mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query_file", required=True)
    parser.add_argument("--review_csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--keep_old_gold", action="store_true")
    args = parser.parse_args()

    query_data = load_json(args.query_file)
    mapping = flatten_index(query_data)

    new_rel: Dict[tuple, Dict[int, int]] = {}

    # Optionally start from old relevance
    if args.keep_old_gold:
        for key, item in mapping.items():
            rel = {}
            if "relevance" in item:
                rel.update({int(k): int(v) for k, v in item["relevance"].items() if int(v) > 0})
            else:
                rel.update({int(cid): 3 for cid in item.get("relevant_chunk_ids", [])})
            new_rel[key] = rel

    with open(args.review_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            set_name = row["set"]
            qidx = int(row["query_index"])
            key = (set_name, qidx)
            if key not in mapping:
                continue

            grade_raw = str(row.get("ASSIGN_RELEVANCE_0_1_2_3", "")).strip()
            if grade_raw == "":
                continue

            try:
                grade = int(float(grade_raw))
            except Exception:
                continue

            if grade < 0 or grade > 3:
                continue

            cid = int(row["candidate_chunk_id"])
            new_rel.setdefault(key, {})

            if grade > 0:
                new_rel[key][cid] = grade
            else:
                # explicit 0 removes old label if present
                new_rel[key].pop(cid, None)

    n_updated = 0
    for key, rel in new_rel.items():
        item = mapping[key]
        if item.get("query_type") == "unanswerable":
            item["relevance"] = {}
            item["relevant_chunk_ids"] = []
            continue

        item["relevance"] = {str(k): int(v) for k, v in sorted(rel.items()) if int(v) > 0}
        item["relevant_chunk_ids"] = [int(k) for k in sorted(rel.keys()) if int(rel[k]) > 0]
        n_updated += 1

    save_json(query_data, args.output)

    print(json.dumps({
        "input_query_file": args.query_file,
        "review_csv": args.review_csv,
        "output": args.output,
        "n_updated_queries": n_updated,
        "keep_old_gold": args.keep_old_gold
    }, indent=2))


if __name__ == "__main__":
    main()

