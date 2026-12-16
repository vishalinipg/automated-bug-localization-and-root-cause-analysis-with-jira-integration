#!/usr/bin/env python3
"""
1. Inspect BeetleBox (train/test) parquet files via DuckDB and report verified Python/Java counts.
2. Run the public BLAZE (IEEE TSE 2025) baseline on stratified held-out locked_test Java & Python bugs
   (up to 5 per project across all 12 Java and 9 Python locked projects) and compare fairly.
"""
import json
import os
import sys
import time
from collections import Counter

import duckdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.baselines.blaze_runner import BlazeEmbedder
from src.datasets.loaders import (
    load_bugsinpy_bugs,
    load_defects4j_bugs,
    load_reports_cache,
    resolve_bug_candidates_and_gt,
)
from src.models.ranker import aggregate_metrics, compute_bug_metrics
from src.preprocessing.query_parser import parse_query


def inspect_beetlebox():
    out = {}
    for split_name in ("train", "test"):
        path = os.path.join(ROOT, "datasets", "beetlebox", f"{split_name}-00000-of-00001.parquet")
        df = duckdb.sql(f"SELECT * FROM read_parquet('{path}')").df()
        lang_counts = df["language"].value_counts().to_dict() if "language" in df.columns else {}
        proj_counts = df["repo_name"].nunique() if "repo_name" in df.columns else 0
        out[split_name] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "languages": {str(k): int(v) for k, v in lang_counts.items()},
            "n_repos": int(proj_counts),
        }
    with open(os.path.join(ROOT, "results", "beetlebox_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("BeetleBox audit:", json.dumps(out, indent=2), flush=True)


def stratified_sample(bugs, per_proj: int = 5):
    cnt = Counter()
    out = []
    for b in bugs:
        if cnt[b.project] < per_proj:
            out.append(b)
            cnt[b.project] += 1
    return out


def run_blaze_on_locked_test(per_proj: int = 5):
    d4j_root = os.path.join(ROOT, "datasets", "defects4j")
    bip_root = os.path.join(ROOT, "datasets", "BugsInPy")
    bip_repos = os.path.join(ROOT, "datasets", "bugsinpy_repos")
    out_dir = os.path.join(ROOT, "results")

    split = json.load(open(os.path.join(ROOT, "frozen_split.json"), encoding="utf-8"))
    reports_cache = load_reports_cache(os.path.join(ROOT, "datasets", "reports_cache.json"))

    test_java = load_defects4j_bugs(d4j_root, split["locked_test"]["java"], reports_cache)
    test_java_rep = stratified_sample([b for b in test_java if b.has_report_text], per_proj=per_proj)
    test_py = stratified_sample(load_bugsinpy_bugs(bip_root, bip_repos, split["locked_test"]["python"], reports_cache), per_proj=per_proj)

    print(f"BLAZE targets: java={len(test_java_rep)}, python={len(test_py)}", flush=True)
    t0 = time.perf_counter()
    blaze = BlazeEmbedder("bug-localization/BLAZE")
    print(f"Loaded BLAZE on {blaze.device} in {time.perf_counter() - t0:.1f}s", flush=True)

    results = {}
    for lang, bug_list in [("java", test_java_rep), ("python", test_py)]:
        rows = []
        t_lang = time.perf_counter()
        for idx, b in enumerate(bug_list):
            ok, _, file_chunks, _, gt_files, _ = resolve_bug_candidates_and_gt(
                b, d4j_root=d4j_root, bip_root=bip_root, extract_methods=False
            )
            if not ok:
                continue
            pq = parse_query(b.report_text, b.trace_text, b.language, include_test_shortcuts=False)
            qtxt = f"{pq.nl_text}\n{pq.trace_text}".strip()
            if not qtxt:
                continue
            scores = blaze.rank_chunks(qtxt, file_chunks)
            order = sorted(range(len(file_chunks)), key=lambda i: -scores[i])
            ranked = [file_chunks[i].file_path for i in order]
            m = compute_bug_metrics(ranked, gt_files)
            if m:
                rows.append({"bug_id": b.bug_id, "blaze_first": m["first"], "blaze_rr": m["rr"], "blaze_ap": m["ap"]})
            if (idx + 1) % 5 == 0:
                print(f"  BLAZE {lang}: {idx+1}/{len(bug_list)} (cache={len(blaze._cache)})", flush=True)
        if rows:
            agg = aggregate_metrics(rows, "blaze")
            agg["runtime_sec"] = round(time.perf_counter() - t_lang, 2)
            agg["device"] = blaze.device
            results[lang] = {"summary": agg, "per_bug": rows}
            print(f"BLAZE ({lang}): {agg}", flush=True)

    with open(os.path.join(out_dir, "blaze_baseline_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    inspect_beetlebox()
    run_blaze_on_locked_test(per_proj=5)
