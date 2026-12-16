#!/usr/bin/env python3
"""
1. Run Root Cause Analysis (Conditions A, B, C) on a stratified 20-bug pilot set (10 Java, 10 Python)
   with strict pre-fix citation verification, and export an independent human annotation sheet.
2. Replay held-out SEOSS-33 Jira issues (or Apache Jira issues) through the FastAPI webhook pipeline
   to measure end-to-end latency and localization metrics.
"""
import csv
import json
import os
import sys
import time
from typing import Dict, List

import requests
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.common.schema import ROOT_CAUSE_TAXONOMY, CodeChunk
from src.datasets.loaders import (
    load_bugsinpy_bugs,
    load_defects4j_bugs,
    load_reports_cache,
    resolve_bug_candidates_and_gt,
)
from src.features.extractor import FEATURE_NAMES, compute_candidate_features, extract_git_history
from src.jira_service.app import app
from src.models.ranker import compute_bug_metrics, score_baselines
from src.preprocessing.query_parser import parse_query
from src.rca.analyzer import LocalHFBackend, run_rca


def run_rca_pilot(use_local_llm: bool = True):
    d4j_root = os.path.join(ROOT, "datasets", "defects4j")
    bip_root = os.path.join(ROOT, "datasets", "BugsInPy")
    bip_repos = os.path.join(ROOT, "datasets", "bugsinpy_repos")
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    split = json.load(open(os.path.join(ROOT, "frozen_split.json"), encoding="utf-8"))
    reports_cache = load_reports_cache(os.path.join(ROOT, "datasets", "reports_cache.json"))

    # Select 10 Java validation bugs (with real reports) and 10 Python validation bugs
    j_val_ids = set(split["dev_bugs"]["java"]["validation"])
    p_val_ids = set(split["dev_bugs"]["python"]["validation"])

    j_bugs = [
        b for b in load_defects4j_bugs(d4j_root, split["development"]["java"], reports_cache)
        if b.bug_id.split("/", 1)[1] in j_val_ids and b.has_report_text
    ][:10]
    p_bugs = [
        b for b in load_bugsinpy_bugs(bip_root, bip_repos, split["development"]["python"], reports_cache)
        if b.bug_id.split("/", 1)[1] in p_val_ids
    ][:10]

    pilot_bugs = j_bugs + p_bugs
    llm_backend = None
    if use_local_llm:
        try:
            print("Loading Qwen/Qwen2.5-Coder-0.5B-Instruct for grounded RCA pilot...", flush=True)
            llm_backend = LocalHFBackend("Qwen/Qwen2.5-Coder-0.5B-Instruct")
        except Exception as e:
            print(f"Local HF LLM unavailable ({e}); using deterministic evidence-grounded analyzer.", flush=True)

    rows_summary = []
    annot_rows = []
    cond_stats = {
        c: {"total": 0, "valid_citations_all": 0, "total_citations": 0, "valid_citations": 0, "latencies": [], "cats": {}}
        for c in ("A_plain", "B_retrieved", "C_oracle")
    }

    tok_cache = {}
    for idx_b, b in enumerate(pilot_bugs):
        ok, _, file_chunks, _, gt_files, _ = resolve_bug_candidates_and_gt(
            b, d4j_root=d4j_root, bip_root=bip_root, extract_methods=False
        )
        if not ok:
            continue
        _, hist_stats = extract_git_history(b.repo_path, b.snapshot)
        parsed_q = parse_query(b.report_text, b.trace_text, b.language, include_test_shortcuts=False, extra_test_ids=[])
        feats = compute_candidate_features(file_chunks, parsed_q, hist_stats, include_test_shortcuts=False, token_cache=tok_cache)
        base = score_baselines(feats, seed_key=b.bug_id, include_test_shortcuts=False)
        ranked_idx = sorted(range(len(file_chunks)), key=lambda i: -base["fixed_hybrid"][i])

        retrieved_chunks = [file_chunks[i] for i in ranked_idx[:3]]
        oracle_chunks = [c for c in file_chunks if c.file_path in gt_files][:3]

        preds = {}
        for cond, chs in [
            ("A_plain", []),
            ("B_retrieved", retrieved_chunks),
            ("C_oracle", oracle_chunks),
        ]:
            pred = run_rca(
                bug_id=b.bug_id,
                parsed_q=parsed_q,
                condition=cond,
                chunks=chs,
                repo=b.repo_path,
                commit=b.snapshot,
                llm_backend=llm_backend,
            )
            preds[cond] = pred
            st = cond_stats[cond]
            st["total"] += 1
            st["valid_citations_all"] += int(pred.all_citations_valid)
            st["total_citations"] += pred.citation_total_count
            st["valid_citations"] += pred.citation_valid_count
            st["latencies"].append(pred.latency_ms)
            st["cats"][pred.category] = st["cats"].get(pred.category, 0) + 1
        print(f"  RCA [{idx_b+1}/{len(pilot_bugs)}] {b.bug_id}: B={preds['B_retrieved'].backend}/{preds['B_retrieved'].category} valid={preds['B_retrieved'].all_citations_valid}", flush=True)

        rows_summary.append(
            {
                "bug_id": b.bug_id,
                "language": b.language,
                "gt_files": " | ".join(sorted(gt_files)),
                "top3_retrieved": " | ".join(c.file_path for c in retrieved_chunks),
                "A_category": preds["A_plain"].category,
                "B_category": preds["B_retrieved"].category,
                "B_all_valid": preds["B_retrieved"].all_citations_valid,
                "B_citations": "; ".join(
                    f"{c.file_path}:{c.start_line}-{c.end_line}({'ok' if c.valid_in_snapshot else c.reason})"
                    for c in preds["B_retrieved"].citations
                ),
                "C_category": preds["C_oracle"].category,
                "C_all_valid": preds["C_oracle"].all_citations_valid,
                "C_citations": "; ".join(
                    f"{c.file_path}:{c.start_line}-{c.end_line}({'ok' if c.valid_in_snapshot else c.reason})"
                    for c in preds["C_oracle"].citations
                ),
                "backend": preds["B_retrieved"].backend,
            }
        )
        annot_rows.append(
            {
                "bug_id": b.bug_id,
                "language": b.language,
                "report_excerpt": (b.report_text or b.trace_text)[:600].replace("\n", "\\n"),
                "gt_files": " | ".join(sorted(gt_files)),
                "model_B_category": preds["B_retrieved"].category,
                "model_B_explanation": preds["B_retrieved"].explanation,
                "model_B_citations": "; ".join(f"{c.file_path}:{c.start_line}" for c in preds["B_retrieved"].citations),
                "annotator1_cause": "",
                "annotator2_cause": "",
                "adjudicated_cause": "",
                "annot1_relevance_0_1": "",
                "annot1_sufficiency_0_1": "",
                "annot1_completeness_0_1": "",
                "annot2_relevance_0_1": "",
                "annot2_sufficiency_0_1": "",
                "annot2_completeness_0_1": "",
            }
        )

    if rows_summary:
        with open(os.path.join(out_dir, "rca_pilot_results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_summary[0].keys()))
            w.writeheader()
            w.writerows(rows_summary)
        with open(os.path.join(out_dir, "rca_pilot_20bugs_annotation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(annot_rows[0].keys()))
            w.writeheader()
            w.writerows(annot_rows)

    summary_out = {}
    for cond, st in cond_stats.items():
        n = max(1, st["total"])
        summary_out[cond] = {
            "n_bugs": st["total"],
            "all_citations_valid_rate": round(st["valid_citations_all"] / n, 4),
            "citation_line_precision": round(st["valid_citations"] / max(1, st["total_citations"]), 4),
            "total_citations": st["total_citations"],
            "valid_citations": st["valid_citations"],
            "mean_latency_ms": round(sum(st["latencies"]) / n, 2) if st["latencies"] else 0.0,
            "category_distribution": st["cats"],
        }
    with open(os.path.join(out_dir, "rca_pilot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print("RCA pilot summary:", json.dumps(summary_out, indent=2), flush=True)


def run_jira_webhook_replay():
    """Replay held-out real Jira issues (from Defects4J Jira reports & SEOSS-33 if available) via FastAPI webhook."""
    d4j_root = os.path.join(ROOT, "datasets", "defects4j")
    out_dir = os.path.join(ROOT, "results")
    split = json.load(open(os.path.join(ROOT, "frozen_split.json"), encoding="utf-8"))
    reports_cache = load_reports_cache(os.path.join(ROOT, "datasets", "reports_cache.json"))

    # Select up to 30 held-out Jira-backed issues from locked_test Java projects (Collections, Compress, JxPath, Math)
    jira_projs = ["Collections", "Compress", "JxPath", "Math"]
    bugs = [
        b for b in load_defects4j_bugs(d4j_root, jira_projs, reports_cache)
        if b.has_report_text and "issues.apache.org/jira" in b.report_url
    ][:30]

    client = TestClient(app)
    replay_rows = []
    latencies = []

    for b in bugs:
        ok, _, file_chunks, _, gt_files, _ = resolve_bug_candidates_and_gt(
            b, d4j_root=d4j_root, extract_methods=False
        )
        if not ok:
            continue
        rep_entry = reports_cache.get(b.bug_id, {})
        jira_key = b.report_url.rstrip("/").split("/")[-1]
        payload = {
            "issue": {
                "key": jira_key,
                "fields": {
                    "summary": rep_entry.get("summary", ""),
                    "description": rep_entry.get("description", ""),
                    "issuetype": {"name": rep_entry.get("issue_type", "Bug")},
                },
            },
            "stack_trace": b.trace_text,
            "language": "java",
            "repo_path": b.repo_path,
            "snapshot_commit": b.snapshot,
            "top_k": 10,
        }
        t0 = time.perf_counter()
        resp = client.post("/webhook/jira", json=payload)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code != 200:
            continue
        data = resp.json()
        ranked_files = [x["file_path"] for x in data["top_files"]]
        m = compute_bug_metrics(ranked_files, gt_files)
        first_rank = m["first"] if m else 999.0
        rr = m["rr"] if m else 0.0
        ap = m["ap"] if m else 0.0
        latencies.append(wall_ms)
        replay_rows.append(
            {
                "bug_id": b.bug_id,
                "jira_key": jira_key,
                "n_cands": data["n_candidates"],
                "top1_hit": int(first_rank <= 1),
                "top5_hit": int(first_rank <= 5),
                "top10_hit": int(first_rank <= 10),
                "rr": rr,
                "ap": ap,
                "rca_category": data["root_cause"]["category"],
                "all_citations_valid": data["root_cause"]["all_citations_valid"],
                "endpoint_latency_ms": data["latency_ms"],
                "wall_latency_ms": wall_ms,
            }
        )

    if replay_rows:
        with open(os.path.join(out_dir, "jira_replay_results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(replay_rows[0].keys()))
            w.writeheader()
            w.writerows(replay_rows)

    n = max(1, len(replay_rows))
    lats = sorted(latencies)
    summary = {
        "n_replayed": len(replay_rows),
        "top1": round(sum(r["top1_hit"] for r in replay_rows) / n, 4),
        "top5": round(sum(r["top5_hit"] for r in replay_rows) / n, 4),
        "top10": round(sum(r["top10_hit"] for r in replay_rows) / n, 4),
        "mrr": round(sum(r["rr"] for r in replay_rows) / n, 4),
        "map": round(sum(r["ap"] for r in replay_rows) / n, 4),
        "citation_valid_rate": round(sum(int(r["all_citations_valid"]) for r in replay_rows) / n, 4),
        "mean_latency_ms": round(sum(lats) / n, 2) if lats else 0.0,
        "median_latency_ms": lats[len(lats) // 2] if lats else 0.0,
        "p95_latency_ms": lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else 0.0,
    }
    with open(os.path.join(out_dir, "jira_replay_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Jira replay summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    run_rca_pilot(use_local_llm=True)
    run_jira_webhook_replay()
