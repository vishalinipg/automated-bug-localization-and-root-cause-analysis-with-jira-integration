#!/usr/bin/env python3
"""
Leakage-controlled cross-language localization experiments:
1. Tree-sitter AST chunking + pre-fix feature extraction on frozen_split.json (dev + locked_test)
2. Within-language, framework-generalization, and zero-shot cross-language LambdaRank
3. With-shortcut vs. without-shortcut diagnostics, real bug-report evaluation, and method-level eval
4. Feature-group ablation study + paired Wilcoxon/Holm/bootstrap significance tests
"""
import argparse
import csv
import json
import os
import pickle
import random
import sys
import time
from collections import Counter
from typing import Dict, List, Set, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.common.schema import BugInstance
from src.datasets.loaders import (
    load_bugsinpy_bugs,
    load_defects4j_bugs,
    load_reports_cache,
    resolve_bug_candidates_and_gt,
)
from src.features.extractor import (
    FEATURE_NAMES,
    NO_SHORTCUT_FEATURES,
    compute_candidate_features,
    extract_git_history,
)
from src.models.ranker import (
    aggregate_metrics,
    compute_bug_metrics,
    holm_bonferroni,
    paired_wilcoxon_bootstrap,
    sample_training_candidates,
    score_baselines,
    train_lambdarank,
)
from src.preprocessing.query_parser import parse_query

FEAT_IDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def feats_to_matrix(feats: List[Dict[str, float]]) -> np.ndarray:
    return np.array([[row[c] for c in FEATURE_NAMES] for row in feats], dtype=np.float32)


def matrix_to_dicts(mat: np.ndarray) -> List[Dict[str, float]]:
    return [{c: float(row[j]) for j, c in enumerate(FEATURE_NAMES)} for row in mat]


def build_bug_record(
    bug: BugInstance,
    d4j_root: str,
    bip_root: str,
    include_test_shortcuts: bool,
    query_mode: str = "default",
    extract_methods: bool = True,
    ast_cache: Dict = None,
    hist_cache: Dict = None,
    token_cache: Dict = None,
) -> Tuple[bool, str, Dict]:
    """Extract compact float32 features and ground-truth labels for one bug without leakage."""
    ok, reason, file_chunks, method_chunks, gt_files, gt_methods = resolve_bug_candidates_and_gt(
        bug, d4j_root=d4j_root, bip_root=bip_root, extract_methods=extract_methods, ast_cache=ast_cache
    )
    if not ok:
        return False, reason, {}

    hkey = f"{bug.repo_path}@{bug.snapshot}"
    if hist_cache is not None and hkey in hist_cache:
        ts, hist_stats = hist_cache[hkey]
    else:
        ts, hist_stats = extract_git_history(bug.repo_path, bug.snapshot)
        if hist_cache is not None:
            hist_cache[hkey] = (ts, hist_stats)

    if query_mode == "report_only":
        rep, tr = bug.report_text, ""
    elif query_mode == "trace_only":
        rep, tr = "", bug.trace_text
    else:
        rep, tr = bug.report_text, bug.trace_text

    parsed_q = parse_query(
        rep,
        tr,
        bug.language,
        include_test_shortcuts=include_test_shortcuts,
        extra_test_ids=bug.test_identifiers if include_test_shortcuts else [],
    )
    if not parsed_q.raw_text.strip() and not parsed_q.nl_text.strip():
        return False, "empty_query", {}

    file_feats = compute_candidate_features(
        file_chunks, parsed_q, hist_stats, include_test_shortcuts=include_test_shortcuts, token_cache=token_cache
    )
    file_ids = [c.chunk_id for c in file_chunks]
    file_labels = np.array([2 if cid in gt_files else 0 for cid in file_ids], dtype=np.int8)

    rec = {
        "bug_id": bug.bug_id,
        "dataset": bug.dataset,
        "language": bug.language,
        "project": bug.project,
        "ts": ts,
        "has_report_text": int(bug.has_report_text),
        "has_trace": int(bool(parsed_q.frames)),
        "n_file_cands": len(file_chunks),
        "n_gt_files": len(gt_files),
        "file_ids": file_ids,
        "gt_files": sorted(gt_files),
        "file_mat": feats_to_matrix(file_feats),
        "file_labels": file_labels,
        "method_ids": [],
        "gt_methods": [],
        "method_mat": None,
        "method_labels": None,
    }

    if extract_methods and gt_methods and method_chunks:
        # Rank methods within top-30 BM25/trace/history candidate files + gt files so method pool is tractable & realistic
        # Wait: evaluate over ALL methods in candidate files for small/medium repos (<3000 methods), or top-30 files if huge
        if len(method_chunks) > 2500:
            # Keep top-35 files by hybrid score + any gt_files (for training) — wait: to avoid GT leakage at test time,
            # use ONLY unsupervised file pre-filter (top-40 files by bm25+trace+history); skip bug from method eval if GT file missed top-40
            base_f = score_baselines(file_feats, seed_key=bug.bug_id, include_test_shortcuts=include_test_shortcuts)
            top_f_idx = sorted(range(len(file_chunks)), key=lambda i: -base_f["fixed_hybrid"][i])[:40]
            kept_files = {file_chunks[i].file_path for i in top_f_idx}
            kept_methods = [m for m in method_chunks if m.file_path in kept_files]
        else:
            kept_methods = method_chunks

        kept_gt_methods = [m.chunk_id for m in kept_methods if m.chunk_id in gt_methods]
        if kept_gt_methods:
            m_feats = compute_candidate_features(
                kept_methods, parsed_q, hist_stats, include_test_shortcuts=include_test_shortcuts, token_cache=token_cache
            )
            m_ids = [m.chunk_id for m in kept_methods]
            m_labels = np.array(
                [3 if m.chunk_id in gt_methods else (1 if m.file_path in gt_files else 0) for m in kept_methods],
                dtype=np.int8,
            )
            rec["method_ids"] = m_ids
            rec["gt_methods"] = sorted(kept_gt_methods)
            rec["method_mat"] = feats_to_matrix(m_feats)
            rec["method_labels"] = m_labels

    return True, "ok", rec


def prepare_ltr_dataset(
    records: List[Dict],
    feature_cols: List[str],
    granularity: str = "file",
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    X_parts, y_parts, groups = [], [], []
    col_indices = [FEAT_IDX[c] for c in feature_cols]
    id_key = "file_ids" if granularity == "file" else "method_ids"
    mat_key = "file_mat" if granularity == "file" else "method_mat"
    lbl_key = "file_labels" if granularity == "file" else "method_labels"

    for i, r in enumerate(records):
        ids = r.get(id_key, [])
        mat = r.get(mat_key)
        lbls = r.get(lbl_key)
        if not ids or mat is None or lbls is None or not np.any(lbls > 0):
            continue
        feats_dicts = matrix_to_dicts(mat)
        sel_idx, sel_lbls = sample_training_candidates(
            ids, feats_dicts, lbls.tolist(), hard_neg_ratio=10, rand_neg_ratio=10, seed=seed + i
        )
        if not sel_idx:
            continue
        sub = mat[np.array(sel_idx)][:, col_indices].astype(float)
        X_parts.append(sub)
        y_parts.append(np.array(sel_lbls, dtype=int))
        groups.append(len(sel_idx))

    if not X_parts:
        return np.zeros((0, len(feature_cols))), np.zeros((0,), dtype=int), []
    return np.vstack(X_parts), np.concatenate(y_parts), groups


def evaluate_records(
    records: List[Dict],
    feature_cols: List[str],
    models: Dict[str, object],
    include_test_shortcuts: bool,
    granularity: str = "file",
) -> Tuple[List[Dict], Dict]:
    col_indices = [FEAT_IDX[c] for c in feature_cols]
    id_key = "file_ids" if granularity == "file" else "method_ids"
    mat_key = "file_mat" if granularity == "file" else "method_mat"
    gt_key = "gt_files" if granularity == "file" else "gt_methods"

    per_bug_rows: List[Dict] = []
    for r in records:
        ids = r.get(id_key, [])
        mat = r.get(mat_key)
        gt = set(r.get(gt_key, []))
        if not ids or mat is None or not gt:
            continue

        feats_dicts = matrix_to_dicts(mat)
        scores_map = score_baselines(feats_dicts, seed_key=r["bug_id"], include_test_shortcuts=include_test_shortcuts)
        X = mat[:, col_indices].astype(float)
        for mname, model in models.items():
            if model is not None:
                scores_map[mname] = model.predict(X).tolist()

        rng = random.Random(r["bug_id"])
        perm = list(range(len(ids)))
        rng.shuffle(perm)

        row_out = {
            "bug_id": r["bug_id"],
            "language": r["language"],
            "project": r["project"],
            "n_cands": len(ids),
            "n_gt": len(gt),
        }
        for ranker_name, sc in scores_map.items():
            order = sorted(perm, key=lambda idx: -sc[idx])
            m = compute_bug_metrics([ids[idx] for idx in order], gt)
            if m:
                row_out[f"{ranker_name}_first"] = m["first"]
                row_out[f"{ranker_name}_rr"] = m["rr"]
                row_out[f"{ranker_name}_ap"] = m["ap"]
        per_bug_rows.append(row_out)

    if not per_bug_rows:
        return [], {}

    rankers = [k.replace("_rr", "") for k in per_bug_rows[0] if k.endswith("_rr")]
    summary = {rk: aggregate_metrics(per_bug_rows, rk) for rk in rankers}

    tests = {}
    primary = "lambdarank_within" if "lambdarank_within" in rankers else (
        "lambdarank" if "lambdarank" in rankers else "fixed_hybrid"
    )
    comps = [rk for rk in rankers if rk != primary]
    if comps:
        raw_tests = {
            c: paired_wilcoxon_bootstrap(
                [row[f"{primary}_rr"] for row in per_bug_rows],
                [row[f"{c}_rr"] for row in per_bug_rows],
                seed=0,
            )
            for c in comps
        }
        adj = holm_bonferroni([t["p"] for t in raw_tests.values()])
        for (c, t), q in zip(raw_tests.items(), adj):
            t["p_holm"] = q
        tests = {"primary": primary, "comparisons": raw_tests}

    return per_bug_rows, {"metrics": summary, "significance": tests}


def run_ablation_suite(
    train_records: List[Dict],
    val_records: List[Dict],
    test_records: List[Dict],
    base_cols: List[str],
    include_test_shortcuts: bool,
    seed_tr: int = 42,
    seed_va: int = 43,
) -> Dict[str, Dict]:
    groups = {
        "full_model": [],
        "no_bm25_lexical": ["bm25_full", "bm25_nl", "bm25_ident"],
        "no_struct_ast": ["struct_class", "struct_method", "struct_comment"],
        "no_trace_exception": ["trace_inv_rank", "trace_exact_method", "exception_match", "trace_file_flag"],
        "no_history": ["hist_freq", "hist_fix_freq", "hist_recency", "hist_combined"],
        "no_size_density": ["size_log_loc", "code_density"],
    }
    ablation_out = {}
    for gname, drop_cols in groups.items():
        cols = [c for c in base_cols if c not in drop_cols]
        X_tr, y_tr, g_tr = prepare_ltr_dataset(train_records, cols, granularity="file", seed=seed_tr)
        X_va, y_va, g_va = prepare_ltr_dataset(val_records, cols, granularity="file", seed=seed_va)
        model = train_lambdarank(X_tr, y_tr, g_tr, X_va, y_va, g_va, seed=seed_tr)
        _, ev = evaluate_records(
            test_records, cols, {"lambdarank": model}, include_test_shortcuts=include_test_shortcuts, granularity="file"
        )
        ablation_out[gname] = ev.get("metrics", {}).get("lambdarank", {})
    return ablation_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_locked_per_proj", type=int, default=999)
    ap.add_argument("--skip_cache", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    d4j_root = os.path.join(ROOT, "datasets", "defects4j")
    bip_root = os.path.join(ROOT, "datasets", "BugsInPy")
    bip_repos = os.path.join(ROOT, "datasets", "bugsinpy_repos")
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    split = json.load(open(os.path.join(ROOT, "frozen_split.json"), encoding="utf-8"))
    reports_cache = load_reports_cache(os.path.join(ROOT, "datasets", "reports_cache.json"))

    dev_java = load_defects4j_bugs(d4j_root, split["development"]["java"], reports_cache)
    dev_py = load_bugsinpy_bugs(bip_root, bip_repos, split["development"]["python"], reports_cache)
    test_java = load_defects4j_bugs(d4j_root, split["locked_test"]["java"], reports_cache)
    test_py = load_bugsinpy_bugs(bip_root, bip_repos, split["locked_test"]["python"], reports_cache)

    print(f"Loaded bugs: dev_java={len(dev_java)}, dev_py={len(dev_py)}, test_java={len(test_java)}, test_py={len(test_py)}", flush=True)

    ast_cache = {}
    hist_cache = {}
    token_cache = {}
    all_experiments = {}

    for shortcut_flag, tag in [(True, "with_shortcuts"), (False, "no_shortcuts")]:
        cache_file = os.path.join(out_dir, f"records_cache_{tag}.pkl")
        if os.path.isfile(cache_file) and not args.skip_cache:
            print(f"[{tag}] Loading cached feature records from {cache_file}...", flush=True)
            cached = pickle.load(open(cache_file, "rb"))
            dev_records, test_records, excl_counts = cached["dev"], cached["test"], cached["excluded"]
        else:
            print(f"[{tag}] Extracting tree-sitter chunks + pre-fix features...", flush=True)
            dev_records, test_records = [], []
            excl_counts = Counter()

            for grp_name, bug_list, target_list in [
                ("dev_java", dev_java, dev_records),
                ("dev_py", dev_py, dev_records),
                ("test_java", test_java, test_records),
                ("test_py", test_py, test_records),
            ]:
                per_proj = Counter()
                lang = "java" if "java" in grp_name else "python"
                for idx_b, b in enumerate(bug_list):
                    if grp_name.startswith("test_") and per_proj[b.project] >= args.max_locked_per_proj:
                        continue
                    ok, reason, rec = build_bug_record(
                        b, d4j_root, bip_root, include_test_shortcuts=shortcut_flag,
                        extract_methods=True, ast_cache=ast_cache, hist_cache=hist_cache, token_cache=token_cache,
                    )
                    if ok:
                        target_list.append(rec)
                        per_proj[b.project] += 1
                    else:
                        excl_counts[f"{grp_name}:{reason}"] += 1
                    if (idx_b + 1) % 50 == 0:
                        print(f"  {grp_name} progress: {idx_b+1}/{len(bug_list)} (ast={len(ast_cache)}, tok={len(token_cache)})", flush=True)
                print(f"  {grp_name}: extracted={sum(1 for x in target_list if x['language']==lang)}", flush=True)

            with open(cache_file, "wb") as f:
                pickle.dump({"dev": dev_records, "test": test_records, "excluded": dict(excl_counts)}, f)

        feat_cols = FEATURE_NAMES if shortcut_flag else NO_SHORTCUT_FEATURES

        java_train_set = set(split["dev_bugs"]["java"]["train"])
        java_val_set = set(split["dev_bugs"]["java"]["validation"])
        py_train_set = set(split["dev_bugs"]["python"]["train"])
        py_val_set = set(split["dev_bugs"]["python"]["validation"])

        j_tr = [r for r in dev_records if r["language"] == "java" and r["bug_id"].split("/", 1)[1] in java_train_set]
        j_va = [r for r in dev_records if r["language"] == "java" and r["bug_id"].split("/", 1)[1] in java_val_set]
        p_tr = [r for r in dev_records if r["language"] == "python" and r["bug_id"].split("/", 1)[1] in py_train_set]
        p_va = [r for r in dev_records if r["language"] == "python" and r["bug_id"].split("/", 1)[1] in py_val_set]

        j_te = [r for r in test_records if r["language"] == "java"]
        p_te = [r for r in test_records if r["language"] == "python"]

        X_j_tr, y_j_tr, g_j_tr = prepare_ltr_dataset(j_tr, feat_cols, "file", seed=42)
        X_j_va, y_j_va, g_j_va = prepare_ltr_dataset(j_va, feat_cols, "file", seed=43)
        model_java = train_lambdarank(X_j_tr, y_j_tr, g_j_tr, X_j_va, y_j_va, g_j_va, seed=42)

        X_p_tr, y_p_tr, g_p_tr = prepare_ltr_dataset(p_tr, feat_cols, "file", seed=44)
        X_p_va, y_p_va, g_p_va = prepare_ltr_dataset(p_va, feat_cols, "file", seed=45)
        model_python = train_lambdarank(X_p_tr, y_p_tr, g_p_tr, X_p_va, y_p_va, g_p_va, seed=44)

        if shortcut_flag:
            with open(os.path.join(out_dir, "lambdarank_java.pkl"), "wb") as f:
                pickle.dump(model_java, f)
            with open(os.path.join(out_dir, "lambdarank_python.pkl"), "wb") as f:
                pickle.dump(model_python, f)

        _, res_j_val = evaluate_records(
            j_va, feat_cols, {"lambdarank_within": model_java, "lambdarank_zeroshot_from_py": model_python},
            include_test_shortcuts=shortcut_flag, granularity="file"
        )
        _, res_p_val = evaluate_records(
            p_va, feat_cols, {"lambdarank_within": model_python, "lambdarank_zeroshot_from_java": model_java},
            include_test_shortcuts=shortcut_flag, granularity="file"
        )
        rows_j_te, res_j_te = evaluate_records(
            j_te, feat_cols, {"lambdarank_within": model_java, "lambdarank_zeroshot_from_py": model_python},
            include_test_shortcuts=shortcut_flag, granularity="file"
        )
        rows_p_te, res_p_te = evaluate_records(
            p_te, feat_cols, {"lambdarank_within": model_python, "lambdarank_zeroshot_from_java": model_java},
            include_test_shortcuts=shortcut_flag, granularity="file"
        )

        # Method-level evaluation
        X_jm_tr, y_jm_tr, g_jm_tr = prepare_ltr_dataset(j_tr, feat_cols, "method", seed=52)
        X_jm_va, y_jm_va, g_jm_va = prepare_ltr_dataset(j_va, feat_cols, "method", seed=53)
        model_jm = train_lambdarank(X_jm_tr, y_jm_tr, g_jm_tr, X_jm_va, y_jm_va, g_jm_va, seed=52) if len(g_jm_tr) else None

        X_pm_tr, y_pm_tr, g_pm_tr = prepare_ltr_dataset(p_tr, feat_cols, "method", seed=54)
        X_pm_va, y_pm_va, g_pm_va = prepare_ltr_dataset(p_va, feat_cols, "method", seed=55)
        model_pm = train_lambdarank(X_pm_tr, y_pm_tr, g_pm_tr, X_pm_va, y_pm_va, g_pm_va, seed=54) if len(g_pm_tr) else None

        _, res_jm_te = evaluate_records(
            j_te, feat_cols, {"lambdarank_within": model_jm, "lambdarank_zeroshot_from_py": model_pm},
            include_test_shortcuts=shortcut_flag, granularity="method"
        )
        _, res_pm_te = evaluate_records(
            p_te, feat_cols, {"lambdarank_within": model_pm, "lambdarank_zeroshot_from_java": model_jm},
            include_test_shortcuts=shortcut_flag, granularity="method"
        )

        abl_java = run_ablation_suite(j_tr, j_va, j_te, feat_cols, shortcut_flag, seed_tr=42, seed_va=43)
        abl_py = run_ablation_suite(p_tr, p_va, p_te, feat_cols, shortcut_flag, seed_tr=44, seed_va=45)

        for lname, rlist in [("java", rows_j_te), ("python", rows_p_te)]:
            if rlist:
                with open(os.path.join(out_dir, f"locked_test_{lname}_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rlist[0].keys()))
                    w.writeheader()
                    w.writerows(rlist)

        all_experiments[tag] = {
            "counts": {
                "java_train": len(j_tr),
                "java_val": len(j_va),
                "java_locked_test": len(j_te),
                "python_train": len(p_tr),
                "python_val": len(p_va),
                "python_locked_test": len(p_te),
                "java_method_locked_test": res_jm_te.get("metrics", {}).get("bm25", {}).get("n", 0),
                "python_method_locked_test": res_pm_te.get("metrics", {}).get("bm25", {}).get("n", 0),
            },
            "excluded": excl_counts,
            "file_level": {
                "java_dev_val": res_j_val,
                "python_dev_val": res_p_val,
                "java_locked_test": res_j_te,
                "python_locked_test": res_p_te,
            },
            "method_level": {
                "java_locked_test": res_jm_te,
                "python_locked_test": res_pm_te,
            },
            "ablations_locked_test": {
                "java": abl_java,
                "python": abl_py,
            },
            "feature_importance": {
                "java": dict(zip(feat_cols, [int(x) for x in model_java.feature_importances_])),
                "python": dict(zip(feat_cols, [int(x) for x in model_python.feature_importances_])),
            },
        }

    # Real Bug Report evaluation on Defects4J bugs with fetched Jira/GitHub reports
    print("Running Real Bug Report evaluation on Defects4J locked_test bugs...", flush=True)
    real_rep_bugs = [b for b in test_java if b.has_report_text]
    dev_rep_bugs_tr = [b for b in dev_java if b.has_report_text and b.bug_id.split("/", 1)[1] in set(split["dev_bugs"]["java"]["train"])]
    dev_rep_bugs_va = [b for b in dev_java if b.has_report_text and b.bug_id.split("/", 1)[1] in set(split["dev_bugs"]["java"]["validation"])]

    real_report_results = {}
    for qmode in ["report_only", "trace_only", "report_plus_trace"]:
        tr_recs, va_recs, te_recs = [], [], []
        for b in dev_rep_bugs_tr:
            ok, _, rec = build_bug_record(b, d4j_root, bip_root, include_test_shortcuts=False, query_mode=qmode, extract_methods=False, ast_cache=ast_cache, hist_cache=hist_cache, token_cache=token_cache)
            if ok: tr_recs.append(rec)
        for b in dev_rep_bugs_va:
            ok, _, rec = build_bug_record(b, d4j_root, bip_root, include_test_shortcuts=False, query_mode=qmode, extract_methods=False, ast_cache=ast_cache, hist_cache=hist_cache, token_cache=token_cache)
            if ok: va_recs.append(rec)
        for b in real_rep_bugs:
            ok, _, rec = build_bug_record(b, d4j_root, bip_root, include_test_shortcuts=False, query_mode=qmode, extract_methods=False, ast_cache=ast_cache, hist_cache=hist_cache, token_cache=token_cache)
            if ok: te_recs.append(rec)
        if tr_recs and va_recs and te_recs:
            X_tr, y_tr, g_tr = prepare_ltr_dataset(tr_recs, NO_SHORTCUT_FEATURES, "file", seed=61)
            X_va, y_va, g_va = prepare_ltr_dataset(va_recs, NO_SHORTCUT_FEATURES, "file", seed=62)
            m = train_lambdarank(X_tr, y_tr, g_tr, X_va, y_va, g_va, seed=61)
            _, ev = evaluate_records(te_recs, NO_SHORTCUT_FEATURES, {"lambdarank": m}, include_test_shortcuts=False, granularity="file")
            real_report_results[qmode] = {"n_train": len(tr_recs), "n_val": len(va_recs), "n_test": len(te_recs), "eval": ev}

    all_experiments["defects4j_real_reports_no_shortcuts"] = real_report_results

    blaze_path = os.path.join(out_dir, "blaze_baseline_results.json")
    if os.path.isfile(blaze_path) and os.path.isfile(os.path.join(out_dir, "records_cache_no_shortcuts.pkl")):
        blaze_data = json.load(open(blaze_path, encoding="utf-8"))
        cached_ns = pickle.load(open(os.path.join(out_dir, "records_cache_no_shortcuts.pkl"), "rb"))
        ns_by_id = {r["bug_id"]: r for r in cached_ns["test"]}
        j_tr_ns = [r for r in cached_ns["dev"] if r["language"] == "java" and r["bug_id"].split("/", 1)[1] in set(split["dev_bugs"]["java"]["train"])]
        j_va_ns = [r for r in cached_ns["dev"] if r["language"] == "java" and r["bug_id"].split("/", 1)[1] in set(split["dev_bugs"]["java"]["validation"])]
        p_tr_ns = [r for r in cached_ns["dev"] if r["language"] == "python" and r["bug_id"].split("/", 1)[1] in set(split["dev_bugs"]["python"]["train"])]
        p_va_ns = [r for r in cached_ns["dev"] if r["language"] == "python" and r["bug_id"].split("/", 1)[1] in set(split["dev_bugs"]["python"]["validation"])]
        m_j_ns = train_lambdarank(*prepare_ltr_dataset(j_tr_ns, NO_SHORTCUT_FEATURES, "file", seed=42), *prepare_ltr_dataset(j_va_ns, NO_SHORTCUT_FEATURES, "file", seed=43), seed=42)
        m_p_ns = train_lambdarank(*prepare_ltr_dataset(p_tr_ns, NO_SHORTCUT_FEATURES, "file", seed=44), *prepare_ltr_dataset(p_va_ns, NO_SHORTCUT_FEATURES, "file", seed=45), seed=44)
        j_sub = [ns_by_id[r["bug_id"]] for r in blaze_data["java"]["per_bug"] if r["bug_id"] in ns_by_id]
        p_sub = [ns_by_id[r["bug_id"]] for r in blaze_data["python"]["per_bug"] if r["bug_id"] in ns_by_id]
        rj, evj = evaluate_records(j_sub, NO_SHORTCUT_FEATURES, {"lambdarank_within": m_j_ns}, include_test_shortcuts=False, granularity="file")
        rp, evp = evaluate_records(p_sub, NO_SHORTCUT_FEATURES, {"lambdarank_within": m_p_ns, "lambdarank_zeroshot_from_java": m_j_ns}, include_test_shortcuts=False, granularity="file")
        all_experiments["blaze_matched_comparison"] = {
            "java": {
                "n": len(j_sub),
                "blaze": blaze_data["java"]["summary"],
                "metrics": evj["metrics"],
                "paired_ltr_within_vs_blaze": paired_wilcoxon_bootstrap([r["lambdarank_within_rr"] for r in rj], [r["blaze_rr"] for r in blaze_data["java"]["per_bug"]]),
            },
            "python": {
                "n": len(p_sub),
                "blaze": blaze_data["python"]["summary"],
                "metrics": evp["metrics"],
                "paired_ltr_within_vs_blaze": paired_wilcoxon_bootstrap([r["lambdarank_within_rr"] for r in rp], [r["blaze_rr"] for r in blaze_data["python"]["per_bug"]]),
                "paired_ltr_zeroshot_vs_blaze": paired_wilcoxon_bootstrap([r["lambdarank_zeroshot_from_java_rr"] for r in rp], [r["blaze_rr"] for r in blaze_data["python"]["per_bug"]]),
            },
        }

    all_experiments["runtime_sec"] = round(time.perf_counter() - t0, 2)

    out_path = os.path.join(out_dir, "full_experiment_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_experiments, f, indent=2)
    print(f"Saved full experiment results to {out_path} in {all_experiments['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
