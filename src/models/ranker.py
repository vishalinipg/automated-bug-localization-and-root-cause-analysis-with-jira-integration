"""Ranking baselines, LambdaRank model, and statistical evaluation helpers."""
import random
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from scipy import stats


def score_baselines(
    feature_rows: List[Dict[str, float]],
    seed_key: str,
    include_test_shortcuts: bool = True,
) -> Dict[str, List[float]]:
    """Compute baseline ranker scores from unified feature rows."""
    rng = random.Random(seed_key)
    n = len(feature_rows)
    rand_scores = [rng.random() for _ in range(n)]
    bm25_scores = [r["bm25_full"] for r in feature_rows]
    bluir_scores = [
        0.4 * r["struct_class"] + 0.3 * r["struct_method"] + 0.15 * r["struct_comment"] + 0.15 * r["bm25_full"]
        for r in feature_rows
    ]
    if include_test_shortcuts:
        ev_scores = [
            0.65 * r["trace_inv_rank"] + 0.25 * r["test_name_overlap"] + 0.10 * r["exception_match"]
            for r in feature_rows
        ]
    else:
        ev_scores = [
            0.85 * r["trace_inv_rank"] + 0.15 * r["exception_match"]
            for r in feature_rows
        ]
    hist_scores = [r["hist_combined"] for r in feature_rows]
    # Fixed-weight hybrid matching pilot (0.5 text, 0.3 evidence, 0.2 history)
    hybrid_scores = [
        0.5 * b + 0.3 * e + 0.2 * h
        for b, e, h in zip(bm25_scores, ev_scores, hist_scores)
    ]
    return {
        "random": rand_scores,
        "bm25": bm25_scores,
        "bluir_struct": bluir_scores,
        "evidence": ev_scores,
        "history": hist_scores,
        "fixed_hybrid": hybrid_scores,
    }


def compute_bug_metrics(ranked_ids: Sequence[str], relevant_ids: set) -> Optional[Dict[str, float]]:
    """Compute first-hit rank, reciprocal rank (RR), and average precision (AP)."""
    ranks = [i + 1 for i, cid in enumerate(ranked_ids) if cid in relevant_ids]
    if not ranks:
        return None
    ap = sum((k + 1) / r for k, r in enumerate(ranks)) / len(relevant_ids)
    return {"first": float(ranks[0]), "rr": float(1.0 / ranks[0]), "ap": float(ap)}


def aggregate_metrics(per_bug_rows: List[Dict[str, float]], ranker: str) -> Dict[str, float]:
    first = np.array([r[f"{ranker}_first"] for r in per_bug_rows], dtype=float)
    return {
        "n": int(len(per_bug_rows)),
        "top1": float((first <= 1).mean()),
        "top5": float((first <= 5).mean()),
        "top10": float((first <= 10).mean()),
        "mrr": float(np.mean([r[f"{ranker}_rr"] for r in per_bug_rows])),
        "map": float(np.mean([r[f"{ranker}_ap"] for r in per_bug_rows])),
    }


def holm_bonferroni(pvals: List[float]) -> List[float]:
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    prev = 0.0
    m = len(pvals)
    for k, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - k) * pvals[i]))
        adj[i] = prev
    return adj


def paired_wilcoxon_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    seed: int = 0,
    n_boot: int = 10000,
) -> Dict[str, float]:
    """Paired Wilcoxon signed-rank test, matched-pairs rank-biserial correlation, and 95% bootstrap CI."""
    d = np.array(a, dtype=float) - np.array(b, dtype=float)
    nz = d[d != 0]
    if len(nz) < 5:
        return {"p": 1.0, "r": 0.0, "lo": 0.0, "hi": 0.0, "mean_diff": float(d.mean()) if len(d) else 0.0}
    p = float(stats.wilcoxon(nz).pvalue)
    ranks = stats.rankdata(np.abs(nz))
    wp = float(ranks[nz > 0].sum())
    wm = float(ranks[nz < 0].sum())
    r = (wp - wm) / (wp + wm)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {
        "p": p,
        "r": float(r),
        "lo": float(np.percentile(boots, 2.5)),
        "hi": float(np.percentile(boots, 97.5)),
        "mean_diff": float(d.mean()),
    }


def sample_training_candidates(
    candidate_ids: List[str],
    feature_rows: List[Dict[str, float]],
    labels: List[int],
    hard_neg_ratio: int = 10,
    rand_neg_ratio: int = 10,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Sample positives + hard negatives (high BM25/trace/history) + random negatives per bug."""
    rng = random.Random(seed)
    pos_idx = [i for i, y in enumerate(labels) if y > 0]
    neg_idx = [i for i, y in enumerate(labels) if y == 0]
    if not pos_idx:
        return [], []
    # Score negatives by difficulty (max of bm25_full, trace_inv_rank, hist_combined)
    neg_sorted = sorted(
        neg_idx,
        key=lambda i: max(
            feature_rows[i]["bm25_full"],
            feature_rows[i]["trace_inv_rank"],
            feature_rows[i]["hist_combined"],
        ),
        reverse=True,
    )
    n_hard = min(len(neg_sorted), max(1, len(pos_idx)) * hard_neg_ratio)
    hard = neg_sorted[:n_hard]
    rem = neg_sorted[n_hard:]
    n_rand = min(len(rem), max(1, len(pos_idx)) * rand_neg_ratio)
    rand = rng.sample(rem, n_rand) if n_rand > 0 else []
    selected = pos_idx + hard + rand
    return selected, [labels[i] for i in selected]


def train_lambdarank(
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: List[int],
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    groups_val: Optional[List[int]] = None,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Train LightGBM LambdaRank with graded relevance (0, 1, 2, 3)."""
    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    fit_kwargs = {}
    if X_val is not None and y_val is not None and groups_val:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["eval_group"] = [groups_val]
        fit_kwargs["eval_at"] = [1, 5, 10]
        fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=25, verbose=False)]
    model.fit(X_train, y_train, group=groups_train, **fit_kwargs)
    return model
