"""Unified language-independent feature extraction with strict temporal leakage controls."""
import math
import os
import re
import subprocess
from collections import Counter
from typing import Dict, List, Optional, Tuple

from src.common.schema import CodeChunk, ParsedQuery
from src.preprocessing.query_parser import tokenize_identifiers

FIX_KEYWORDS_RE = re.compile(r"\b(fix|fixed|fixes|bug|issue|defect|patch|resolve|resolved|crash|npe|error)\b", re.I)


def run_git(repo: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf-8", errors="ignore"))
    return r


def check_no_leakage(repo: str, buggy_commit: str, fix_commit: str) -> Tuple[bool, str]:
    """Verify both commits exist and fix_commit is NOT an ancestor of buggy_commit."""
    if run_git(repo, "cat-file", "-e", f"{buggy_commit}^{{commit}}", check=False).returncode != 0:
        return False, "buggy_commit_missing"
    if fix_commit and run_git(repo, "cat-file", "-e", f"{fix_commit}^{{commit}}", check=False).returncode != 0:
        return False, "fix_commit_missing"
    if fix_commit and run_git(repo, "merge-base", "--is-ancestor", fix_commit, buggy_commit, check=False).returncode == 0:
        return False, "fix_is_ancestor"
    return True, "ok"


def read_blobs_at_commit(repo: str, commit: str, paths: List[str]) -> Dict[str, Tuple[str, str]]:
    """Read file contents strictly at pre-fix commit via git cat-file --batch."""
    if not paths:
        return {}
    if not commit or commit.startswith("-") or any(ch.isspace() for ch in commit):
        raise ValueError("Invalid commit reference")
    inp = "".join(f"{commit}:{p}\n" for p in paths).encode("utf-8")
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=inp, capture_output=True)
    data, pos, out = p.stdout, 0, {}
    for path in paths:
        nl = data.find(b"\n", pos)
        if nl == -1:
            break
        header = data[pos:nl].split()
        if len(header) < 3 or header[1] != b"blob":
            pos = nl + 1
            continue
        size = int(header[2])
        blob_bytes = data[nl + 1 : nl + 1 + size]
        out[path] = (header[0].decode(), blob_bytes.decode("utf-8", errors="ignore"))
        pos = nl + 1 + size + 1
    return out


class BM25Scorer:
    """Okapi BM25 scorer over tokenized documents."""

    def __init__(self, docs: List[List[str]], k1: float = 1.2, b: float = 0.75, precomputed_tf: Optional[List[Counter]] = None):
        self.k1 = k1
        self.b = b
        self.tf = precomputed_tf if precomputed_tf is not None else [Counter(d) for d in docs]
        self.lengths = [sum(c.values()) for c in self.tf] if precomputed_tf is not None else [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(self.tf)) if self.tf else 1.0
        if self.avg_len <= 0:
            self.avg_len = 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(self.tf)
        self.idf = {t: math.log(1.0 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}

    def score(self, query_tokens: List[str]) -> List[float]:
        qs = set(query_tokens)
        out: List[float] = []
        for c, L in zip(self.tf, self.lengths):
            s = 0.0
            for t in qs:
                f = c.get(t)
                if f:
                    idf = self.idf.get(t, 0.0)
                    s += idf * f * (self.k1 + 1.0) / (f + self.k1 * (1.0 - self.b + self.b * L / self.avg_len))
            out.append(s)
        return out


def minmax_norm(values: List[float]) -> List[float]:
    if not values:
        return []
    m = max(values)
    return [v / m if m > 0 else 0.0 for v in values]


def extract_git_history(repo: str, buggy_commit: str, lookback_days: int = 365) -> Tuple[int, Dict[str, Dict[str, float]]]:
    """Compute per-file change frequency, recency, and bug-fix frequency strictly <= buggy timestamp."""
    if not buggy_commit or buggy_commit.startswith("-") or any(ch.isspace() for ch in buggy_commit):
        raise ValueError("Invalid commit reference")
    ts = int(run_git(repo, "show", "-s", "--format=%ct", buggy_commit, "--").stdout.decode().strip())
    since = ts - lookback_days * 86400
    log_txt = run_git(
        repo,
        "log",
        buggy_commit,
        f"--since={since}",
        "--name-only",
        "--pretty=format:@@%ct||%s",
        "--",
    ).stdout.decode("utf-8", errors="ignore")

    total_cnt = Counter()
    fix_cnt = Counter()
    last_ts: Dict[str, int] = {}
    cur_ts: Optional[int] = None
    cur_is_fix = False

    for line in log_txt.splitlines():
        if line.startswith("@@"):
            parts = line[2:].split("||", 1)
            parsed_ts = int(parts[0])
            msg = parts[1] if len(parts) > 1 else ""
            if parsed_ts > ts:
                # Topological ancestor with rebase/merge clock skew; skip to enforce strict <= ts
                cur_ts = None
                continue
            cur_ts = parsed_ts
            cur_is_fix = bool(FIX_KEYWORDS_RE.search(msg))
        elif line.strip() and cur_ts is not None:
            p = line.strip()
            total_cnt[p] += 1
            if cur_is_fix:
                fix_cnt[p] += 1
            if p not in last_ts or cur_ts > last_ts[p]:
                last_ts[p] = cur_ts

    mx_total = math.log1p(max(total_cnt.values())) if total_cnt else 1.0
    mx_fix = math.log1p(max(fix_cnt.values())) if fix_cnt else 1.0

    stats_by_path: Dict[str, Dict[str, float]] = {}
    for p, n in total_cnt.items():
        freq_norm = math.log1p(n) / mx_total if mx_total > 0 else 0.0
        fix_norm = math.log1p(fix_cnt.get(p, 0)) / mx_fix if mx_fix > 0 else 0.0
        days = max(0.0, (ts - last_ts[p]) / 86400.0)
        recency = math.exp(-days / 90.0)
        stats_by_path[p] = {
            "hist_freq": freq_norm,
            "hist_fix_freq": fix_norm,
            "hist_recency": recency,
            "hist_combined": 0.5 * freq_norm + 0.5 * recency,
        }
    return ts, stats_by_path


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


FEATURE_NAMES = [
    "bm25_full",
    "bm25_nl",
    "bm25_ident",
    "struct_class",
    "struct_method",
    "struct_comment",
    "trace_inv_rank",
    "trace_exact_method",
    "exception_match",
    "test_name_overlap",
    "hist_freq",
    "hist_fix_freq",
    "hist_recency",
    "hist_combined",
    "size_log_loc",
    "code_density",
    "trace_file_flag",
]

NO_SHORTCUT_FEATURES = [f for f in FEATURE_NAMES if f != "test_name_overlap"]


def compute_candidate_features(
    chunks: List[CodeChunk],
    query: ParsedQuery,
    history_stats: Dict[str, Dict[str, float]],
    include_test_shortcuts: bool = True,
    token_cache: Optional[Dict] = None,
) -> List[Dict[str, float]]:
    """Compute language-neutral feature dictionary for every candidate chunk (no path strings used)."""
    if not chunks:
        return []

    q_full_toks = tokenize_identifiers(query.raw_text)
    q_nl_toks = tokenize_identifiers(query.nl_text) or q_full_toks
    q_ident_toks = tokenize_identifiers(" ".join(query.mentioned_identifiers)) or q_full_toks
    q_exc_set = set(tokenize_identifiers(" ".join(query.exception_types + query.exception_messages)))

    full_counters, ident_counters, class_counters, method_counters, comment_counters = [], [], [], [], []
    full_sets, ident_lens = [], []

    for c in chunks:
        tkey = (c.granularity, c.chunk_id, hash(c.text)) if token_cache is not None else None
        if tkey is not None and tkey in token_cache:
            fc, fset, ic, ilen, cc, mc, cmc = token_cache[tkey]
        else:
            ftoks = tokenize_identifiers(c.class_name + " " + c.method_name + " " + c.text)
            itoks = tokenize_identifiers(c.class_name + " " + c.method_name + " " + c.signature)
            ctoks = tokenize_identifiers(c.class_name)
            mtoks = tokenize_identifiers(c.method_name)
            cmtoks = tokenize_identifiers(c.comments)
            fc = Counter(ftoks)
            fset = set(fc.keys())
            ic = Counter(itoks)
            ilen = len(itoks)
            cc = Counter(ctoks)
            mc = Counter(mtoks)
            cmc = Counter(cmtoks)
            if tkey is not None:
                token_cache[tkey] = (fc, fset, ic, ilen, cc, mc, cmc)
        full_counters.append(fc)
        full_sets.append(fset)
        ident_counters.append(ic)
        ident_lens.append(ilen)
        class_counters.append(cc)
        method_counters.append(mc)
        comment_counters.append(cmc)

    bm25_full_sc = BM25Scorer([], precomputed_tf=full_counters)
    bm25_full = minmax_norm(bm25_full_sc.score(q_full_toks))
    bm25_nl = minmax_norm(bm25_full_sc.score(q_nl_toks))
    bm25_ident = minmax_norm(BM25Scorer([], precomputed_tf=ident_counters).score(q_ident_toks))
    struct_class = minmax_norm(BM25Scorer([], precomputed_tf=class_counters).score(q_full_toks))
    struct_method = minmax_norm(BM25Scorer([], precomputed_tf=method_counters).score(q_full_toks))
    struct_comment = minmax_norm(BM25Scorer([], precomputed_tf=comment_counters).score(q_nl_toks))

    # Build stack trace lookup by file stem and method name
    frame_file_rank: Dict[str, int] = {}
    frame_method_rank: Dict[str, int] = {}
    for f in query.frames:
        stem = f.file_hint.lower()
        if stem and stem not in frame_file_rank:
            frame_file_rank[stem] = f.depth
        mkey = f"{stem}::{f.method_hint.lower()}" if f.method_hint else ""
        if mkey and mkey not in frame_method_rank:
            frame_method_rank[mkey] = f.depth
        if f.method_hint and f.method_hint.lower() not in frame_method_rank:
            frame_method_rank[f.method_hint.lower()] = f.depth

    test_token_sets = [set(tokenize_identifiers(t)) for t in query.test_identifiers if t]

    feats_list: List[Dict[str, float]] = []
    for idx, ch in enumerate(chunks):
        stem = os.path.basename(ch.file_path).rsplit(".", 1)[0].lower()
        stem_toks = set(tokenize_identifiers(stem))
        t_overlap = 0.0
        if include_test_shortcuts and test_token_sets:
            t_overlap = max(_jaccard(stem_toks, ts) for ts in test_token_sets)

        f_depth = frame_file_rank.get(stem)
        trace_file_inv = 1.0 / (1.0 + f_depth) if f_depth is not None else 0.0
        trace_exact_method = 0.0
        if ch.granularity == "method" and ch.method_name:
            mkey = f"{stem}::{ch.method_name.lower()}"
            if mkey in frame_method_rank:
                trace_exact_method = 1.0 / (1.0 + frame_method_rank[mkey])
            elif ch.method_name.lower() in frame_method_rank and f_depth is not None:
                trace_exact_method = 0.7 / (1.0 + frame_method_rank[ch.method_name.lower()])
        elif ch.granularity == "file" and query.frames:
            # Check if any method in file matches a trace frame method
            f_methods = {m.lower() for m in ch.method_name.split() if m}
            for fr in query.frames:
                if fr.file_hint.lower() == stem and fr.method_hint.lower() in f_methods:
                    trace_exact_method = max(trace_exact_method, 1.0 / (1.0 + fr.depth))

        trace_inv_rank = max(trace_file_inv, trace_exact_method) if ch.granularity == "file" else (
            0.6 * trace_exact_method + 0.4 * trace_file_inv
        )

        # Exception handling signal
        exc_hits = len(q_exc_set & full_sets[idx]) / max(1, len(q_exc_set)) if q_exc_set else 0.0

        h = history_stats.get(ch.file_path, {})
        loc = max(1, ch.line_count)
        ident_count = ident_lens[idx]
        density = ident_count / loc

        feats = {
            "bm25_full": float(bm25_full[idx]),
            "bm25_nl": float(bm25_nl[idx]),
            "bm25_ident": float(bm25_ident[idx]),
            "struct_class": float(struct_class[idx]),
            "struct_method": float(struct_method[idx]),
            "struct_comment": float(struct_comment[idx]),
            "trace_inv_rank": float(trace_inv_rank),
            "trace_exact_method": float(trace_exact_method),
            "exception_match": float(exc_hits),
            "test_name_overlap": float(t_overlap),
            "hist_freq": float(h.get("hist_freq", 0.0)),
            "hist_fix_freq": float(h.get("hist_fix_freq", 0.0)),
            "hist_recency": float(h.get("hist_recency", 0.0)),
            "hist_combined": float(h.get("hist_combined", 0.0)),
            "size_log_loc": float(math.log1p(loc)),
            "code_density": float(min(density, 10.0)),
            "trace_file_flag": 1.0 if f_depth is not None else 0.0,
        }
        feats_list.append(feats)
    return feats_list
