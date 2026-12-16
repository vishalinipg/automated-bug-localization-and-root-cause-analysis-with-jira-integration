"""FastAPI service providing Jira webhook integration, replay endpoint, and dashboard."""
from collections import defaultdict, deque
import hashlib
import hmac
import os
import re
import threading
import time
from typing import Any, Deque, Dict, List, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.common.schema import CodeChunk
from src.datasets.loaders import filter_source_candidates
from src.features.extractor import (
    FEATURE_NAMES,
    compute_candidate_features,
    extract_git_history,
    read_blobs_at_commit,
    run_git,
)
from src.indexing.code_chunker import chunk_source_file
from src.models.ranker import score_baselines
from src.preprocessing.query_parser import parse_query
from src.rca.analyzer import run_rca

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_REF_RE = re.compile(r"^[A-Za-z0-9_./-]{1,128}$")
_MAX_CACHE_ENTRIES = 2000
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: Dict[str, Deque[float]] = defaultdict(deque)

app = FastAPI(title="Automated Bug Localization & Root Cause Analysis (Jira Integration)")

# Optional pre-loaded LambdaRank models and bounded AST blob cache
LOADED_MODELS: Dict[str, Any] = {}
AST_BLOB_CACHE: Dict[str, Any] = {}


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'self'"
    )
    return response


class JiraAnalyzeRequest(BaseModel):
    issue_key: str = Field(..., min_length=1, max_length=64)
    summary: str = Field(..., min_length=1, max_length=1000)
    description: str = Field(default="", max_length=50000)
    stack_trace: str = Field(default="", max_length=50000)
    language: Literal["java", "python"] = "java"
    repo_path: str = Field(..., min_length=1, max_length=300)
    snapshot_commit: str = Field(default="HEAD", min_length=1, max_length=128)
    top_k: int = Field(default=5, ge=1, le=50)
    include_methods: bool = True


def _get_allowed_repo_roots() -> List[str]:
    env_roots = os.environ.get("BUGLOC_ALLOWED_REPO_ROOTS", "").strip()
    if env_roots:
        return [os.path.realpath(p.strip()) for p in env_roots.split(os.pathsep) if p.strip()]
    return [os.path.realpath(os.path.join(PROJECT_ROOT, "datasets"))]


def _resolve_safe_repo_path(repo_path: str) -> str:
    raw = repo_path.strip()
    if not raw or "\x00" in raw:
        raise HTTPException(status_code=400, detail="Invalid repository path")
    candidate = raw if os.path.isabs(raw) else os.path.join(PROJECT_ROOT, raw)
    resolved = os.path.realpath(candidate)
    allowed_roots = _get_allowed_repo_roots()
    in_allowed = False
    for root in allowed_roots:
        try:
            if os.path.commonpath([resolved, root]) == root:
                in_allowed = True
                break
        except ValueError:
            continue
    if not in_allowed:
        raise HTTPException(status_code=403, detail="Repository path is outside allowed directories")
    if not os.path.exists(resolved):
        raise HTTPException(status_code=400, detail="Repository not found")
    return resolved


def _validate_snapshot_commit(commit: str) -> str:
    ref = commit.strip()
    if not _REF_RE.fullmatch(ref) or ref.startswith("-") or ".." in ref or "//" in ref:
        raise HTTPException(status_code=400, detail="Invalid snapshot commit reference")
    return ref


async def _enforce_api_security(request: Request) -> None:
    # Sliding-window rate limit per client IP
    rpm = int(os.environ.get("BUGLOC_RATE_LIMIT_RPM", "60"))
    if rpm > 0:
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with _RATE_LOCK:
            bucket = _RATE_BUCKETS[client_ip]
            while bucket and (now - bucket[0]) > 60.0:
                bucket.popleft()
            if len(bucket) >= rpm:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            bucket.append(now)

    # Optional bearer / API-key auth when JIRA_WEBHOOK_TOKEN is configured
    expected_token = os.environ.get("JIRA_WEBHOOK_TOKEN", "").strip()
    if expected_token:
        api_key = request.headers.get("X-API-Key", "")
        auth_hdr = request.headers.get("Authorization", "")
        bearer = auth_hdr[7:].strip() if auth_hdr.startswith("Bearer ") else ""
        presented = api_key or bearer
        if not presented or not hmac.compare_digest(presented, expected_token):
            raise HTTPException(status_code=401, detail="Unauthorized")

    # Optional HMAC-SHA256 webhook signature verification when JIRA_WEBHOOK_SECRET is configured
    webhook_secret = os.environ.get("JIRA_WEBHOOK_SECRET", "").strip()
    if webhook_secret:
        sig_hdr = request.headers.get("X-Hub-Signature-256", "")
        body = await request.body()
        expected_sig = "sha256=" + hmac.new(webhook_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        if not sig_hdr or not hmac.compare_digest(sig_hdr, expected_sig):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")


def _load_ranker_if_available(language: str):
    import pickle

    model_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "results",
        f"lambdarank_{language}.pkl",
    )
    if language not in LOADED_MODELS and os.path.isfile(model_path):
        with open(model_path, "rb") as f:
            LOADED_MODELS[language] = pickle.load(f)
    return LOADED_MODELS.get(language)


def analyze_issue(req: JiraAnalyzeRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_repo = _resolve_safe_repo_path(req.repo_path)
    safe_commit = _validate_snapshot_commit(req.snapshot_commit)

    all_paths = run_git(safe_repo, "ls-tree", "-r", "--name-only", safe_commit, "--").stdout.decode(
        "utf-8", errors="ignore"
    ).splitlines()
    cands = filter_source_candidates(all_paths, req.language)
    if not cands:
        raise HTTPException(status_code=400, detail="No candidate source files found at snapshot commit")

    blobs = read_blobs_at_commit(safe_repo, safe_commit, cands)
    file_chunks: List[CodeChunk] = []
    methods_by_file: Dict[str, List[CodeChunk]] = {}
    for p in cands:
        sha, src = blobs.get(p, ("", ""))
        ckey = f"{sha}:{p}" if sha else ""
        if ckey and ckey in AST_BLOB_CACHE:
            fc, mcs = AST_BLOB_CACHE[ckey]
        else:
            fc, mcs = chunk_source_file(p, src, req.language)
            if ckey:
                if len(AST_BLOB_CACHE) >= _MAX_CACHE_ENTRIES:
                    AST_BLOB_CACHE.clear()
                AST_BLOB_CACHE[ckey] = (fc, mcs)
        file_chunks.append(fc)
        methods_by_file[p] = mcs

    parsed_q = parse_query(
        f"{req.summary}\n\n{req.description}".strip(),
        req.stack_trace,
        req.language,
        include_test_shortcuts=True,
    )
    _, hist_stats = extract_git_history(safe_repo, safe_commit)
    feats = compute_candidate_features(file_chunks, parsed_q, hist_stats, include_test_shortcuts=True)
    baselines = score_baselines(feats, seed_key=req.issue_key, include_test_shortcuts=True)

    model = _load_ranker_if_available(req.language)
    if model is not None:
        import numpy as np

        X = np.array([[row[f] for f in FEATURE_NAMES] for row in feats], dtype=float)
        scores = model.predict(X).tolist()
        ranker_used = f"LambdaRank ({req.language})"
    else:
        scores = baselines["fixed_hybrid"]
        ranker_used = "Fixed-Weight Hybrid"

    ranked_idx = sorted(range(len(file_chunks)), key=lambda i: -scores[i])[: req.top_k]
    top_files = [
        {
            "rank": r + 1,
            "file_path": file_chunks[i].file_path,
            "score": round(float(scores[i]), 4),
            "bm25": round(feats[i]["bm25_full"], 4),
            "trace_signal": round(feats[i]["trace_inv_rank"], 4),
            "history_signal": round(feats[i]["hist_combined"], 4),
        }
        for r, i in enumerate(ranked_idx)
    ]

    # Rank methods inside top-3 candidate files
    top_methods = []
    if req.include_methods:
        cand_methods: List[CodeChunk] = []
        for tf in top_files[:3]:
            cand_methods.extend(methods_by_file.get(tf["file_path"], []))
        if cand_methods:
            m_feats = compute_candidate_features(cand_methods, parsed_q, hist_stats, include_test_shortcuts=True)
            m_base = score_baselines(m_feats, seed_key=req.issue_key + "_m", include_test_shortcuts=True)
            m_scores = m_base["fixed_hybrid"]
            m_idx = sorted(range(len(cand_methods)), key=lambda i: -m_scores[i])[: req.top_k]
            top_methods = [
                {
                    "rank": r + 1,
                    "chunk_id": cand_methods[i].chunk_id,
                    "file_path": cand_methods[i].file_path,
                    "qualified_name": cand_methods[i].qualified_name,
                    "lines": f"{cand_methods[i].start_line}-{cand_methods[i].end_line}",
                    "score": round(float(m_scores[i]), 4),
                }
                for r, i in enumerate(m_idx)
            ]

    top_chunks = [file_chunks[i] for i in ranked_idx[:3]]
    rca = run_rca(
        bug_id=req.issue_key,
        parsed_q=parsed_q,
        condition="B_retrieved",
        chunks=top_chunks,
        repo=safe_repo,
        commit=safe_commit,
    )

    jira_comment_lines = [
        f"h3. Automated Bug Localization & Root Cause Analysis ({req.issue_key})",
        f"*Ranker:* {ranker_used} | *Language:* {req.language}",
        "",
        "*Top Suspicious Files:*",
    ]
    for tf in top_files:
        jira_comment_lines.append(
            f"# {{monospace}}{tf['file_path']}{{monospace}} (score={tf['score']}, bm25={tf['bm25']}, trace={tf['trace_signal']}, hist={tf['history_signal']})"
        )
    if top_methods:
        jira_comment_lines.append("")
        jira_comment_lines.append("*Top Suspicious Methods:*")
        for tm in top_methods:
            jira_comment_lines.append(
                f"# {{monospace}}{tm['qualified_name']}{{monospace}} in {tm['file_path']}:{tm['lines']} (score={tm['score']})"
            )
    jira_comment_lines.extend(
        [
            "",
            f"*Predicted Root Cause Category:* {rca.category}",
            f"*Grounded Explanation:* {rca.explanation}",
            f"*Evidence Citations Validated:* {rca.citation_valid_count}/{rca.citation_total_count} (all_valid={rca.all_citations_valid})",
        ]
    )

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "issue_key": req.issue_key,
        "language": req.language,
        "ranker": ranker_used,
        "n_candidates": len(file_chunks),
        "top_files": top_files,
        "top_methods": top_methods,
        "root_cause": {
            "category": rca.category,
            "explanation": rca.explanation,
            "citations": [
                {
                    "file_path": c.file_path,
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "valid_in_snapshot": c.valid_in_snapshot,
                    "snippet": c.snippet,
                }
                for c in rca.citations
            ],
            "all_citations_valid": rca.all_citations_valid,
        },
        "jira_comment": "\n".join(jira_comment_lines),
        "latency_ms": total_ms,
    }


@app.post("/analyze", dependencies=[Depends(_enforce_api_security)])
def api_analyze(req: JiraAnalyzeRequest):
    return analyze_issue(req)


@app.post("/webhook/jira", dependencies=[Depends(_enforce_api_security)])
def jira_webhook(payload: Dict[str, Any]):
    """Accept a Jira webhook payload (issue created/updated) and return localization + Jira comment."""
    issue = payload.get("issue", {})
    fields = issue.get("fields", {})
    key = issue.get("key") or payload.get("issue_key") or "UNKNOWN-0"
    summary = fields.get("summary") or payload.get("summary") or "Untitled issue"
    description = fields.get("description") or payload.get("description") or ""
    lang = str(payload.get("language", "java")).lower()
    if lang not in ("java", "python"):
        raise HTTPException(status_code=400, detail="Unsupported language")
    req = JiraAnalyzeRequest(
        issue_key=key,
        summary=summary,
        description=description,
        stack_trace=payload.get("stack_trace", ""),
        language=lang,
        repo_path=payload.get("repo_path", ""),
        snapshot_commit=payload.get("snapshot_commit", "HEAD"),
        top_k=int(payload.get("top_k", 5)),
    )
    return analyze_issue(req)


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Bug Localization & Grounded RCA - Jira Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 960px; margin: 2rem auto; padding: 0 1rem; color: #1f2937; }
    h1 { font-size: 1.4rem; margin-bottom: 0.25rem; }
    .sub { color: #6b7280; margin-bottom: 1.25rem; }
    label { display: block; font-weight: 600; margin-top: 0.75rem; }
    input, textarea, select { width: 100%; padding: 0.5rem; margin-top: 0.25rem; border: 1px solid #d1d5db; border-radius: 6px; font-family: inherit; }
    button { margin-top: 1rem; padding: 0.6rem 1.2rem; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
    pre { background: #f3f4f6; padding: 1rem; border-radius: 6px; overflow-x: auto; font-size: 0.85rem; }
  </style>
</head>
<body>
  <h1>Automated Bug Localization & Evidence-Grounded RCA</h1>
  <div class="sub">Jira Webhook & Replay Console (Java & Python)</div>
  <label>Issue Key</label><input id="key" value="LANG-788"/>
  <label>Language</label><select id="lang"><option value="java">Java</option><option value="python">Python</option></select>
  <label>Repository Path</label><input id="repo" value="datasets/defects4j/project_repos/commons-lang.git"/>
  <label>Pre-fix Snapshot Commit</label><input id="snap" value="HEAD"/>
  <label>Issue Summary</label><input id="sum" value="SerializationUtils primitiveTypes NPE or ClassNotFound"/>
  <label>Description / Stack Trace</label><textarea id="desc" rows="5"></textarea>
  <button onclick="runAnalysis()">Analyze Issue</button>
  <h3>Output</h3>
  <pre id="out">Ready.</pre>
  <script>
    async function runAnalysis() {
      document.getElementById('out').textContent = 'Running...';
      const res = await fetch('/analyze', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          issue_key: document.getElementById('key').value,
          language: document.getElementById('lang').value,
          repo_path: document.getElementById('repo').value,
          snapshot_commit: document.getElementById('snap').value,
          summary: document.getElementById('sum').value,
          description: document.getElementById('desc').value,
        })
      });
      document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>"""
