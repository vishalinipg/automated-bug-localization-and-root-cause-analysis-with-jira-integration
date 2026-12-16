"""Evidence-grounded Root Cause Analysis with strict pre-fix citation verification."""
import json
import os
import re
import time
from typing import Dict, List, Optional, Tuple

from src.common.schema import (
    ROOT_CAUSE_DESCRIPTIONS,
    ROOT_CAUSE_TAXONOMY,
    CodeChunk,
    EvidenceCitation,
    ParsedQuery,
    RootCausePrediction,
)
from src.features.extractor import read_blobs_at_commit, run_git


CITATION_RE = re.compile(r"\[([A-Za-z0-9_./\\-]+\.(?:java|py)):(\d+)(?:-(\d+))?\]")


def get_recent_commits_before(repo: str, buggy_commit: str, file_paths: List[str], limit: int = 3) -> str:
    """Return recent commit subjects strictly before buggy_commit for retrieved files."""
    if not file_paths or not repo or not os.path.exists(repo):
        return ""
    r = run_git(
        repo,
        "log",
        buggy_commit,
        f"-n{limit}",
        "--oneline",
        "--",
        *file_paths[:5],
        check=False,
    )
    return r.stdout.decode("utf-8", errors="ignore").strip()


def format_evidence_pack(
    repo: str,
    commit: str,
    chunks: List[CodeChunk],
    max_lines_per_chunk: int = 45,
) -> Tuple[str, Dict[str, List[str]]]:
    """Format retrieved/oracle code identically with explicit file:line numbers for fair A/B/C comparison."""
    paths = list(dict.fromkeys(c.file_path for c in chunks))
    blobs = read_blobs_at_commit(repo, commit, paths) if repo and commit else {}
    lines_by_file: Dict[str, List[str]] = {}
    sections: List[str] = []

    for ch in chunks:
        if ch.file_path in blobs:
            file_lines = blobs[ch.file_path][1].splitlines()
        else:
            file_lines = ch.text.splitlines()
        lines_by_file[ch.file_path] = file_lines
        s = max(1, ch.start_line)
        e = min(len(file_lines), s + max_lines_per_chunk - 1) if ch.granularity == "file" else min(
            len(file_lines), ch.end_line, s + max_lines_per_chunk - 1
        )
        numbered = [f"{ln}: {file_lines[ln - 1]}" for ln in range(s, e + 1)]
        header = f"=== FILE: {ch.file_path} (lines {s}-{e}) ==="
        sections.append(header + "\n" + "\n".join(numbered))

    return "\n\n".join(sections), lines_by_file


def verify_citations(
    citations_raw: List[Dict],
    explanation_text: str,
    lines_by_file: Dict[str, List[str]],
    repo: Optional[str] = None,
    commit: Optional[str] = None,
) -> List[EvidenceCitation]:
    """Validate every cited [file:start-end] strictly against the pre-fix snapshot."""
    parsed: List[Tuple[str, int, int]] = []
    for c in citations_raw or []:
        fp = str(c.get("file_path", "")).strip()
        try:
            sl = int(c.get("start_line", 0))
            el = int(c.get("end_line", sl))
        except Exception:
            continue
        if fp:
            parsed.append((fp, sl, max(sl, el)))

    for m in CITATION_RE.finditer(explanation_text or ""):
        fp = m.group(1).replace("\\", "/")
        sl = int(m.group(2))
        el = int(m.group(3)) if m.group(3) else sl
        tup = (fp, sl, max(sl, el))
        if tup not in parsed:
            parsed.append(tup)

    # Fetch any missing file blobs from snapshot if repo+commit provided
    missing = [fp for fp, _, _ in parsed if fp not in lines_by_file]
    if missing and repo and commit and os.path.exists(repo):
        blobs = read_blobs_at_commit(repo, commit, missing)
        for fp, (_, txt) in blobs.items():
            lines_by_file[fp] = txt.splitlines()

    verified: List[EvidenceCitation] = []
    for fp, sl, el in parsed:
        file_lines = lines_by_file.get(fp)
        if file_lines is None:
            verified.append(
                EvidenceCitation(fp, sl, el, valid_in_snapshot=False, reason="file_not_in_snapshot")
            )
            continue
        n_lines = len(file_lines)
        if sl < 1 or el > n_lines or sl > el:
            verified.append(
                EvidenceCitation(
                    fp, sl, el, valid_in_snapshot=False, reason=f"line_range_out_of_bounds_1_{n_lines}"
                )
            )
            continue
        snippet = "\n".join(file_lines[sl - 1 : min(el, sl + 5)])
        verified.append(
            EvidenceCitation(fp, sl, el, snippet=snippet, valid_in_snapshot=True, reason="ok")
        )
    return verified


def _heuristic_category_and_lines(
    parsed_q: ParsedQuery,
    chunks: List[CodeChunk],
    lines_by_file: Dict[str, List[str]],
    condition: str,
) -> Tuple[str, str, List[Dict]]:
    """Deterministic evidence-grounded analyzer (used directly or as fallback when no LLM backend is active)."""
    text = f"{parsed_q.nl_text}\n{parsed_q.trace_text}".lower()
    excs = " ".join(parsed_q.exception_types + parsed_q.exception_messages).lower()

    # Classify from exception & report signals + retrieved code patterns
    code_blob = "\n".join(c.text for c in chunks).lower()
    if any(k in excs or k in text for k in ("nullpointerexception", "nonetype", "null", "none", "keyerror", "attributeerror")):
        cat = "null_or_missing_value"
    elif any(k in excs or k in text for k in ("concurrent", "thread", "lock", "deadlock", "race", "resource", "stream", "closed", "timeout")):
        cat = "resource_or_concurrency"
    elif any(k in excs or k in text for k in ("illegalstate", "init", "constructor", "state", "reset", "cache")):
        cat = "incorrect_state_or_initialization"
    elif any(k in excs or k in text for k in ("encoding", "charset", "config", "env", "path", "permission", "locale")):
        cat = "configuration_or_environment"
    elif any(k in excs or k in text for k in ("api", "argument", "illegalargument", "typeerror", "signature", "deprecated", "unsupported")):
        cat = "api_misuse"
    elif any(k in excs or k in text for k in ("assert", "indexoutofbounds", "indexerror", "valueerror", "boundary", "wrong", "parse", "format", "regex", "condition")):
        cat = "incorrect_condition_or_logic"
    elif condition == "A_plain" and not parsed_q.exception_types and len(parsed_q.nl_text.split()) < 8:
        cat = "insufficient_evidence"
    else:
        cat = "incorrect_condition_or_logic" if chunks else "insufficient_evidence"

    citations: List[Dict] = []
    if condition != "A_plain" and chunks:
        q_toks = set(re.findall(r"[a-z0-9_]+", text))
        # Find best matching lines in the top chunks
        scored_lines: List[Tuple[int, str, int, str]] = []
        for ch in chunks[:3]:
            flines = lines_by_file.get(ch.file_path, ch.text.splitlines())
            s_ln = max(1, ch.start_line)
            e_ln = min(len(flines), ch.end_line if ch.granularity == "method" else s_ln + 80)
            for ln in range(s_ln, e_ln + 1):
                line_str = flines[ln - 1]
                ltoks = set(re.findall(r"[a-z0-9_]+", line_str.lower()))
                overlap = len(q_toks & ltoks)
                if any(kw in line_str.lower() for kw in ("if ", "null", "none", "throw", "raise", "return", "catch", "except")):
                    overlap += 1
                if line_str.strip() and overlap > 0:
                    scored_lines.append((overlap, ch.file_path, ln, line_str.strip()))
        scored_lines.sort(key=lambda x: -x[0])
        for _, fp, ln, lstr in scored_lines[:3]:
            citations.append({"file_path": fp, "start_line": ln, "end_line": ln})
        if not citations and chunks[0].file_path in lines_by_file and lines_by_file[chunks[0].file_path]:
            ln = max(1, min(chunks[0].start_line, len(lines_by_file[chunks[0].file_path])))
            citations.append({"file_path": chunks[0].file_path, "start_line": ln, "end_line": ln})

    cite_str = ", ".join(f"[{c['file_path']}:{c['start_line']}-{c['end_line']}]" for c in citations)
    exc_summary = ", ".join(parsed_q.exception_types) if parsed_q.exception_types else "reported failure"
    if condition == "A_plain":
        explanation = (
            f"Based solely on the report/trace ({exc_summary}), the failure is categorized as "
            f"{cat} ({ROOT_CAUSE_DESCRIPTIONS[cat]}). No source-code lines were available under Condition A."
        )
    else:
        top_loc = chunks[0].qualified_name if chunks else "unknown"
        explanation = (
            f"Based on the {exc_summary} and retrieved context in {top_loc}, the defect aligns with "
            f"{cat} ({ROOT_CAUSE_DESCRIPTIONS[cat]}). Supporting snapshot evidence: {cite_str}."
        )
    return cat, explanation, citations


def build_rca_prompt(
    parsed_q: ParsedQuery,
    evidence_pack: str,
    recent_diffs: str,
    condition: str,
) -> str:
    tax = "\n".join(f"- {k}: {ROOT_CAUSE_DESCRIPTIONS[k]}" for k in ROOT_CAUSE_TAXONOMY)
    base = (
        "You are a software debugging assistant. Analyze the bug and return valid JSON with keys:\n"
        '{"category": "<one of taxonomy>", "explanation": "<concise 2-3 sentence explanation citing [file:start-end]>", '
        '"citations": [{"file_path": "...", "start_line": 1, "end_line": 2}]}\n\n'
        f"Taxonomy:\n{tax}\n\n"
        f"Bug Report:\n{parsed_q.nl_text[:1200]}\n\n"
        f"Stack Trace:\n{parsed_q.trace_text[:1200]}\n\n"
    )
    if condition == "A_plain":
        base += "No repository code is provided. Set citations to [] if no code lines are shown.\n"
    else:
        base += f"Pre-fix Code Evidence (cite ONLY exact file paths and line numbers shown below):\n{evidence_pack[:3200]}\n\n"
        if recent_diffs:
            base += f"Recent Pre-fix Commits:\n{recent_diffs[:600]}\n\n"
    base += "Respond ONLY with the JSON object."
    return base


class LocalHFBackend:
    """Optional local HuggingFace instruction-tuned LLM backend."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-Coder-0.5B-Instruct"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(self.device)
        self.model.eval()

    def generate_json(self, prompt: str, max_new_tokens: int = 160) -> Dict:
        import torch

        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1536).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        m = re.search(r"\{.*\}", gen, flags=re.S)
        if not m:
            raise ValueError(f"Non-JSON LLM output: {gen[:200]}")
        return json.loads(m.group(0))


def run_rca(
    bug_id: str,
    parsed_q: ParsedQuery,
    condition: str,
    chunks: List[CodeChunk],
    repo: str = "",
    commit: str = "",
    llm_backend: Optional[LocalHFBackend] = None,
) -> RootCausePrediction:
    """Run evidence-grounded RCA under condition A_plain, B_retrieved, or C_oracle and verify citations."""
    t0 = time.perf_counter()
    if condition == "A_plain":
        evidence_pack = ""
        lines_by_file: Dict[str, List[str]] = {}
        recent_diffs = ""
    else:
        evidence_pack, lines_by_file = format_evidence_pack(repo, commit, chunks)
        recent_diffs = get_recent_commits_before(repo, commit, [c.file_path for c in chunks])

    backend_name = "deterministic_evidence"
    cat = ""
    explanation = ""
    raw_cites: List[Dict] = []

    if llm_backend is not None:
        prompt = build_rca_prompt(parsed_q, evidence_pack, recent_diffs, condition)
        try:
            obj = llm_backend.generate_json(prompt)
            cat = str(obj.get("category", "")).strip()
            if cat not in ROOT_CAUSE_TAXONOMY:
                cat = "other"
            explanation = str(obj.get("explanation", "")).strip()
            raw_cites = obj.get("citations", []) if isinstance(obj.get("citations"), list) else []
            backend_name = f"hf:{llm_backend.model_name}"
        except Exception:
            cat = ""

    if not cat:
        cat, explanation, raw_cites = _heuristic_category_and_lines(parsed_q, chunks, lines_by_file, condition)

    verified = verify_citations(raw_cites, explanation, lines_by_file, repo=repo, commit=commit)
    valid_cnt = sum(1 for c in verified if c.valid_in_snapshot)
    total_cnt = len(verified)
    all_valid = (total_cnt > 0 and valid_cnt == total_cnt) if condition != "A_plain" else (total_cnt == 0)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return RootCausePrediction(
        bug_id=bug_id,
        condition=condition,
        category=cat,
        explanation=explanation,
        citations=verified,
        citation_valid_count=valid_cnt,
        citation_total_count=total_cnt,
        all_citations_valid=all_valid,
        backend=backend_name,
        latency_ms=round(dt_ms, 2),
    )
