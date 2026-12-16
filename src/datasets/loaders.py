"""Dataset adapters for Defects4J, BugsInPy, BeetleBox, and SEOSS-33."""
import csv
import json
import os
import re
from typing import Dict, List, Optional, Set, Tuple

from src.common.schema import BugInstance, CodeChunk
from src.features.extractor import check_no_leakage, read_blobs_at_commit, run_git
from src.indexing.code_chunker import chunk_source_file


D4J_REPO_MAP = {
    "Chart": "jfreechart.git",
    "Cli": "commons-cli.git",
    "Closure": "closure-compiler.git",
    "Codec": "commons-codec.git",
    "Collections": "commons-collections.git",
    "Compress": "commons-compress.git",
    "Csv": "commons-csv.git",
    "Gson": "gson.git",
    "JacksonCore": "jackson-core.git",
    "JacksonDatabind": "jackson-databind.git",
    "JacksonXml": "jackson-dataformat-xml.git",
    "Jsoup": "jsoup.git",
    "JxPath": "commons-jxpath.git",
    "Lang": "commons-lang.git",
    "Math": "commons-math.git",
    "Mockito": "mockito.git",
    "Time": "joda-time.git",
}


def is_test_path(path: str) -> bool:
    low = path.lower().replace("\\", "/")
    parts = low.split("/")
    return (
        any("test" in x for x in parts)
        or low.endswith("setup.py")
        or parts[0] in ("docs", "doc", "examples", "benchmarks", "scripts")
    )


def filter_source_candidates(paths: List[str], language: str) -> List[str]:
    ext = ".java" if language == "java" else ".py"
    return [p for p in paths if p.endswith(ext) and not is_test_path(p)]


def parse_patch_hunk_lines(patch_text: str) -> Dict[str, List[Tuple[int, int]]]:
    """Extract pre-fix line ranges touched by unified diff hunks per file."""
    out: Dict[str, List[Tuple[int, int]]] = {}
    cur_file: Optional[str] = None
    for line in patch_text.splitlines():
        m_diff = re.match(r"^diff --git a/(\S+) b/(\S+)", line)
        if m_diff:
            cur_file = m_diff.group(1)
            out.setdefault(cur_file, [])
            continue
        m_old = re.match(r"^---\s+a/(\S+)", line)
        if m_old and cur_file is None:
            cur_file = m_old.group(1)
            out.setdefault(cur_file, [])
            continue
        m_hunk = re.match(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@", line)
        if m_hunk and cur_file:
            start = int(m_hunk.group(1))
            count = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            end = start + max(0, count - 1)
            out[cur_file].append((start, max(start, end)))
    return out


def extract_reliable_method_gt(
    file_chunks_by_path: Dict[str, List[CodeChunk]],
    patch_text: str,
    relevant_files: Set[str],
    language: str,
) -> List[str]:
    """Map patch hunks strictly inside tree-sitter method spans to reliable method chunk_ids."""
    hunks_by_file = parse_patch_hunk_lines(patch_text)
    if not hunks_by_file:
        return []
    method_ids: List[str] = []
    for patch_path, ranges in hunks_by_file.items():
        # Match patch_path to candidate file_path
        matched_file = None
        if patch_path in relevant_files:
            matched_file = patch_path
        else:
            for rf in relevant_files:
                if rf.endswith(patch_path) or patch_path.endswith(rf):
                    matched_file = rf
                    break
            if matched_file is None and language == "java":
                # Defects4J src.patch sometimes starts with src/main/java/... or relative to module
                norm_p = patch_path.replace("\\", "/")
                for rf in relevant_files:
                    if rf.endswith("/" + norm_p.split("/")[-1]):
                        matched_file = rf
                        break
        if not matched_file or matched_file not in file_chunks_by_path:
            continue
        methods = file_chunks_by_path[matched_file]
        for hs, he in ranges:
            # Find innermost enclosing method(s) intersecting [hs, he]
            hits = [m for m in methods if m.start_line <= he and m.end_line >= hs]
            if len(hits) == 1:
                if hits[0].chunk_id not in method_ids:
                    method_ids.append(hits[0].chunk_id)
            elif len(hits) > 1:
                # Choose narrowest enclosing method if nested (e.g. inner function/lambda)
                hits.sort(key=lambda m: m.line_count)
                if hits[0].start_line <= hs and hits[0].end_line >= he:
                    if hits[0].chunk_id not in method_ids:
                        method_ids.append(hits[0].chunk_id)
    return method_ids


def load_reports_cache(cache_path: str) -> Dict[str, Dict[str, str]]:
    if cache_path and os.path.isfile(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def load_defects4j_bugs(
    d4j_root: str,
    projects: List[str],
    reports_cache: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[BugInstance]:
    """Load Defects4J bugs with trigger traces, cached real reports, and ground-truth classes."""
    reports_cache = reports_cache or {}
    out: List[BugInstance] = []
    for proj in projects:
        repo_name = D4J_REPO_MAP.get(proj)
        if not repo_name:
            continue
        repo_path = os.path.join(d4j_root, "project_repos", repo_name)
        if not os.path.exists(repo_path):
            continue
        base = os.path.join(d4j_root, "framework", "projects", proj)
        ab = os.path.join(base, "active-bugs.csv")
        if not os.path.isfile(ab):
            continue
        with open(ab, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                bid = r["bug.id"]
                bug_id = f"java/{proj}-{bid}"
                trig_path = os.path.join(base, "trigger_tests", bid)
                trace = open(trig_path, encoding="utf-8", errors="ignore").read() if os.path.isfile(trig_path) else ""
                mod_path = os.path.join(base, "modified_classes", f"{bid}.src")
                mod_classes = (
                    [l.strip() for l in open(mod_path, encoding="utf-8", errors="ignore") if l.strip()]
                    if os.path.isfile(mod_path)
                    else []
                )
                rep = reports_cache.get(bug_id, {})
                rep_text = ""
                if rep.get("summary") or rep.get("description"):
                    rep_text = f"{rep.get('summary', '')}\n\n{rep.get('description', '')}".strip()

                out.append(
                    BugInstance(
                        bug_id=bug_id,
                        dataset="Defects4J",
                        language="java",
                        project=proj,
                        report_text=rep_text,
                        trace_text=trace,
                        snapshot=r["revision.id.buggy"],
                        fix_commit=r["revision.id.fixed"],
                        repo_path=repo_path,
                        relevant_files=mod_classes,  # class names, resolved against repo ls-tree
                        has_report_text=bool(rep_text),
                        has_trace=bool(trace.strip()),
                        report_url=r.get("report.url", ""),
                    )
                )
    return out


def load_bugsinpy_bugs(
    bip_root: str,
    repos_root: str,
    projects: List[str],
    reports_cache: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[BugInstance]:
    """Load BugsInPy bugs with metadata, test runner hints, and cached issue/PR reports."""
    reports_cache = reports_cache or {}
    out: List[BugInstance] = []
    for proj in projects:
        repo_path = os.path.join(repos_root, proj)
        if not os.path.exists(repo_path):
            continue
        bugs_dir = os.path.join(bip_root, "projects", proj, "bugs")
        if not os.path.isdir(bugs_dir):
            continue
        bids = sorted(
            [b for b in os.listdir(bugs_dir) if os.path.isdir(os.path.join(bugs_dir, b))],
            key=lambda x: int(x) if x.isdigit() else x,
        )
        for bid in bids:
            bd = os.path.join(bugs_dir, bid)
            info_txt = open(os.path.join(bd, "bug.info"), encoding="utf-8", errors="ignore").read()
            info = dict(re.findall(r'(\w+)="([^"]*)"', info_txt))
            run_txt = open(os.path.join(bd, "run_test.sh"), encoding="utf-8", errors="ignore").read()
            patch_txt = open(os.path.join(bd, "bug_patch.txt"), encoding="utf-8", errors="ignore").read()
            files = re.findall(r"^diff --git a/(\S+) b/", patch_txt, flags=re.M)
            non_test_py = [p for p in files if p.endswith(".py") and not is_test_path(p)]
            bug_id = f"python/{proj}-{bid}"
            rep = reports_cache.get(bug_id, {})
            rep_text = ""
            if rep.get("summary") or rep.get("description"):
                rep_text = f"{rep.get('summary', '')}\n\n{rep.get('description', '')}".strip()

            test_file = info.get("test_file", "")
            test_ids = []
            if test_file:
                test_ids.append(os.path.basename(test_file).replace(".py", ""))
            for line in run_txt.splitlines():
                for tok in line.split():
                    if "::" in tok:
                        test_ids.extend([p for p in tok.split("::") if p])

            out.append(
                BugInstance(
                    bug_id=bug_id,
                    dataset="BugsInPy",
                    language="python",
                    project=proj,
                    report_text=rep_text,
                    trace_text=f"{run_txt}\n{test_file}".strip() if not rep_text else "",
                    snapshot=info.get("buggy_commit_id", ""),
                    fix_commit=info.get("fixed_commit_id", ""),
                    repo_path=repo_path,
                    relevant_files=non_test_py,
                    test_identifiers=list(dict.fromkeys(test_ids)),
                    has_report_text=bool(rep_text),
                    has_trace=False,
                )
            )
    return out


def resolve_bug_candidates_and_gt(
    bug: BugInstance,
    d4j_root: Optional[str] = None,
    bip_root: Optional[str] = None,
    extract_methods: bool = True,
    ast_cache: Optional[Dict[str, Tuple[CodeChunk, List[CodeChunk]]]] = None,
) -> Tuple[bool, str, List[CodeChunk], List[CodeChunk], Set[str], Set[str]]:
    """Verify leakage, list pre-fix candidates, chunk with tree-sitter, and resolve file/method GT."""
    ok, reason = check_no_leakage(bug.repo_path, bug.snapshot, bug.fix_commit)
    if not ok:
        return False, reason, [], [], set(), set()

    all_paths = run_git(bug.repo_path, "ls-tree", "-r", "--name-only", bug.snapshot).stdout.decode(
        "utf-8", errors="ignore"
    ).splitlines()
    cands = filter_source_candidates(all_paths, bug.language)
    if not cands:
        return False, "no_candidates", [], [], set(), set()

    if bug.language == "java" and bug.dataset == "Defects4J":
        gt_files: Set[str] = set()
        for cls_name in bug.relevant_files:
            suf = cls_name.split("$")[0].replace(".", "/") + ".java"
            gt_files |= {c for c in cands if c.endswith("/" + suf) or c == suf}
    else:
        gt_files = {p for p in bug.relevant_files if p in cands}

    if not gt_files:
        return False, "gt_not_in_snapshot", [], [], set(), set()

    blobs = read_blobs_at_commit(bug.repo_path, bug.snapshot, cands)
    file_chunks: List[CodeChunk] = []
    method_chunks: List[CodeChunk] = []
    methods_by_file: Dict[str, List[CodeChunk]] = {}

    for p in cands:
        sha, src = blobs.get(p, ("", ""))
        if extract_methods:
            cache_key = f"{sha}:{p}" if sha else ""
            if ast_cache is not None and cache_key and cache_key in ast_cache:
                fc, mcs = ast_cache[cache_key]
            else:
                fc, mcs = chunk_source_file(p, src, bug.language)
                if ast_cache is not None and cache_key:
                    ast_cache[cache_key] = (fc, mcs)
            file_chunks.append(fc)
            method_chunks.extend(mcs)
            methods_by_file[p] = mcs
        else:
            file_chunks.append(
                CodeChunk(
                    chunk_id=p,
                    file_path=p,
                    language=bug.language,
                    granularity="file",
                    line_count=len(src.splitlines()),
                    text=src,
                )
            )

    gt_methods: Set[str] = set()
    if extract_methods:
        patch_txt = ""
        if bug.dataset == "Defects4J" and d4j_root:
            proj, bid = bug.bug_id.split("/", 1)[1].split("-", 1)
            pp = os.path.join(d4j_root, "framework", "projects", proj, "patches", f"{bid}.src.patch")
            if os.path.isfile(pp):
                patch_txt = open(pp, encoding="utf-8", errors="ignore").read()
        elif bug.dataset == "BugsInPy" and bip_root:
            proj, bid = bug.bug_id.split("/", 1)[1].split("-", 1)
            pp = os.path.join(bip_root, "projects", proj, "bugs", bid, "bug_patch.txt")
            if os.path.isfile(pp):
                patch_txt = open(pp, encoding="utf-8", errors="ignore").read()
        if patch_txt:
            gt_methods = set(extract_reliable_method_gt(methods_by_file, patch_txt, gt_files, bug.language))

    return True, "ok", file_chunks, method_chunks, gt_files, gt_methods
