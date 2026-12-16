"""Language-independent query preprocessing with Java and Python trace adapters."""
import re
from typing import List, Tuple

from src.common.schema import ParsedQuery, StackFrame

STOP_WORDS = {
    "public", "private", "protected", "static", "final", "void", "return", "import",
    "package", "class", "new", "this", "int", "string", "null", "true", "false",
    "if", "else", "for", "while", "throws", "throw", "try", "catch", "extends",
    "implements", "def", "self", "from", "none", "elif", "in", "is", "not", "and",
    "or", "with", "as", "except", "raise", "pass", "lambda", "python", "unittest",
    "pytest", "tests", "test", "py", "java", "org", "com", "apache", "the", "of",
    "to", "a", "an", "at", "by", "on", "it", "be", "that", "are", "was", "were",
    "has", "have", "had", "for", "can", "will", "when", "where", "which", "from",
    "file", "line", "error", "exception", "failed", "failure",
}

JAVA_FRAMEWORK_PREFIXES = (
    "java.", "javax.", "jdk.", "sun.", "com.sun.", "org.junit.", "junit.",
    "org.testng.", "org.mockito.", "org.apache.maven.", "org.gradle.",
)

PY_FRAMEWORK_HINTS = (
    "site-packages/", "dist-packages/", "unittest/", "pytest/", "_pytest/",
    "pluggy/", "importlib/", "<frozen ",
)


def tokenize_identifiers(text: str) -> List[str]:
    """Split CamelCase and snake_case identifiers into lowercase non-stopword tokens."""
    if not text:
        return []
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    expanded = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", expanded)
    out: List[str] = []
    for tok in re.split(r"[^A-Za-z0-9]+", expanded.lower()):
        if len(tok) >= 2 and not tok.isdigit() and tok not in STOP_WORDS:
            out.append(tok)
    return out


def extract_camel_snake_identifiers(text: str) -> List[str]:
    """Extract raw code-like identifiers (CamelCase, dotted, or snake_case) from text."""
    if not text:
        return []
    candidates = re.findall(r"\b[A-Za-z_][A-Za-z0-9_$.]{2,80}\b", text)
    seen = set()
    out: List[str] = []
    for c in candidates:
        if "_" in c or "." in c or (any(ch.isupper() for ch in c[1:]) and any(ch.islower() for ch in c)):
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


def _parse_java_trace(text: str) -> Tuple[List[StackFrame], List[str], List[str], List[str], str, str]:
    frames: List[StackFrame] = []
    exc_types: List[str] = []
    exc_msgs: List[str] = []
    test_ids: List[str] = []
    trace_lines: List[str] = []
    nl_lines: List[str] = []

    depth = 0
    for line in text.splitlines():
        s = line.strip()
        m_test = re.match(r"^---\s*([\w.$]+)::(\w+)", s)
        if m_test:
            test_ids.append(m_test.group(1).split(".")[-1])
            test_ids.append(m_test.group(2))
            trace_lines.append(line)
            continue

        m_frame = re.match(r"^(?:at\s+)([\w.$<>]+)\.([\w$<>]+)\(([^():]+)(?::(\d+))?\)", s)
        if m_frame:
            fq_cls, meth, fname, lno = m_frame.groups()
            is_fw = fq_cls.startswith(JAVA_FRAMEWORK_PREFIXES) or fname in ("Native Method", "Unknown Source")
            cls_short = fq_cls.split(".")[-1].split("$")[0]
            file_hint = fname.replace(".java", "") if fname.endswith(".java") else cls_short
            frames.append(
                StackFrame(
                    file_hint=file_hint,
                    class_hint=cls_short,
                    method_hint=meth,
                    line_no=int(lno) if lno else None,
                    depth=depth,
                    is_framework=is_fw,
                )
            )
            if not is_fw:
                depth += 1
            trace_lines.append(line)
            continue

        m_exc = re.match(r"^(?:Caused by:\s*)?([a-zA-Z0-9_$.]*(?:Exception|Error|Throwable))(?::\s*(.*))?$", s)
        if m_exc:
            etype = m_exc.group(1).split(".")[-1]
            if etype not in exc_types:
                exc_types.append(etype)
            if m_exc.group(2):
                exc_msgs.append(m_exc.group(2).strip())
            trace_lines.append(line)
            continue

        if s.startswith("... ") and s.endswith(" more"):
            trace_lines.append(line)
            continue

        nl_lines.append(line)

    return frames, exc_types, exc_msgs, test_ids, "\n".join(nl_lines).strip(), "\n".join(trace_lines).strip()


def _parse_python_trace(text: str) -> Tuple[List[StackFrame], List[str], List[str], List[str], str, str]:
    frames: List[StackFrame] = []
    exc_types: List[str] = []
    exc_msgs: List[str] = []
    test_ids: List[str] = []
    trace_lines: List[str] = []
    nl_lines: List[str] = []

    depth = 0
    for line in text.splitlines():
        s = line.strip()
        m_file = re.match(r'^File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+(\S+)', s)
        if m_file:
            fpath, lno, func = m_file.groups()
            is_fw = any(h in fpath.replace("\\", "/") for h in PY_FRAMEWORK_HINTS)
            stem = fpath.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
            frames.append(
                StackFrame(
                    file_hint=stem,
                    class_hint="",
                    method_hint=func,
                    line_no=int(lno),
                    depth=depth,
                    is_framework=is_fw,
                )
            )
            if not is_fw:
                depth += 1
            trace_lines.append(line)
            continue

        m_pytest_frame = re.match(r"^([^:\s]+\.py):(\d+):\s*(?:in\s+(\S+))?", s)
        if m_pytest_frame:
            fpath, lno, func = m_pytest_frame.groups()
            is_fw = any(h in fpath.replace("\\", "/") for h in PY_FRAMEWORK_HINTS)
            stem = fpath.replace("\\", "/").split("/")[-1].rsplit(".", 1)[0]
            frames.append(
                StackFrame(
                    file_hint=stem,
                    class_hint="",
                    method_hint=func or "",
                    line_no=int(lno),
                    depth=depth,
                    is_framework=is_fw,
                )
            )
            if not is_fw:
                depth += 1
            trace_lines.append(line)
            continue

        m_exc = re.match(r"^(?:E\s+)?([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning|Fault))(?::\s*(.*))?$", s)
        if m_exc:
            etype = m_exc.group(1).split(".")[-1]
            if etype not in exc_types:
                exc_types.append(etype)
            if m_exc.group(2):
                exc_msgs.append(m_exc.group(2).strip())
            trace_lines.append(line)
            continue

        if s.startswith("Traceback (most recent call last):"):
            trace_lines.append(line)
            continue

        # pytest / unittest runner command hints
        m_test = re.findall(r"([\w/.-]+\.py)(?:::([\w.:-]+))?", s)
        for tf, tsym in m_test:
            if "test" in tf.lower() or "test" in tsym.lower():
                test_ids.append(tf.split("/")[-1].replace(".py", ""))
                if tsym:
                    test_ids.extend([p for p in re.split(r"::|\.", tsym) if p])

        nl_lines.append(line)

    return frames, exc_types, exc_msgs, test_ids, "\n".join(nl_lines).strip(), "\n".join(trace_lines).strip()


def parse_query(
    report_text: str,
    trace_text: str,
    language: str,
    include_test_shortcuts: bool = True,
    extra_test_ids: List[str] = None,
) -> ParsedQuery:
    """Parse bug report and stack trace into a unified ParsedQuery."""
    combined = "\n".join(x for x in (report_text, trace_text) if x)
    log_lines = [
        l for l in combined.splitlines()
        if re.match(r"^\s*(\d{4}-\d{2}-\d{2}|\[?(INFO|WARN|ERROR|DEBUG|FATAL)\]?)", l)
    ]

    if language == "java":
        frames, exc_types, exc_msgs, test_ids, nl_from_trace, tr_extracted = _parse_java_trace(trace_text or "")
        _, r_exc_types, r_exc_msgs, r_test_ids, nl_from_rep, _ = _parse_java_trace(report_text or "")
    elif language == "python":
        frames, exc_types, exc_msgs, test_ids, nl_from_trace, tr_extracted = _parse_python_trace(trace_text or "")
        _, r_exc_types, r_exc_msgs, r_test_ids, nl_from_rep, _ = _parse_python_trace(report_text or "")
    else:
        raise ValueError(f"Unsupported language: {language}")

    all_exc_types = list(dict.fromkeys(r_exc_types + exc_types))
    all_exc_msgs = list(dict.fromkeys(r_exc_msgs + exc_msgs))
    all_test_ids = list(dict.fromkeys((extra_test_ids or []) + r_test_ids + test_ids))

    nl_clean = nl_from_rep if report_text else ""
    if not include_test_shortcuts:
        # Remove failing test class/method header lines and explicit test identifiers
        nl_clean = re.sub(r"^--- .*$", "", nl_clean, flags=re.M)
        tr_extracted = re.sub(r"^--- .*$", "", tr_extracted, flags=re.M)
        all_test_ids = []
        frames = [f for f in frames if "test" not in f.file_hint.lower()]

    if not nl_clean and nl_from_trace:
        nl_clean = nl_from_trace
    if not include_test_shortcuts and all_exc_msgs and not report_text:
        nl_clean = " ".join(all_exc_types + all_exc_msgs)

    idents = extract_camel_snake_identifiers(combined)
    return ParsedQuery(
        raw_text=combined,
        nl_text=nl_clean,
        trace_text=tr_extracted,
        log_text="\n".join(log_lines),
        exception_types=all_exc_types,
        exception_messages=all_exc_msgs,
        frames=[f for f in frames if not f.is_framework],
        mentioned_identifiers=idents,
        test_identifiers=all_test_ids,
    )
