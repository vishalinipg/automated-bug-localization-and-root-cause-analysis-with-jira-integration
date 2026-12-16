"""Shared language-neutral data structures and taxonomy definitions."""
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


ROOT_CAUSE_TAXONOMY = [
    "null_or_missing_value",
    "incorrect_condition_or_logic",
    "api_misuse",
    "incorrect_state_or_initialization",
    "resource_or_concurrency",
    "configuration_or_environment",
    "other",
    "insufficient_evidence",
]

ROOT_CAUSE_DESCRIPTIONS = {
    "null_or_missing_value": "Null pointer / None dereference, missing key/field, or unhandled empty/absent input.",
    "incorrect_condition_or_logic": "Wrong boolean guard, boundary/off-by-one error, flawed arithmetic, or wrong branch logic.",
    "api_misuse": "Incorrect contract/arguments/assumptions when invoking an internal or external API or library method.",
    "incorrect_state_or_initialization": "Stale, uninitialized, mutated, or inconsistent object/variable state across calls.",
    "resource_or_concurrency": "Race condition, deadlock, unsynchronized shared state, leak, or I/O/stream exhaustion.",
    "configuration_or_environment": "Incorrect build, dependency, encoding, path, OS, or runtime configuration.",
    "other": "Defect with clear evidence that does not fit the primary categories above (e.g., typo, missing feature hook).",
    "insufficient_evidence": "Available report, trace, and retrieved code do not substantiate a single root cause.",
}


@dataclass
class StackFrame:
    file_hint: str
    class_hint: str
    method_hint: str
    line_no: Optional[int] = None
    depth: int = 0
    is_framework: bool = False


@dataclass
class ParsedQuery:
    raw_text: str
    nl_text: str
    trace_text: str
    log_text: str
    exception_types: List[str] = field(default_factory=list)
    exception_messages: List[str] = field(default_factory=list)
    frames: List[StackFrame] = field(default_factory=list)
    mentioned_identifiers: List[str] = field(default_factory=list)
    test_identifiers: List[str] = field(default_factory=list)


@dataclass
class CodeChunk:
    chunk_id: str
    file_path: str
    language: str
    granularity: str  # "file" or "method"
    class_name: str = ""
    method_name: str = ""
    qualified_name: str = ""
    start_line: int = 1
    end_line: int = 1
    line_count: int = 0
    signature: str = ""
    comments: str = ""
    identifiers: List[str] = field(default_factory=list)
    text: str = ""


@dataclass
class BugInstance:
    bug_id: str
    dataset: str
    language: str  # "java" or "python"
    project: str
    report_text: str
    trace_text: str
    snapshot: str  # pre-fix git commit
    fix_commit: str  # evaluation-only, never a feature
    repo_path: str
    relevant_files: List[str] = field(default_factory=list)
    relevant_methods: List[str] = field(default_factory=list)
    related_files: List[str] = field(default_factory=list)
    test_identifiers: List[str] = field(default_factory=list)
    has_report_text: bool = False
    has_trace: bool = False
    timestamp: int = 0
    report_url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceCitation:
    file_path: str
    start_line: int
    end_line: int
    snippet: str = ""
    valid_in_snapshot: bool = False
    reason: str = ""


@dataclass
class RootCausePrediction:
    bug_id: str
    condition: str  # "A_plain", "B_retrieved", "C_oracle"
    category: str
    explanation: str
    citations: List[EvidenceCitation] = field(default_factory=list)
    citation_valid_count: int = 0
    citation_total_count: int = 0
    all_citations_valid: bool = False
    backend: str = ""
    latency_ms: float = 0.0
