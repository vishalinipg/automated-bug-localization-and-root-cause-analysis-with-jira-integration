"""Unit tests for query parsing, tree-sitter chunking, citation verification, and Jira API."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.indexing.code_chunker import chunk_source_file
from src.preprocessing.query_parser import parse_query
from src.rca.analyzer import verify_citations


def test_java_parsing_and_chunking():
    trace = (
        "--- org.apache.commons.lang3.NumberUtilsTest::testCreateNumber\n"
        "java.lang.NumberFormatException: For input string: \"1.1L\"\n"
        "\tat java.lang.NumberFormatException.forInputString(NumberFormatException.java:65)\n"
        "\tat org.apache.commons.lang3.math.NumberUtils.createNumber(NumberUtils.java:490)\n"
    )
    pq = parse_query("createNumber fails on trailing dot", trace, "java", include_test_shortcuts=False)
    assert "NumberFormatException" in pq.exception_types
    assert len(pq.frames) == 1
    assert pq.frames[0].file_hint == "NumberUtils"
    assert pq.frames[0].method_hint == "createNumber"
    assert pq.test_identifiers == []

    java_src = (
        "package org.apache.commons.lang3.math;\n"
        "public class NumberUtils {\n"
        "  public static Number createNumber(String str) {\n"
        "    if (str == null) return null;\n"
        "    return 0;\n"
        "  }\n"
        "}\n"
    )
    fc, mcs = chunk_source_file("src/NumberUtils.java", java_src, "java")
    assert fc.granularity == "file"
    assert len(mcs) == 1
    assert mcs[0].qualified_name == "NumberUtils.createNumber"
    assert mcs[0].start_line == 3


def test_python_parsing_and_chunking():
    trace = (
        'Traceback (most recent call last):\n'
        '  File "tqdm/_tqdm.py", line 323, in __init__\n'
        'TypeError: unsupported operand type(s) for *=: "NoneType" and "int"\n'
    )
    pq = parse_query("", trace, "python", include_test_shortcuts=False)
    assert "TypeError" in pq.exception_types
    assert len(pq.frames) == 1
    assert pq.frames[0].file_hint == "_tqdm"
    assert pq.frames[0].method_hint == "__init__"

    py_src = (
        "class Tqdm:\n"
        "    def __init__(self, total=None):\n"
        "        \"\"\"Init bar.\"\"\"\n"
        "        self.total = total\n"
    )
    fc, mcs = chunk_source_file("tqdm/_tqdm.py", py_src, "python")
    assert len(mcs) == 1
    assert mcs[0].qualified_name == "Tqdm.__init__"


def test_citation_verification():
    lines_by_file = {"a.py": ["def f():", "    return 1", ""]}
    cites = verify_citations(
        [{"file_path": "a.py", "start_line": 1, "end_line": 2}, {"file_path": "missing.py", "start_line": 1, "end_line": 1}],
        "Check [a.py:2] and [a.py:99]",
        lines_by_file,
    )
    valid = [c for c in cites if c.valid_in_snapshot]
    invalid = [c for c in cites if not c.valid_in_snapshot]
    assert len(valid) == 2
    assert len(invalid) == 2


def test_jira_dashboard_and_webhook():
    from fastapi.testclient import TestClient
    from src.jira_service.app import app

    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Automated Bug Localization" in r_home.text

    repo_path = os.path.join(ROOT, "datasets", "defects4j", "project_repos", "commons-lang.git")
    if os.path.exists(repo_path):
        payload = {
            "issue": {
                "key": "LANG-TEST",
                "fields": {
                    "summary": "NumberUtils.createNumber fails on trailing dot",
                    "description": "java.lang.NumberFormatException in NumberUtils.createNumber",
                },
            },
            "language": "java",
            "repo_path": repo_path,
            "snapshot_commit": "HEAD",
            "top_k": 3,
        }
        r_wh = client.post("/webhook/jira", json=payload)
        assert r_wh.status_code == 200
        data = r_wh.json()
        assert len(data["top_files"]) == 3
        assert "jira_comment" in data
        assert data["latency_ms"] > 0


def test_security_controls(monkeypatch):
    from fastapi.testclient import TestClient
    from src.jira_service.app import app

    client = TestClient(app)

    # 1. Security headers on dashboard
    r_home = client.get("/")
    assert r_home.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_home.headers.get("X-Frame-Options") == "DENY"
    assert r_home.headers.get("Referrer-Policy") == "no-referrer"

    # 2. Path traversal outside datasets/ blocked with 403
    r_trav = client.post(
        "/analyze",
        json={
            "issue_key": "SEC-1",
            "summary": "Traversal test",
            "language": "java",
            "repo_path": "../../Windows",
            "snapshot_commit": "HEAD",
        },
    )
    assert r_trav.status_code == 403

    # 3. Git argument injection in snapshot_commit blocked with 400
    repo_path = os.path.join(ROOT, "datasets", "defects4j", "project_repos", "commons-lang.git")
    if os.path.exists(repo_path):
        r_ref = client.post(
            "/analyze",
            json={
                "issue_key": "SEC-2",
                "summary": "Flag injection test",
                "language": "java",
                "repo_path": repo_path,
                "snapshot_commit": "--upload-pack=calc.exe",
            },
        )
        assert r_ref.status_code == 400

    # 4. Optional bearer / API-key auth enforced when JIRA_WEBHOOK_TOKEN is set
    monkeypatch.setenv("JIRA_WEBHOOK_TOKEN", "test-secret-token")
    r_unauth = client.post(
        "/analyze",
        json={
            "issue_key": "SEC-3",
            "summary": "Auth check",
            "language": "java",
            "repo_path": "../../Windows",
            "snapshot_commit": "HEAD",
        },
    )
    assert r_unauth.status_code == 401
    r_auth_ok = client.post(
        "/analyze",
        headers={"X-API-Key": "test-secret-token"},
        json={
            "issue_key": "SEC-3",
            "summary": "Auth check",
            "language": "java",
            "repo_path": "../../Windows",
            "snapshot_commit": "HEAD",
        },
    )
    assert r_auth_ok.status_code == 403

    # 5. Bounds check on top_k
    monkeypatch.delenv("JIRA_WEBHOOK_TOKEN", raising=False)
    r_topk = client.post(
        "/analyze",
        json={
            "issue_key": "SEC-4",
            "summary": "Bounds check",
            "language": "java",
            "repo_path": "datasets/defects4j/project_repos/commons-lang.git",
            "snapshot_commit": "HEAD",
            "top_k": 500,
        },
    )
    assert r_topk.status_code == 422


