<div align="center">

# Automated Bug Localization and Root Cause Analysis with Jira Integration: Cross-Language Evidence Fusion and Grounded Explanations

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Git](https://img.shields.io/badge/Git-Pre--Fix%20Snapshots-F05032?logo=git&logoColor=white)](src/features/extractor.py)
[![Tree-sitter](https://img.shields.io/badge/Tree--sitter-Java%20%26%20Python%20AST-orange)](src/indexing/code_chunker.py)
[![LightGBM](https://img.shields.io/badge/LightGBM-LambdaRank-2EAD33)](src/models/ranker.py)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20FP16%20%2F%20CPU%20FP32-EE4C2C?logo=pytorch&logoColor=white)](src/rca/analyzer.py)
[![Transformers](https://img.shields.io/badge/Transformers-Qwen2.5--Coder%20%26%20BLAZE-FFD21E?logo=huggingface&logoColor=black)](src/baselines/blaze_runner.py)
[![FastAPI](https://img.shields.io/badge/FastAPI-Webhook%20%26%20Console-009688?logo=fastapi&logoColor=white)](src/jira_service/app.py)

**Leakage-controlled cross-language bug localization evaluation paired with pre-fix line-bounds citation checks and a Jira triage prototype.**

[Overview](#-overview) • [Contributions](#-key-contributions) • [Tech Stack](#-technology-stack) • [Architecture](#-architecture) • [Key Results](#-key-results) • [Demo & API](#-demo--jira-api) • [Quickstart](#-quickstart) • [Limitations](#-limitations)

</div>

---

## 🎯 Overview

Many bug-localization evaluations inflate accuracy by leaking post-fix commits, directory path strings, or test-name shortcuts (`TestFoo -> Foo`) unavailable when a real issue is reported.

This project focuses on **leakage-controlled cross-language bug localization** across **Java and Python** integrated with a **snapshot-grounded evidence checker and Jira triage prototype** (rather than high-accuracy autonomous root-cause generation):
1. Extracts candidate files and AST methods strictly at `buggy_commit` via `git cat-file --batch`.
2. Trains LightGBM `LambdaRank` over a **shared 16-feature cross-language evidence schema** (without directory path features, isolating `test_name_overlap` as a 17th audit signal).
3. Verifies `[file:start-end]` RCA citations against exact pre-fix snapshot line bounds and formats Jira comments via FastAPI.

---

## 💡 Key Contributions

- **Pre-Fix Leakage Controls:** Source blobs are read via `git cat-file --batch`, commit-ancestry checks (`git merge-base --is-ancestor`) exclude post-fix ancestry leaks, and history mining restricts commits to `commit_ts <= buggy_ts` within 365 days ([`src/features/extractor.py`](src/features/extractor.py)).
- **Shared Cross-Language Schema + Shortcut Audit:** Avoids directory path strings in primary ranking while isolating normalized basename-stem test overlap (`test_name_overlap`) as a 17th diagnostic feature to quantify shortcut inflation.
- **Zero-Shot Java-to-Python Transfer:** Unified `tree-sitter` AST chunking and trace normalization allow a ranker trained on `104` Java development bugs to transfer zero-shot to BugsInPy Python bugs (`MRR 0.669` on `n=195` locked bugs, despite BugsInPy lacking runtime stack traces).
- **Pre-Fix Line-Bounds Citation Verifier & Jira Triage Prototype:** Checks `[file:start-end]` line references for existence against pre-fix git snapshots (`95.9%` of cited lines valid in-snapshot under Condition B, without asserting causal/semantic entailment) and exposes `/analyze`, `/webhook/jira`, and a web console.

---

## 🛠 Technology Stack

Every technology below is directly wired into the localization engine, evaluation harness, or Jira web service:

| Layer | Technology | Version / Spec | Role in System | Primary Module |
| :--- | :--- | :--- | :--- | :--- |
| **Core Runtime & VCS** | **Python** & **Git** | `Python 3.11+`, `git cat-file --batch` | Core runtime; pre-fix blob extraction, `merge-base --is-ancestor` checks & 365-day history mining | [`src/features/extractor.py`](src/features/extractor.py) |
| **AST Code Indexing** | **Tree-sitter** | `tree-sitter >= 0.23.0` (`-java`, `-python`) | AST parsing into unified file-level & method-level `CodeChunk` units | [`src/indexing/code_chunker.py`](src/indexing/code_chunker.py) |
| **Learning-to-Rank** | **LightGBM** | `lightgbm >= 4.3.0` | Pairwise `LGBMRanker` (`LambdaRank`, `n_estimators=200`, `num_leaves=15`, graded relevance `0..3`) | [`src/models/ranker.py`](src/models/ranker.py) |
| **Statistical Suite** | **NumPy** & **SciPy** | `numpy == 1.26.4`, `scipy >= 1.11.0` | Feature vectors, paired Wilcoxon signed-rank tests, Holm-Bonferroni correction & bootstrap CIs | [`src/models/ranker.py`](src/models/ranker.py) |
| **Neural Models** | **PyTorch**, **Transformers** & **Safetensors** | `torch >= 2.5.0`, `transformers >= 4.45.0`, `einops >= 0.8.0` | FP16 on CUDA GPU / FP32 on CPU for **Qwen2.5-Coder-0.5B-Instruct** (RCA) and public **BLAZE (`CodeSage-small`)** | [`src/rca/analyzer.py`](src/rca/analyzer.py), [`src/baselines/blaze_runner.py`](src/baselines/blaze_runner.py) |
| **Web API & Console** | **FastAPI**, **Uvicorn**, **Pydantic** & **HTML/CSS/JS** | `fastapi >= 0.110.0`, `uvicorn >= 0.27.0`, `pydantic >= 2.5.0` | Endpoints (`/analyze`, `/webhook/jira`, `/`), schema validation, rate limiting & dashboard | [`src/jira_service/app.py`](src/jira_service/app.py) |
| **Data Audit & Plots** | **pandas**, **DuckDB**, **Requests** & **Matplotlib** | `pandas >= 2.2.0`, `duckdb >= 1.0.0`, `matplotlib >= 3.8.0` | BeetleBox Parquet audit (`read_parquet`), issue report hydration, aggregations & 300-DPI figures | [`scripts/run_blaze_and_beetlebox.py`](scripts/run_blaze_and_beetlebox.py), [`scripts/generate_figures_and_tables.py`](scripts/generate_figures_and_tables.py) |
| **Testing** | **pytest** & **httpx** | `pytest >= 8.0.0`, `httpx >= 0.27.0` | Unit, AST-chunker, leakage-guard, RCA-verifier, FastAPI `TestClient` & security tests | [`tests/test_pipeline.py`](tests/test_pipeline.py) |

---

## 🏗 Architecture

![End-to-End Architecture](results/figures/fig1_architecture.png)
*Figure 1: End-to-end architecture pairing `tree-sitter` pre-fix AST indexing, the shared cross-language evidence schema, pairwise `LambdaRank`, and pre-fix snapshot citation verification for Jira triage.*

```mermaid
flowchart LR
    A[Bug Report / Stack Trace / Jira Payload] --> B[Query & Trace Parser]
    C[(Pre-Fix Git Repo @ buggy_commit)] -->|git cat-file --batch| D[Tree-sitter AST Chunker]
    C -->|history <= buggy_ts| E[Pre-Fix Change History]
    B --> F[16-Core + 1 Audit Feature Schema]
    D --> F
    E --> F
    F --> G[LightGBM LambdaRank: Files & Methods]
    G --> H[Top-3 Chunks -> Grounded 8-Class RCA]
    H --> I[Pre-Fix Snapshot Citation Verifier]
    I --> J[FastAPI Console & Jira Comment]
```

**Pipeline Summary:**
- **Ingestion ([`query_parser.py`](src/preprocessing/query_parser.py)) & Indexing ([`code_chunker.py`](src/indexing/code_chunker.py)):** Separates natural-language text, logs, identifiers, and Java/Python stack frames while extracting file and method AST chunks strictly at `buggy_commit`.
- **16+1 Evidence Schema ([`extractor.py`](src/features/extractor.py)):** Fuses **Lexical BM25** (`3`), **AST-Structured IR** (`3`), **Stack Trace & Exception** (`4`, using basename stem matching—no full path features), **Pre-Fix History** (`4`), and **Size & Density** (`2`), plus isolated `test_name_overlap` (`+1`). *Full feature math in [`docs/experiments.md`](docs/experiments.md#2-shared-16--1-cross-language-evidence-schema).*

---

## 📊 Key Results

Evaluated on strictly held-out projects (`Locked-Capped <= 35 bugs/project`, applied **after** integrity filtering; `Chart` in Java and `pandas` in Python had `0` surviving bugs due to missing upstream pre-fix git hashes, leaving `11/12` Java and `8/9` Python locked projects). *Complete accounting (including BeetleBox `20,636` -> `8,318` Java+Py subset), standardized Wilcoxon/Holm/bootstrap statistics, and ablation matrices live in [`docs/experiments.md`](docs/experiments.md).*

### File-Level Localization (`Locked-Capped`, No Shortcuts)

| Ranker | Training Cohort | Java Top-1 (`n=318`) | Java Top-5 | Java MRR | Python Top-1 (`n=195`) | Python Top-5 | Python MRR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | — | 0.013 | 0.050 | 0.046 | 0.010 | 0.041 | 0.042 |
| Okapi BM25 | Unsupervised | 0.167 | 0.465 | 0.316 | 0.441 | 0.779 | 0.585 |
| **BLUiR-Struct** | Unsupervised | **0.396** | **0.733** | **0.543** | 0.528 | **0.810** | 0.652 |
| Fixed-Weight Hybrid | Unsupervised | 0.217 | 0.506 | 0.356 | 0.482 | 0.805 | 0.624 |
| Within-Java LambdaRank | `104` Java dev bugs | 0.346 | 0.638 | 0.478 | — | — | — |
| Within-Python LambdaRank | `79` Py dev bugs | — | — | — | 0.436 | 0.733 | 0.572 |
| **Zero-Shot Java → Py LTR** | `104` Java dev bugs | — | — | — | **0.600** | 0.733 | **0.669** |
| Zero-Shot Py → Java LTR | `79` Py dev bugs | 0.214 | 0.566 | 0.365 | — | — | — |

**Key Takeaways:**
- **Overall Best vs. Learned Model Results:** Unsupervised **BLUiR-Struct achieves the highest overall Java MRR (`0.543`)**, ahead of Within-Java `LambdaRank` (`0.478`, `Holm p = 9.36e-05`). In Python, **Within-Python `LambdaRank` (`0.572`) does not outperform unsupervised `BLUiR-Struct` (`0.652`), `Fixed-Weight Hybrid` (`0.624`), or `BM25` (`0.585`)**; rather, the research contribution is that the shared schema enables **Zero-Shot Java → Python LTR (`0.669`)**, with descriptively higher MRR across `7` of `8` Python projects (descriptive aggregates, not independent per-project tests).
- **Zero-Shot & BLAZE Statistical Clarification:** Within-Python `LambdaRank` (`0.572`) trains on `79` Python dev bugs (BugsInPy provides no runtime stack traces; ablation confirms removing all trace/exception features leaves Python `LambdaRank` MRR unchanged at `0.572`), whereas Zero-Shot Java→Python transfers `104` Java dev weights (`n=195`, **MRR `0.669`**; `n=40` BLAZE subset **MRR `0.656`** vs. BLAZE `0.411`, unadjusted Wilcoxon `p = 0.0109`). On Java BLAZE (`n=50`), the paired Wilcoxon signed-rank test and percentile bootstrap summarize different aspects of the paired differences: the Wilcoxon test (`0.507` vs. `0.377`) does not reject its zero-location-shift null at the 0.05 level (`p = 0.0707`), whereas the 10,000-sample percentile bootstrap interval estimates the arithmetic mean paired difference (`+0.130`) and excludes zero (`[+0.020, +0.242]`). The two procedures therefore provide different inferential signals; we do not describe this Java comparison as statistically significant.

![Locked Test Comparison](results/figures/fig2_locked_test_comparison.png)
*Figure 2: File-level no-shortcut comparison (`Locked-Capped` `n=318` Java / `n=195` Python; `BLAZE (TSE'25)` plotted from stratified matched subsets `n=50` Java / `n=40` Python), showing unsupervised `BLUiR-Struct` leading Java overall (`0.54`) and `Zero-Shot LTR` (`Java → Python`) leading Python (`0.67`).*

### Ablation, Shortcuts, Method-Level & Grounded RCA Highlights

- **Feature-Group Ablation:** Removing **Size & Density** improves Java MRR from `0.478` to **`0.543`** (`Top-1 0.409`, `Top-5 0.704`), suggesting these features may introduce repository-size bias in the evaluated setting.
- **Shortcut Inflation & Uncapped Real Reports:** Adding `test_name_overlap` inflates Python Evidence-Only MRR from `0.063` to `0.653` (`+0.590`). On uncapped Java real reports (`n=461`), `Report+Trace` `LambdaRank` achieves **MRR `0.478`** (`Holm p = 0.0497` vs. Hybrid `0.430`), whereas on `Report-Only` queries lexical Fixed Hybrid (`0.462`) and BM25 (`0.461`) beat `LambdaRank` (`0.393`).
- **Method-Level (`Locked-Capped`):** Within-Java `LambdaRank` reaches **MRR `0.315`** (`n=247`, `Top-5 0.433`), beating Fixed Hybrid (`0.249`, `Holm p = 0.0101`). On Python (`n=132`), Zero-Shot Java→Python `LambdaRank` (`0.391`) vs. Within-Python (`0.330`, `ΔMRR = +0.061`, 95% CI `[+0.005, +0.116]`) is **not significant after Holm correction (`p = 0.1235`)**.
- **Grounded RCA Pilot (`n=20`):** Retrieved chunks (`Condition B`) achieve **`100%` citation coverage (`20/20`)**, **`90.0%` (`18/20`) structural validity**, and **`95.9%` (`47/49`) snapshot line-bounds validity across the combined pipeline** (`13/20` falling back to deterministic evidence, measuring line existence rather than autonomous LLM precision or semantic support). Under `A_plain`, `90.0%` structural pass reflects empty-citation defaults (`2/20` coverage). Exact-match 8-class accuracy of the combined Condition B pipeline against adjudicated human ground truth is **`15.0%` (`3/20`)**, whereas inter-annotator agreement between the two human reviewers is **`65.0%` (`13/20`, `κ = 0.462`)**; see [`docs/experiments.md`](docs/experiments.md#5-grounded-8-class-rca-pilot-n20-citation-metrics--jira-replay-n30).

![Feature Group Ablation](results/figures/fig3_ablation.png)
*Figure 3: Leave-one-group-out ablation on `Locked-Capped` (`n=318` Java, `n=195` Python), showing AST drop in Java (`0.478 -> 0.405`), BM25 drop in Python (`0.572 -> 0.485`), and Java gain when removing Size & Density (`0.543`).*

![Shortcut Sensitivity and Cross-Language Transfer](results/figures/fig4_shortcuts_and_transfer.png)
*Figure 4: Left: Test-name shortcut inflation (`With` vs. `No Shortcuts`) across Java and Python `Locked-Capped`. Right: Cross-language transfer showing Java→Python zero-shot (`0.669`) outperforming within-Python (`0.572`).*

---

## 🖥 Demo & Jira API

Replaying **30 Apache Jira issues** (`28` Collections + `2` Compress—all **`30/30` drawn from the overlapping Defects4J locked-test cohort**, not a separate disjoint dataset) through FastAPI `TestClient` with deterministic RCA yields **Top-1 `0.567`, Top-5 `0.767`, Top-10 `0.833`, MRR `0.649`**, **`100.0%`** snapshot citation validity, and **median latency `0.60s`** (`p95 0.91s`; note small sample size `n=30` without neural LLM latency).

![Jira Replay Latency](results/figures/fig5_jira_latency.png)
*Figure 5: Jira replay latency across `n=30` overlapping Collections/Compress issues via FastAPI `TestClient` with deterministic RCA: (a) end-to-end latency distribution (median `0.60s`, p95 `0.91s`), and (b) latency vs. candidate source files in the repository (`~55–320` files).*

With the local API running and `commons-collections.git` present under `datasets/defects4j/project_repos/`, querying `COLLECTIONS-217` (ground-truth fix patch: `Flat3Map.java` in `EntrySetIterator.setValue` lines `803–813` and `FlatMapIterator.setValue` lines `651–660`):

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "issue_key": "COLLECTIONS-217",
    "language": "java",
    "repo_path": "datasets/defects4j/project_repos/commons-collections.git",
    "snapshot_commit": "b1cd358495cae3df8e0e32147ef433cce83390c8",
    "summary": "Flat3Map.Entry.setValue() overwrites other Entry values",
    "description": "Flat3Map.java setValue(Object value) checks canRemove == false and switch (nextIndex) falls through case 3, case 2, case 1 instead of returning.",
    "stack_trace": "junit.framework.AssertionFailedError: expected:<10> but was:<NewValue>\n\tat org.apache.commons.collections.map.TestFlat3Map.testEntryIteratorSetValue2(TestFlat3Map.java:630)"
  }'
```

<details>
<summary><strong>📦 Sample Live JSON Response (<code>COLLECTIONS-217</code>)</strong></summary>

```json
{
  "issue_key": "COLLECTIONS-217",
  "language": "java",
  "ranker": "LambdaRank (java)",
  "n_candidates": 273,
  "top_files": [
    {
      "rank": 1,
      "file_path": "src/java/org/apache/commons/collections/map/Flat3Map.java",
      "score": 1.183,
      "bm25": 1.0,
      "trace_signal": 0.0,
      "history_signal": 0.1371
    },
    {
      "rank": 2,
      "file_path": "src/java/org/apache/commons/collections/map/UnmodifiableOrderedMap.java",
      "score": -0.1711,
      "bm25": 0.217,
      "trace_signal": 0.0,
      "history_signal": 0.0
    }
  ],
  "top_methods": [
    {
      "rank": 1,
      "chunk_id": "src/java/org/apache/commons/collections/map/Flat3Map.java::EntrySetIterator.setValue:798",
      "file_path": "src/java/org/apache/commons/collections/map/Flat3Map.java",
      "qualified_name": "EntrySetIterator.setValue",
      "lines": "798-812",
      "score": 0.5349
    },
    {
      "rank": 2,
      "chunk_id": "src/java/org/apache/commons/collections/map/Flat3Map.java::EntrySetIterator.getValue:783",
      "file_path": "src/java/org/apache/commons/collections/map/Flat3Map.java",
      "qualified_name": "EntrySetIterator.getValue",
      "lines": "783-796",
      "score": 0.5259
    }
  ],
  "root_cause": {
    "category": "incorrect_condition_or_logic",
    "explanation": "Based on the reported failure and retrieved context in src/java/org/apache/commons/collections/map/Flat3Map.java, the defect aligns with incorrect_condition_or_logic (...). Supporting snapshot evidence: [src/java/org/apache/commons/collections/map/Flat3Map.java:16-16], [src/java/org/apache/commons/collections/map/UnmodifiableOrderedMap.java:16-16], [src/java/org/apache/commons/collections/map/FixedSizeSortedMap.java:16-16].",
    "citations": [
      {
        "file_path": "src/java/org/apache/commons/collections/map/Flat3Map.java",
        "start_line": 16,
        "end_line": 16,
        "valid_in_snapshot": true,
        "snippet": "package org.apache.commons.collections.map;"
      },
      {
        "file_path": "src/java/org/apache/commons/collections/map/UnmodifiableOrderedMap.java",
        "start_line": 16,
        "end_line": 16,
        "valid_in_snapshot": true,
        "snippet": "package org.apache.commons.collections.map;"
      },
      {
        "file_path": "src/java/org/apache/commons/collections/map/FixedSizeSortedMap.java",
        "start_line": 16,
        "end_line": 16,
        "valid_in_snapshot": true,
        "snippet": "package org.apache.commons.collections.map;"
      }
    ],
    "all_citations_valid": true
  },
  "latency_ms": 671.09
}
```

> *Note on this output:* Localization ranks the ground-truth file (`Flat3Map.java`) and target method (`EntrySetIterator.setValue:798-812`) at Rank 1. Meanwhile, the deterministic RCA heuristic attaches `citations` pointing to verified package headers (`line 16`, `valid_in_snapshot: true`)—illustrating that `all_citations_valid: true` confirms **structural snapshot line-bounds existence**, not semantic support for the bug fix lines (`803–813`).

</details>

---

## 🚀 Quickstart

### Track A: API Service & Regression Tests (Runs Immediately on CPU)

- **Requirements:** `Python 3.11+`, `Git` on `PATH`, CPU only (`~16 GB` RAM recommended; no GPU needed).
- **Pre-trained Models Included Locally:** [`results/lambdarank_java.pkl`](results/lambdarank_java.pkl) and [`results/lambdarank_python.pkl`](results/lambdarank_python.pkl) exist under `results/` (and are not ignored by [`.gitignore`](.gitignore)); if absent, [`app.py`](src/jira_service/app.py) falls back automatically to `Fixed-Weight Hybrid`.
- **Fallback When Repositories Are Missing:** `/analyze` requires a local git clone inside `BUGLOC_ALLOWED_REPO_ROOTS` (default `datasets/`); otherwise it returns `HTTP 403` (outside allowed root) or `HTTP 400` (`Repository not found`). Regression tests construct temporary git repositories and run standalone.

```bash
pip install -r requirements.txt
pytest -q tests/test_pipeline.py
uvicorn src.jira_service.app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** for the interactive triage dashboard.

### Track B: Full Offline Benchmark Suite (Optional Datasets & GPU)

- **External Datasets:** Place Defects4J, BugsInPy, and BeetleBox clones under `datasets/` (~`3.25 GB`, excluded from Git).
- **Hardware:** `LambdaRank`, IR baselines, and AST experiments run on CPU; an optional **CUDA GPU (`6 GB+` VRAM, FP16)** accelerates `Qwen2.5-Coder-0.5B-Instruct` RCA and `BLAZE` baseline runs.

---

## ⚙️ Configuration & Datasets

### Security Controls & Default Auth Posture

| Control / Env Variable | Default | Behavior |
| :--- | :--- | :--- |
| `JIRA_WEBHOOK_TOKEN` | *(unset)* | **Auth disabled by default for local testing.** When set, requires constant-time `X-API-Key` or `Authorization: Bearer` on `/analyze` and `/webhook/jira` (`HTTP 401`). |
| `JIRA_WEBHOOK_SECRET` | *(unset)* | **HMAC check disabled by default.** When set, verifies `X-Hub-Signature-256` HMAC-SHA256 payload digests (`HTTP 401`). |
| `BUGLOC_ALLOWED_REPO_ROOTS` | `<repo>/datasets` | Canonical `realpath` allowlist rejecting paths outside approved directories (`HTTP 403`). |
| `BUGLOC_RATE_LIMIT_RPM` | `60` | Per-client sliding-window limiter (`0` disables; returns `HTTP 429`). |
| Commit Ref & Cache Guards | Always On | Rejects option-injection (`-`), whitespace, and `..` git refs (`HTTP 400`); bounds `AST_BLOB_CACHE` at `2,000` entries; sets CSP & `nosniff`/`DENY` headers. |

```bash
export BUGLOC_ALLOWED_REPO_ROOTS="/path/to/datasets"
export JIRA_WEBHOOK_TOKEN="replace-with-strong-random-token"
export JIRA_WEBHOOK_SECRET="replace-with-webhook-hmac-secret"
export BUGLOC_RATE_LIMIT_RPM=60
```

### Dataset Sources & Exclusions

- **Benchmarks Used:** **Defects4J** (`854` raw Java bugs), **BugsInPy** (`501` raw Python bugs), and **BeetleBox** (`20,636` multi-language rows -> `8,318` Java+Python language slice) are excluded from Git via `.gitignore` and governed by their upstream benchmark licenses.
- **Filtering Order:** Integrity verification runs **first** (removing all `26` `Chart` bugs in Java and `169` `pandas` bugs in Python for missing upstream commits, leaving `11/12` Java and `8/9` Python locked projects), **followed by** the `<= 35 bugs/project` cap (`318` Java / `195` Python `Locked-Capped`). Full accounting in [`docs/experiments.md`](docs/experiments.md#1-audited-dataset-accounting-exclusions--evaluation-cohorts).

---

## 🧪 Reproducibility

*(Requires populated `datasets/` directory and [`frozen_split.json`](frozen_split.json).)*

```bash
python scripts/audit_datasets.py                               # -> results/dataset_audit.json
python scripts/fetch_real_reports.py                           # -> datasets/reports_cache.json
python scripts/run_full_experiments.py --max_locked_per_proj 35  # -> results/full_experiment_results.json, lambdarank_*.pkl
python scripts/run_blaze_and_beetlebox.py                      # -> results/blaze_baseline_results.json, beetlebox_audit.json
python scripts/run_rca_and_jira_replay.py                      # -> results/rca_pilot_summary.json, jira_replay_summary.json
python scripts/generate_figures_and_tables.py                  # -> results/figures/*.png, *.csv
```

---

## ⚠️ Limitations

- **0.5B SLM Classification Ceiling:** Exact-match 8-class accuracy of the combined Condition B pipeline against adjudicated human ground truth is **`15.0%` (`3/20`)** (human inter-annotator agreement: `65.0%` / `13/20`, `κ = 0.462`). Under the retrieved Top-3 condition (Condition B), `Qwen2.5-Coder-0.5B-Instruct` failed to emit valid JSON on all `10` Java pilot cases, requiring deterministic fallback. Pre-fix citation checks verify line-range existence in the snapshot, not semantic or causal correctness.
- **Report-Only & Size Bias Trade-Offs:** Without traces (`Report-Only`, `n=461`), unsupervised Fixed Hybrid (`0.462`) and BM25 (`0.461`) beat `LambdaRank` (`0.393`), while removing `Size & Density` lifts Java `LambdaRank` MRR (`0.478 -> 0.543`).
- **Misleading Traces & Sampling Concentration:** Stack-trace alignment assumes crash frames fall near the defect; misleading traces are not filtered beyond stdlib rules. Additionally, `169` Python `pandas` bugs were dropped for missing hashes, and the `n=30` Jira replay is concentrated in Commons Collections (`28/30` overlapping locked-test issues) using `TestClient` with deterministic RCA.

---

## 📁 Repository Structure

```text
├── .gitignore                        # Excludes datasets/, paper DOCX/PDFs, large caches & local receipts
├── requirements.txt                  # Python dependencies
├── frozen_split.json                 # Locked project-level & chronological 70/30 splits
├── docs/experiments.md               # Full dataset accounting, standardized stats, p-values & extended tables
├── src/
│   ├── common/schema.py              # BugInstance, CodeChunk, Citation & 8-class RCA schemas
│   ├── datasets/loaders.py           # Defects4J, BugsInPy & AST patch-hunk ground-truth loaders
│   ├── preprocessing/query_parser.py # Java/Python stack-trace normalizer & identifier splitter
│   ├── indexing/code_chunker.py      # Tree-sitter pre-fix file & method AST chunker
│   ├── features/extractor.py         # 16+1 schema extractor & git cat-file / history leakage guards
│   ├── models/ranker.py              # Baselines, LightGBM LambdaRank & Wilcoxon/Holm/bootstrap suite
│   ├── baselines/blaze_runner.py     # Public BLAZE (CodeSage-small) zero-shot baseline runner
│   ├── rca/analyzer.py               # Grounded 8-class RCA (0.5B SLM + deterministic fallback) & verifier
│   └── jira_service/app.py           # Security-hardened FastAPI webhook, /analyze API & web console
├── scripts/                          # Audit, report hydration, experiment, BLAZE & figure scripts
├── tests/test_pipeline.py            # Core regression test suite (5 unit, API, RCA & security checks)
├── pilot/                            # Exploratory dev-pilot scripts & label validation sheets
└── results/                          # Trained LightGBM models (.pkl), verified CSV/JSONs & figures/
```

---

## 📄 Paper, Citation, License & Authors

- **Paper & Citation:** Research manuscript and BibTeX citation details will be linked here once publicly published.
- **License:** No repository `LICENSE` file is currently included; downstream benchmark datasets remain governed by their upstream licenses.

**Authors:**
- **Vishalini P G** — SRM Institute of Science and Technology, Chennai, India
- **Dharshini Praveen Kumar** — SRM Institute of Science and Technology, Chennai, India
- **Dr. Sibi Amaran** — SRM Institute of Science and Technology, Chennai, India
- **Preyanka Lakshme R S** — Sathyabama Institute of Science and Technology, Chennai, India
