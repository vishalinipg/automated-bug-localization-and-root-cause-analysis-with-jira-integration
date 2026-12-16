# Detailed Experimental Results, Dataset Accounting & Statistical Audit

This technical reference accompanies the main [README](../README.md) and documents the exact dataset filtering pipeline, shared cross-language evidence schema, standardized hypothesis tests, ablations, and grounded RCA audit from verified result artifacts under [`results/`](../results/).

---

## 1. Audited Dataset Accounting, Exclusions & Evaluation Cohorts

Projects are partitioned into mutually exclusive **development** and **locked-test** sets ([`frozen_split.json`](../frozen_split.json)). Integrity filtering runs **first** (`resolve_bug_candidates_and_gt`); the deterministic `<= 35 bugs/project` cap is applied **after** integrity filtering to prevent large repositories from dominating pooled averages.

### Primary Splits & Complete Row Reconciliation

| Dataset | Partition / Scope | Raw Audited | Integrity Filtering & Exclusion Reasons | Surviving Valid Pool | Final Evaluated |
| :--- | :--- | :---: | :--- | :---: | :--- |
| **Defects4J** (Java) | **Development** (`5` proj: `Cli, Codec, Csv, Gson, Lang`) | `152` | `-3` (`dev_java:gt_not_in_snapshot`) | `149` (`5/5` proj) | **`104 train + 45 val`** (`149`) |
| **Defects4J** (Java) | **Locked Test** (`12` proj: `Chart` .. `Time`) | `702` | `-26` (`test_java:buggy_commit_missing`, **entire `Chart` project**), `-2` (`test_java:gt_not_in_snapshot`) | `674` (`11/12` proj) | **`318 Locked-Capped`** (`<= 35/proj` across `11` surviving proj; `Chart` = `0`) |
| **BugsInPy** (Python) | **Development** (`8` proj: `PySnooper` .. `tqdm`) | `114` | `0` excluded | `114` (`8/8` proj) | **`79 train + 35 val`** (`114`) |
| **BugsInPy** (Python) | **Locked Test** (`9` proj: `ansible` .. `youtube-dl`) | `387` | `-169` (`test_py:buggy_commit_missing`, **entire `pandas` project**), `-1` (`fix_is_ancestor`), `-1` (`gt_not_in_snapshot`) | `216` (`8/9` proj) | **`195 Locked-Capped`** (`<= 35/proj` across `8` surviving proj; `pandas` = `0`) |
| **BeetleBox** (Multi-Lang Audit) | Schema & language audit (`13` train / `18` test repos) | `20,636` | **`-12,318` out-of-scope languages** (`C++: 7,182`, `JS: 4,145`, `Go: 991`) | **`8,318` Java+Py subset** (`4,305` Java + `4,013` Py) | Schema/URL audit only ([`beetlebox_audit.json`](../results/beetlebox_audit.json); excluded from LTR training) |

### Derived & Overlapping Evaluation Cohorts

- **`Method-Level` (`n=247` Java, `n=132` Python):** Subset of `Locked-Capped` bugs whose pre-fix patch hunks map cleanly to Tree-sitter method spans.
- **`Locked-RealReport-All` (`n=461` Java):** Uncapped overlapping cohort across the same 11 surviving locked Java projects (`Chart` missing) with recovered Jira/GitHub bug report text, evaluated across `report_only`, `trace_only`, and `report_plus_trace`.
- **`BLAZE` Matched Subsets (`n=50` Java real reports, `n=40` Python):** Stratified subsets sampled from locked test cohorts for zero-shot CodeSage-small GPU evaluation ([`blaze_baseline_results.json`](../results/blaze_baseline_results.json)).
- **Grounded RCA Pilot (`n=20`) & Human Label Audit (`n=40`):** Stratified development/validation sample (`10 Java + 10 Python` for Conditions A/B/C RCA; `20 Java + 20 Python` for source-patch ground truth verification).
- **Apache Jira Replay (`n=30`):** Replay of **`30/30` overlapping locked-test issues** (`28` Collections, `2` Compress from [`locked_test_java_no_shortcuts.csv`](../results/locked_test_java_no_shortcuts.csv); held out from the 5 development training projects, **not** disjoint from `Locked-Capped`).

---

## 2. Shared `16 + 1` Cross-Language Evidence Schema

Implemented uniformly for Java and Python in [`src/features/extractor.py`](../src/features/extractor.py). **Directory path strings are never used as features**; runtime frame matching compares normalized **basename file stems** (`Flat3Map` vs. `Flat3Map.java`) extracted from parsed stack traces and candidate headers, while test-identifier stem Jaccard (`test_name_overlap`) is isolated for shortcut auditing.

| # | Feature Key | Group | Computation & Leakage Safeguard |
| :---: | :--- | :--- | :--- |
| 1–3 | `bm25_full`, `bm25_nl`, `bm25_ident` | Lexical BM25 | Min-max normalized Okapi BM25 (`k1=1.2, b=0.75`) over full query, NL symptoms, and split identifiers |
| 4–6 | `struct_class`, `struct_method`, `struct_comment` | AST-Structured IR | BLUiR-style structured BM25 over Tree-sitter class names, method names, and comments/docstrings |
| 7–10 | `trace_inv_rank`, `trace_exact_method`, `trace_file_flag`, `exception_match` | Stack Trace & Exc. | Inverse depth `1/(1+d)`, exact `stem::method` match, basename stem hit flag, and exception overlap |
| 11–14 | `hist_freq`, `hist_fix_freq`, `hist_recency`, `hist_combined` | Pre-Fix History | Commit frequency, bug-fix keyword commits, and `exp(-Δdays/90)` decay strictly `<= buggy_ts` (365-day window) |
| 15–16 | `size_log_loc`, `code_density` | Size & Density | `log(1 + LOC)` and capped identifier density `min(identifiers / LOC, 10.0)` |
| +1 | `test_name_overlap` | **Audit Only** | Max Jaccard overlap between candidate file stem and test identifiers (excluded in `no_shortcuts`) |

---

## 3. Standardized Statistical Reporting & Benchmark Results

All hypothesis tests below use **per-bug Reciprocal Rank (`RR`)** as the paired unit of analysis:
- **Significance test:** Two-sided paired **Wilcoxon signed-rank test** over non-zero paired differences (`d != 0`), with **Holm-Bonferroni** adjustment across family comparisons (pairwise BLAZE tests are single comparisons and marked unadjusted).
- **Effect size & Interval:** Matched-pairs rank-biserial correlation **`r`** (`(W+ - W-) / (W+ + W-)`) paired with a **10,000-sample percentile bootstrap 95% CI on mean paired `ΔMRR`** (`mean_diff`, `n_boot = 10000`, [`paired_wilcoxon_bootstrap`](../src/models/ranker.py#L82-L107)).

### File-Level Localization (`Locked-Capped`, No Shortcuts)

| Ranker | Training Cohort | Java Top-1 (`n=318`) | Java Top-5 | Java MRR | Java MAP | Py Top-1 (`n=195`) | Py Top-5 | Py MRR | Py MAP |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random | — | 0.013 | 0.050 | 0.046 | 0.039 | 0.010 | 0.041 | 0.042 | 0.038 |
| Okapi BM25 | Unsupervised | 0.167 | 0.465 | 0.316 | 0.296 | 0.441 | 0.779 | 0.585 | 0.562 |
| **BLUiR-Struct** | Unsupervised | **0.396** | **0.733** | **0.543** | **0.514** | 0.528 | **0.810** | 0.652 | 0.625 |
| Trace / Evidence-Only | Unsupervised | 0.167 | 0.343 | 0.257 | 0.236 | 0.021 | 0.082 | 0.063 | 0.057 |
| Change History Only | Unsupervised | 0.069 | 0.239 | 0.156 | 0.143 | 0.118 | 0.421 | 0.258 | 0.240 |
| Fixed-Weight Hybrid | Unsupervised | 0.217 | 0.506 | 0.356 | 0.332 | 0.482 | 0.805 | 0.624 | 0.597 |
| Within-Java LambdaRank | `104` Java dev bugs | 0.346 | 0.638 | 0.478 | 0.455 | — | — | — | — |
| Within-Python LambdaRank | `79` Py dev bugs | — | — | — | — | 0.436 | 0.733 | 0.572 | 0.552 |
| **Zero-Shot Java → Python LTR** | `104` Java dev bugs | — | — | — | — | **0.600** | 0.733 | **0.669** | — |
| Zero-Shot Python → Java LTR | `79` Py dev bugs | 0.214 | 0.566 | 0.365 | 0.344 | — | — | — | — |

### Standardized Paired Comparisons vs. Primary Within-Language `LambdaRank`

| Cohort (`n` bugs) | Baseline Compared | Mean `ΔMRR` (`LTR - Base`) | 95% Bootstrap CI (`Mean ΔMRR`) | Effect Size (`r`) | Wilcoxon `p` (Raw) | Holm-Adjusted `p` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Java (`n=318`)** | Okapi BM25 | `+0.162` | `[+0.120, +0.204]` | `+0.455` | `1.19e-10` | **`4.76e-10`** |
| Java (`n=318`) | BLUiR-Struct | `-0.066` | `[-0.102, -0.030]` | `-0.310` | `9.36e-05` | **`9.36e-05`** |
| Java (`n=318`) | Trace / Evidence-Only | `+0.221` | `[+0.173, +0.270]` | `+0.519` | `6.31e-14` | **`3.16e-13`** |
| Java (`n=318`) | Change History Only | `+0.322` | `[+0.273, +0.373]` | `+0.693` | `1.79e-25` | **`1.08e-24`** |
| Java (`n=318`) | Fixed-Weight Hybrid | `+0.122` | `[+0.081, +0.164]` | `+0.336` | `3.67e-06` | **`7.34e-06`** |
| Java (`n=318`) | Zero-Shot Py → Java | `+0.113` | `[+0.077, +0.150]` | `+0.431` | `6.65e-09` | **`1.99e-08`** |
| **Python (`n=195`)** | Okapi BM25 | `-0.014` | `[-0.048, +0.021]` | `-0.092` | `0.4152` | `0.4152` |
| Python (`n=195`) | BLUiR-Struct | `-0.081` | `[-0.140, -0.022]` | `-0.260` | `0.0095` | **`0.0284`** |
| Python (`n=195`) | Trace / Evidence-Only | `+0.509` | `[+0.450, +0.566]` | `+0.921` | `3.46e-28` | **`2.07e-27`** |
| Python (`n=195`) | Change History Only | `+0.313` | `[+0.237, +0.387]` | `+0.603` | `5.10e-12` | **`2.55e-11`** |
| Python (`n=195`) | Fixed-Weight Hybrid | `-0.053` | `[-0.095, -0.010]` | `-0.276` | `0.0130` | **`0.0284`** |
| Python (`n=195`) | Zero-Shot Java → Py | `-0.097` | `[-0.150, -0.047]` | `-0.403` | `1.41e-04` | **`5.62e-04`** |

### Matched-Subset `BLAZE (TSE'25)` Comparison & CI vs. Wilcoxon Explanation

| Cohort (`n` bugs) | Ranker vs. Public BLAZE (`CodeSage-small`) | LTR Top-5 / MRR | BLAZE Top-5 / MRR | Mean `ΔMRR` | 95% Bootstrap CI | Effect Size (`r`) | Wilcoxon `p` (Unadjusted) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Java (`n=50` real)** | Within-Java LambdaRank | `0.640` / `0.507` | `0.560` / `0.377` | `+0.130` | `[+0.020, +0.242]` | `+0.332` | `0.0707` |
| **Python (`n=40`)** | Within-Python LambdaRank | `0.650` / `0.527` | `0.525` / `0.411` | `+0.116` | `[-0.010, +0.243]` | `+0.321` | `0.1190` |
| **Python (`n=40`)** | **Zero-Shot Java → Py LTR** | **`0.750` / `0.656`** | `0.525` / `0.411` | **`+0.246`** | **`[+0.081, +0.407]`** | **`+0.515`** | **`0.0109`** |

> **Why Java `n=50` shows Wilcoxon `p = 0.0707` alongside a 95% bootstrap CI `[+0.020, +0.242]` excluding zero:** The paired Wilcoxon signed-rank test and percentile bootstrap summarize different aspects of the paired differences (`n=50` bugs):
> - **Paired Wilcoxon signed-rank test (`p = 0.0707`, unadjusted):** Does not reject its zero-location-shift null at the 0.05 level under its symmetry assumptions over non-zero paired differences (`d != 0`). We do not describe this comparison as statistically significant.
> - **10,000-sample percentile bootstrap CI (`[+0.020, +0.242]`):** Verified directly in [`paired_wilcoxon_bootstrap`](../src/models/ranker.py#L82-L107) (`run_full_experiments.py` line 518): resamples indices `rng.integers(0, len(d), size=(10000, len(d)))` (`seed=0`) over the paired per-bug differences `d_i = MRR_LTR,i - MRR_BLAZE,i` (`n=50`) to estimate the **arithmetic mean paired difference** (`mean ΔMRR = +0.13016`), which excludes zero. The two procedures therefore provide different inferential signals.

---

## 3B. Per-Project Evaluation Breakdown (`Locked-Capped`, No Shortcuts)

Computed directly from [`locked_test_java_no_shortcuts.csv`](../results/locked_test_java_no_shortcuts.csv) and [`locked_test_python_no_shortcuts.csv`](../results/locked_test_python_no_shortcuts.csv) to expose project-level variance:

### Defects4J Locked Projects (`n=318`, `11/12` Surviving; `Chart` = `0`)

| Project | Bugs (`n`) | BM25 MRR | BLUiR-Struct MRR | Fixed Hybrid MRR | Within-Java LTR MRR | Zero-Shot Py → Java MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Closure` | 35 | 0.134 | **0.447** | 0.204 | 0.191 | 0.197 |
| `Collections` | 28 | 0.367 | **0.739** | 0.438 | 0.670 | 0.509 |
| `Compress` | 35 | 0.444 | **0.689** | 0.464 | 0.674 | 0.424 |
| `JacksonCore` | 26 | 0.368 | **0.803** | 0.440 | 0.759 | 0.458 |
| `JacksonDatabind` | 35 | 0.262 | **0.434** | 0.264 | 0.292 | 0.234 |
| `JacksonXml` | 6 | 0.571 | 0.552 | 0.657 | **0.682** | 0.583 |
| `Jsoup` | 35 | 0.425 | **0.504** | 0.454 | 0.485 | 0.400 |
| `JxPath` | 22 | 0.250 | **0.380** | 0.239 | 0.233 | 0.294 |
| `Math` | 35 | 0.417 | **0.701** | 0.456 | 0.670 | 0.590 |
| `Mockito` | 35 | 0.170 | 0.278 | 0.191 | **0.326** | 0.237 |
| `Time` | 26 | 0.260 | **0.490** | 0.351 | 0.460 | 0.268 |

### BugsInPy Locked Projects (`n=195`, `8/9` Surviving; `pandas` = `0`)

| Project | Bugs (`n`) | BM25 MRR | BLUiR-Struct MRR | Fixed Hybrid MRR | Within-Python LTR MRR | Zero-Shot Java → Py MRR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ansible` | 18 | **0.846** | 0.600 | 0.645 | 0.769 | 0.807 |
| `fastapi` | 16 | 0.527 | 0.607 | 0.580 | 0.545 | **0.624** |
| `keras` | 35 | 0.660 | 0.567 | 0.656 | **0.709** | 0.629 |
| `matplotlib` | 30 | 0.496 | 0.545 | 0.545 | 0.439 | **0.643** |
| `scrapy` | 35 | 0.808 | **0.870** | 0.860 | 0.808 | 0.846 |
| `spacy` | 10 | 0.557 | 0.371 | **0.617** | 0.512 | 0.527 |
| `tornado` | 16 | 0.624 | 0.682 | **0.735** | 0.591 | 0.691 |
| `youtube-dl` | 35 | 0.248 | **0.725** | 0.385 | 0.230 | 0.534 |

*Note: Within-Python `LambdaRank` (`0.572` pooled) trails unsupervised `BLUiR-Struct` (`0.652`), `Fixed Hybrid` (`0.624`), and `BM25` (`0.585`). Descriptively, `Zero-Shot Java → Python LTR` (`0.669` pooled) achieves higher project-level MRR than Within-Python on **7 of 8** Python projects (`ansible, fastapi, matplotlib, scrapy, spacy, tornado, youtube-dl`); these per-project averages are descriptive breakdowns rather than eight independent significance tests. Additionally, BugsInPy has `has_trace=False` in [`loaders.py`](../src/datasets/loaders.py#L239) (`test_name_overlap` excluded under `no_shortcuts`), and ablation `- Trace & Exception` leaves Python `LambdaRank` MRR completely unchanged (`0.5715 == 0.5715`).*

---

## 3C. Exact Training Configuration, Candidate Sampling & Seeds

- **Candidate Sampling (`sample_training_candidates` in [`ranker.py`](../src/models/ranker.py#L110-L140)):** For each training/validation bug, includes all ground-truth positives plus the top `10x` hard negatives (ranked by `max(bm25_full, trace_inv_rank, hist_combined)`) and `10x` uniformly sampled random negatives (`rng = random.Random(seed + bug_index)`).
- **LightGBM Hyperparameters (`train_lambdarank` in [`ranker.py`](../src/models/ranker.py#L143-L173)):** `objective="lambdarank"`, `metric="ndcg"`, `eval_at=[1, 5, 10]`, `n_estimators=200`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=10`, `subsample=0.8`, `colsample_bytree=0.8`, `early_stopping(stopping_rounds=25)` on graded relevance labels (`3` = trace+history+fix match tier, `2` / `1` = secondary positives, `0` = negatives).
- **Random Seeds ([`run_full_experiments.py`](../scripts/run_full_experiments.py)):** File-level (`seed_tr/seed_va = 42/43` Java, `44/45` Python); Method-level (`52/53` Java, `54/55` Python); Uncapped real reports (`61/62`); Bootstrap CIs (`seed=0`, `n_boot=10000`).

---

## 4. Feature Ablation, Shortcut Sensitivity & Uncapped Real Reports

### Feature-Group Ablation (`Locked-Capped`, No Shortcuts)

| Configuration | Java Top-1 (`n=318`) | Java Top-5 | Java MRR | Java MAP | Py Top-1 (`n=195`) | Py Top-5 | Py MRR | Py MAP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Model (16 features)** | 0.346 | 0.638 | 0.478 | 0.455 | **0.436** | **0.733** | **0.572** | **0.552** |
| `- Lexical BM25` | 0.368 | 0.667 | 0.502 | 0.474 | 0.364 | 0.656 | 0.485 | 0.466 |
| `- AST Structural IR` | 0.311 | 0.516 | 0.405 | 0.389 | 0.431 | 0.636 | 0.536 | 0.516 |
| `- Trace & Exception` | 0.384 | 0.651 | 0.507 | 0.485 | 0.436 | 0.733 | 0.572 | 0.552 |
| `- Pre-Fix History` | 0.327 | 0.623 | 0.452 | 0.429 | 0.431 | 0.708 | 0.559 | 0.539 |
| `- Size & Density` | **0.409** | **0.704** | **0.543** | **0.528** | 0.431 | 0.708 | 0.562 | 0.542 |

### Shortcut Sensitivity (`No Shortcuts` vs. `With Shortcuts`)

| Ranker | Java MRR (`No` -> `With`) | Python MRR (`No` -> `With`) |
| :--- | :---: | :---: |
| Trace / Evidence-Only | `0.257` -> `0.305` (`+0.048`) | `0.063` -> `0.653` (`+0.590`) |
| Fixed-Weight Hybrid | `0.356` -> `0.368` (`+0.012`) | `0.624` -> `0.689` (`+0.065`) |
| Within-Language LambdaRank | `0.478` -> `0.504` (`+0.026`) | `0.572` -> `0.731` (`+0.160`) |
| Zero-Shot Cross-Lang LTR | `0.365` (`Py->Java`) -> `0.391` (`+0.026`) | `0.669` (`Java->Py`) -> `0.668` (`-0.001`) |

### Method-Level (`Locked-Capped`) & Uncapped Real Reports (`n=461` Java)

- **Java Method-Level (`n=247`):** Within-Java `LambdaRank` reaches **Top-1 `0.211`, Top-5 `0.433`, MRR `0.315`**, beating Fixed Hybrid (`0.249`, `Holm p = 0.0101`, `r = 0.199`, CI `[+0.017, +0.115]`), BM25 (`0.233`, `p = 1.47e-04`), BLUiR-Struct (`0.229`, `p = 6.09e-05`), and Zero-Shot Py→Java (`0.250`, `p = 6.16e-04`).
- **Python Method-Level (`n=132`):** Comparing `Within-Python − Zero-Shot Java→Python` yields `mean ΔMRR = -0.061` (95% percentile bootstrap CI `[-0.116, -0.005]`, unadjusted two-sided Wilcoxon `p = 0.0309`, `r = -0.240`). Equivalently, in the positive direction `Zero-Shot Java→Python (0.391) − Within-Python (0.330)`, `mean ΔMRR = +0.061` (95% CI `[+0.005, +0.116]`, `r = +0.240`); after 4-way Holm-Bonferroni correction across the Python method-level baseline family, **`Holm-adjusted p = 0.1235`** (not statistically significant at `α = 0.05` post-correction).
- **Uncapped Real Bug Reports (`n=461` Java `Locked-RealReport-All`):**
  - `Report + Trace`: `LambdaRank` **MRR `0.478`** (`Top-1 0.351, Top-5 0.642`), beating BLUiR-Struct (`0.406`, `Holm p = 0.0029`), BM25 (`0.405`, `Holm p = 0.0029`), and Fixed Hybrid (`0.430`, `Holm p = 0.0497`, CI `[+0.014, +0.083]`).
  - `Report-Only` (no trace): Fixed Hybrid (**MRR `0.462`**) and BM25 (**`0.461`**) beat `LambdaRank` (**`0.393`**, `Holm p = 6.87e-12` vs. Hybrid).

---

## 5. Grounded 8-Class RCA Pilot (`n=20`), Citation Metrics & Jira Replay (`n=30`)

In [`src/rca/analyzer.py`](../src/rca/analyzer.py#L298-L300), structural validity (`all_citations_valid`) is defined differently with vs. without code context:
- **`A_plain` (No Code Context):** Requires `total_citations == 0`. Thus empty citation lists pass structurally by rule (`18/20` empty -> `90.0%` structural pass rate) while **only `2/20` (`10%`) supplied any citations**—this reflects verifier structure, **not** successful evidence grounding.
- **`B_retrieved` & `C_oracle` (Code Provided):** Requires **both** citation coverage (`total_citations > 0`) **and** 100% pre-fix line bounds verification (`valid_citations == total_citations`).

| RCA Condition (`n=20`) | Citation Coverage (`>=1` cite) | Structural Pass (`all_citations_valid`) | In-Snapshot Line-Bounds Validity (`valid / total`) | Mean Latency | Backend Breakdown |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **A — Plain Prompt** | `2 / 20` (`10.0%`) | `18 / 20` (`90.0%` empty-pass) | `3 / 3` (`100.0%`) | `3.17s` | `Qwen2.5-Coder-0.5B-Instruct` |
| **B — Retrieved Top-3 Chunks** | **`20 / 20` (`100.0%`)** | **`18 / 20` (`90.0%`)** | **`47 / 49` (`95.9%`)** *(combined pipeline)* | `5.85s` | `7/10` Py JSON (`0/10` Java); `13/20` deterministic fallback |
| **C — Oracle File Context** | `20 / 20` (`100.0%`) | `19 / 20` (`95.0%`) | `27 / 28` (`96.4%`) *(combined pipeline)* | `4.58s` | `0.5B` SLM + deterministic fallback |

> **Important Scope Note:** Condition B's `47/49` (`95.9%`) bounds-validity rate measures the proportion of cited lines passing the **snapshot line-bounds check across the combined pipeline** (incorporating `13/20` deterministic fallback outputs when `Qwen2.5-Coder-0.5B-Instruct` failed to emit valid JSON, including `10/10` Java bugs)—not autonomous neural model accuracy or semantic support for the predicted cause, and `49` lines across `20` bugs is too small to establish general LLM reliability.

- **Human Classification & Inter-Annotator Audit ([`human_validation_summary.json`](../results/human_validation_summary.json)):**
  - **Exact-Match 8-Class Accuracy of the Combined Condition B Pipeline vs. Adjudicated Human Ground Truth:** **`15.0%` (`3/20`)** (`model_B_category` vs. `adjudicated_cause`: `1/10` Java, `2/10` Python; macro-F1 `0.141` over 6 represented adjudicated GT classes).
  - **Human-vs.-Human Inter-Annotator Agreement:** **`65.0%` (`13/20`)** raw agreement (`Cohen's κ = 0.462`) between the two human reviewers (`annotator1_cause` vs. `annotator2_cause`) prior to adjudication.
  - **Source-Patch Label Audit (`n=40`):** **`40/40`** labels verified source-only post-audit (`92.5% = 37/40` raw patch source purity before removing 3 Python test-fixture paths).
- **Apache Jira Replay (`n=30` overlapping Collections `28` + Compress `2` issues, FastAPI `TestClient`, deterministic RCA):** **Top-1 `0.567`, Top-5 `0.767`, Top-10 `0.833`, MRR `0.649`**, **`100.0%`** verified citations, **median `0.60s`** (`598.1 ms`), **mean `0.65s`** (`653.9 ms`), **p95 `0.91s`** (`913.1 ms`).
