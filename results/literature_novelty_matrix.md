# Literature Review and Novelty Matrix (2012–2026)

## Scope and Search Validation
All bibliographic entries below were verified against published proceedings, journals, DOIs, or arXiv preprints. Prior work establishes both multi-source evidence fusion (e.g., AmaLgam+, ABLoTS) and cross-language/cross-project neural retrieval (e.g., Chandramohan et al., BLAZE, SweRank+). Accordingly, our novelty claim rests strictly on:
1. Leakage-controlled, shortcut-audited evaluation of per-evidence-source contributions and bidirectional Java–Python transfer under a unified, path-free representation.
2. Snapshot-verified, retrieval-grounded root cause analysis (RCA) under controlled Conditions A/B/C.
3. End-to-end Jira webhook integration with measured replay latency.

## Comparison Matrix

| Study | Year | Venue | Languages | Evidence Sources | Granularity | Eval Protocol | Cross-Lang / Zero-Shot | RCA Support | Main Limitation Relevant to This Work |
|---|---|---|---|---|---|---|---|---|---|
| Zhou et al. (BugLocator) | 2012 | ICSE (`10.1109/ICSE.2012.6227210`) | Java | Report text (rVSM), similar past bug reports | File | Within-project | No | No | Single-language; no trace, history, or RCA |
| Saha et al. (BLUiR) | 2013 | ASE (`10.1109/ASE.2013.6693093`) | Java | Report summary/desc, AST code fields | File | Within-project | No | No | Single-language; no trace, history, or RCA |
| Xia et al. (CrosLocator) | 2014 | ICPC (`10.1145/2597008.2597788`) | Java (cross-NL) | Translated natural-language reports | File | Within-project | NL only | No | Cross-natural-language, not cross-programming-language |
| Ye et al. | 2016 | IEEE TSE (`10.1109/TSE.2015.2479232`) | Java | Report, API docs, code structure, history (LTR) | File | Temporal before-fix | No | No | Java-only; no cross-language transfer or RCA |
| Wang & Lo (AmaLgam+) | 2016 | J. Softw. Evol. Process (`10.1002/smr.1801`) | Java | Version history, similar reports, AST IR, traces | File | Within-project | No | No | Java-only; no cross-language LTR or grounded RCA |
| Lee et al. (Bench4BL) | 2018 | ISSTA (`10.1145/3213846.3213856`) | Java (51 projects) | IRBL benchmark & reproducibility | File | Temporal / versioned | No | No | Benchmark study only; Java-only, no RCA |
| Rath et al. (ABLoTS) | 2018 | MSR (`10.1145/3196398.3196415`) | Java (SEOSS) | Reports, version history (TraceScore), req links | File | Within-project | No | No | Java-only; cross-language transfer and RCA absent |
| Rath & Mäder (SEOSS-33) | 2019 | Data in Brief (`10.1016/j.dib.2019.104005`) | Multi (33 OSS) | Jira/Bugzilla issues, git commits, trace links | Dataset | N/A | N/A | N/A | Dataset resource only; no localizer or RCA |
| Koyuncu et al. (D&C) | 2019 | arXiv:1902.02703 (`10.48550/arXiv.1902.02703`) | Java | Query-conditioned multi-classifier IR features | File | Within-project | No | No | Java-only; no cross-language transfer or RCA |
| Polisetty et al. | 2019 | PROMISE (`10.1145/3345629.3345632`) | Java | Empirical practitioner usefulness of DL-BL | File | Audit / Survey | No | No | Highlights practitioner efficiency/trust gaps |
| Muvva et al. (BuGL) | 2020 | arXiv:2004.08846 | C, C++, Java, Python | Bug reports and pull-request links | Dataset | N/A | N/A | N/A | Dataset only; no ranking or RCA evaluation |
| Sangle et al. (DRAST) | 2020 | arXiv:2011.03449 | C, Java | AST representations, rVSM, RF/DNN, history | File | Per-language | No zero-shot reported | No | No stack-trace fusion, zero-shot transfer, or RCA |
| Kim et al. (DigBug) | 2022 | JSS (`10.1016/j.jss.2022.111300`) | Java | Adaptive pre/post-processing + IRBL | File | Within-project | No | No | Java-only; no trace/history fusion or RCA |
| Ciborowska & Damevski (FBL-BERT) | 2022 | ICSE (`10.1145/3510003.3510042`) | Java | Bug reports and git changeset hunks | Changeset/File | Temporal changesets | No | No | Java-only; requires changeset indexing; no RCA |
| Chandramohan et al. | 2024 | arXiv:2407.02732 | Multi-language | Reports, code segments, commit messages (PLM) | File | Cross-proj & cross-lang | Yes (embedding) | No | No stack-trace fusion, per-source ablation, or RCA |
| Kang et al. (AutoFL) | 2024 | PACMSE FSE (`10.1145/3660771`) | Java, Python (798 bugs) | Failing test + tool-based code navigation | Method | Within-project | No | Rationale only | Requires test execution; no Jira/snapshot grounding |
| Chen et al. (RCACopilot) | 2024 | EuroSys (`10.1145/3627703.3629553`) | Cloud Incidents | Production alerts, telemetry logs, handlers | Incident | Temporal prod | No | Yes (Cloud RCA) | Cloud incident triage, not source-code localization |
| Widyasari et al. (FuseFL) | 2024 | SANER (`10.1109/SANER60148.2024.00064`) | Python (Refactory) | SBFL spectrum, test outcomes, code descriptions | Line/Method | Within-project | No | Rationale only | Needs SBFL test coverage; Python-only; no Jira |
| Qin et al. (AgentFL / SoapFL) | 2025 | IEEE TSE (`10.1109/TSE.2025.3543187`) | Java (Defects4J) | Failing test traces + multi-agent LLM SOP | Method | Within-project | No | Rationale only | Needs test instrumentation; Java-only; no Jira |
| Chakraborty et al. (BLAZE) | 2025 | IEEE TSE (`10.1109/TSE.2025.3579574`) | Java, C++, Python, Go, JS | Reports + dynamic code chunks (CodeSage) | File | Cross-proj & cross-lang | Yes (embedding) | No | Embedding-only; no trace/history fusion, method rank, or RCA |
| Reddy et al. (SweRank+) | 2025 | arXiv:2512.20482 | Multilingual (SweLoc) | Issue text + code embeddings + LLM reranker | File & Function | Cross-project | Yes (multilingual) | No | High LLM rerank cost; no trace/history ablation or RCA |
| **This Work** | 2026 | IEEE Conference Draft | Java & Python (extensible) | Reports, AST structure, traces, pre-fix history | File & Method | Strict temporal + locked cross-proj | Yes (Java <-> Python) | Yes (Taxonomy + verified citations) | Evaluated on Java & Python only; human RCA annotation pending |
