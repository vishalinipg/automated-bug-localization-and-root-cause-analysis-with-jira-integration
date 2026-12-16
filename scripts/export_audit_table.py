#!/usr/bin/env python3
"""Export full per-project dataset audit CSV combining metadata and fetched real reports."""
import csv
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

audit = json.load(open(os.path.join(RES, "dataset_audit.json"), encoding="utf-8"))
split = json.load(open(os.path.join(ROOT, "frozen_split.json"), encoding="utf-8"))
rep = json.load(open(os.path.join(ROOT, "datasets", "reports_cache.json"), encoding="utf-8"))

usable_rep_by_proj = Counter()
for k, v in rep.items():
    p = k.split("/")[1].split("-")[0]
    if v.get("status") == 200 and v.get("summary"):
        usable_rep_by_proj[p] += 1

dev_j = set(split["development"]["java"])
dev_p = set(split["development"]["python"])

rows = []
for r in audit["defects4j"]["projects"]:
    rows.append({
        "dataset": "Defects4J",
        "language": "Java",
        "project": r["project"],
        "split": "development" if r["project"] in dev_j else "locked_test",
        "total_bugs": r["bugs"],
        "report_urls": r["with_url"],
        "usable_fetched_reports": usable_rep_by_proj.get(r["project"], 0),
        "usable_traces": r["with_trigger"],
        "source_gt_bugs": r["with_modified_classes"],
    })

for r in audit["bugsinpy"]["projects"]:
    rows.append({
        "dataset": "BugsInPy",
        "language": "Python",
        "project": r["project"],
        "split": "development" if r["project"] in dev_p else "locked_test",
        "total_bugs": r["bugs"],
        "report_urls": r["with_issue_ref"],
        "usable_fetched_reports": 0,
        "usable_traces": 0,
        "source_gt_bugs": r["with_non_test_py"],
    })

out_csv = os.path.join(RES, "dataset_audit_per_project.csv")
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {len(rows)} project audit rows to {out_csv}")
