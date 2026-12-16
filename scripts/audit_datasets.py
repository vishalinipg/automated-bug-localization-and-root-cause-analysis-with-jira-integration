#!/usr/bin/env python3
"""Audit Defects4J and BugsInPy metadata repositories and emit verified counts."""
import csv
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D4J = os.path.join(ROOT, "datasets", "defects4j", "framework", "projects")
BIP = os.path.join(ROOT, "datasets", "BugsInPy", "projects")
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)


def audit_defects4j():
    rows_out = []
    totals = dict(bugs=0, with_url=0, with_trigger=0, with_modified_classes=0, with_patch=0)
    for proj in sorted(os.listdir(D4J)):
        ab = os.path.join(D4J, proj, "active-bugs.csv")
        if not os.path.isfile(ab):
            continue
        with open(ab, encoding="utf-8", errors="ignore") as f:
            bugs = list(csv.DictReader(f))
        repo_url = ""
        build_xml = os.path.join(D4J, proj, f"{proj}.build.xml")
        if os.path.isfile(build_xml):
            txt = open(build_xml, encoding="utf-8", errors="ignore").read()
            m = re.search(r"https?://github\.com/[^\s\"<]+", txt)
            if m:
                repo_url = m.group(0)
        n_url = n_trig = n_mod = n_patch = 0
        for r in bugs:
            bid = r["bug.id"]
            u = (r.get("report.url") or "").strip()
            if u and u.upper() != "UNKNOWN":
                n_url += 1
            tp = os.path.join(D4J, proj, "trigger_tests", bid)
            if os.path.isfile(tp) and os.path.getsize(tp) > 0:
                n_trig += 1
            mp = os.path.join(D4J, proj, "modified_classes", f"{bid}.src")
            if os.path.isfile(mp) and os.path.getsize(mp) > 0:
                n_mod += 1
            pp = os.path.join(D4J, proj, "patches", f"{bid}.src.patch")
            if os.path.isfile(pp) and os.path.getsize(pp) > 0:
                n_patch += 1
        rec = dict(
            dataset="Defects4J",
            language="Java",
            project=proj,
            bugs=len(bugs),
            with_url=n_url,
            with_trigger=n_trig,
            with_modified_classes=n_mod,
            with_patch=n_patch,
            repo_url=repo_url,
        )
        rows_out.append(rec)
        totals["bugs"] += len(bugs)
        totals["with_url"] += n_url
        totals["with_trigger"] += n_trig
        totals["with_modified_classes"] += n_mod
        totals["with_patch"] += n_patch
    return rows_out, totals


def audit_bugsinpy():
    rows_out = []
    totals = dict(bugs=0, with_info=0, with_patch=0, with_non_test_py=0, with_run_test=0, with_issue_ref=0)
    for proj in sorted(os.listdir(BIP)):
        bugs_dir = os.path.join(BIP, proj, "bugs")
        if not os.path.isdir(bugs_dir):
            continue
        bids = sorted(
            [b for b in os.listdir(bugs_dir) if os.path.isdir(os.path.join(bugs_dir, b))],
            key=lambda x: int(x) if x.isdigit() else x,
        )
        proj_info = os.path.join(BIP, proj, "project.info")
        repo_url = ""
        if os.path.isfile(proj_info):
            txt = open(proj_info, encoding="utf-8", errors="ignore").read()
            m = re.search(r'github_url="([^"]+)"', txt)
            if m:
                repo_url = m.group(1)
        n_info = n_patch = n_nontest = n_run = n_issue = 0
        for bid in bids:
            bd = os.path.join(bugs_dir, bid)
            bi = os.path.join(bd, "bug.info")
            if os.path.isfile(bi):
                n_info += 1
                txt = open(bi, encoding="utf-8", errors="ignore").read()
                if "issue" in txt.lower() or "http" in txt.lower():
                    n_issue += 1
            pp = os.path.join(bd, "bug_patch.txt")
            if os.path.isfile(pp) and os.path.getsize(pp) > 0:
                n_patch += 1
                ptxt = open(pp, encoding="utf-8", errors="ignore").read()
                files = re.findall(r"^diff --git a/(\S+) b/", ptxt, flags=re.M)
                if any(f.endswith(".py") and "test" not in f.lower() for f in files):
                    n_nontest += 1
            rp = os.path.join(bd, "run_test.sh")
            if os.path.isfile(rp) and os.path.getsize(rp) > 0:
                n_run += 1
        rec = dict(
            dataset="BugsInPy",
            language="Python",
            project=proj,
            bugs=len(bids),
            with_info=n_info,
            with_patch=n_patch,
            with_non_test_py=n_nontest,
            with_run_test=n_run,
            with_issue_ref=n_issue,
            repo_url=repo_url,
        )
        rows_out.append(rec)
        totals["bugs"] += len(bids)
        totals["with_info"] += n_info
        totals["with_patch"] += n_patch
        totals["with_non_test_py"] += n_nontest
        totals["with_run_test"] += n_run
        totals["with_issue_ref"] += n_issue
    return rows_out, totals


if __name__ == "__main__":
    d4j_rows, d4j_tot = audit_defects4j()
    bip_rows, bip_tot = audit_bugsinpy()
    out = dict(
        defects4j=dict(projects=d4j_rows, totals=d4j_tot),
        bugsinpy=dict(projects=bip_rows, totals=bip_tot),
    )
    with open(os.path.join(OUT, "dataset_audit.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Defects4J projects:", len(d4j_rows), "totals:", d4j_tot)
    for r in d4j_rows:
        print(f"  D4J {r['project']:16s} bugs={r['bugs']:3d} url={r['with_url']:3d} trig={r['with_trigger']:3d} mod={r['with_modified_classes']:3d} patch={r['with_patch']:3d}")
    print("BugsInPy projects:", len(bip_rows), "totals:", bip_tot)
    for r in bip_rows:
        print(f"  BIP {r['project']:16s} bugs={r['bugs']:3d} info={r['with_info']:3d} patch={r['with_patch']:3d} src_py={r['with_non_test_py']:3d} run={r['with_run_test']:3d} issue={r['with_issue_ref']:3d} url={r['repo_url']}")
