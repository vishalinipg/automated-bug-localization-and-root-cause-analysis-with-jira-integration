#!/usr/bin/env python3
"""Query Harvard Dataverse SEOSS-33 dataset metadata and download one Apache Jira SQLite DB for replay audit."""
import json
import os
import sqlite3
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "datasets", "seoss33")
os.makedirs(OUT, exist_ok=True)

r = requests.get(
    "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/PDDZ4Q",
    timeout=15,
)
r.raise_for_status()
files = r.json().get("data", {}).get("latestVersion", {}).get("files", [])
listing = []
for f in files:
    df = f.get("dataFile", {})
    listing.append({"id": df.get("id"), "filename": df.get("filename"), "size_mb": round(df.get("filesize", 0) / 1e6, 2)})

with open(os.path.join(ROOT, "results", "seoss33_catalog.json"), "w", encoding="utf-8") as fp:
    json.dump(listing, fp, indent=2)

print(f"Found {len(listing)} files in SEOSS-33:")
for x in sorted(listing, key=lambda z: z["size_mb"])[:20]:
    print(" ", x)

# Pick a compact Java Jira sqlite database (e.g., commons-lang / pig / log4j2 / archiva / derby)
sqlite_files = [x for x in listing if x["filename"].endswith(".sqlite") or x["filename"].endswith(".sqlite3") or x["filename"].endswith(".db")]
if not sqlite_files:
    sqlite_files = [x for x in listing if x["size_mb"] < 80]
sqlite_files.sort(key=lambda z: z["size_mb"])
if sqlite_files:
    chosen = sqlite_files[0]
    dst = os.path.join(OUT, chosen["filename"])
    if not os.path.exists(dst):
        print("Downloading", chosen["filename"], f"({chosen['size_mb']} MB)...")
        url = f"https://dataverse.harvard.edu/api/access/datafile/{chosen['id']}"
        with requests.get(url, stream=True, timeout=60) as dr:
            dr.raise_for_status()
            with open(dst, "wb") as out_f:
                for ch in dr.iter_content(1 << 18):
                    out_f.write(ch)
    if dst.endswith((".sqlite", ".sqlite3", ".db")):
        con = sqlite3.connect(dst)
        cur = con.cursor()
        tables = [row[0] for row in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        counts = {}
        for t in tables:
            counts[t] = cur.execute(f"SELECT COUNT(*) FROM \"{t}\"").fetchone()[0]
        bug_issues = 0
        linked_bugs = 0
        if "issue" in tables:
            bug_issues = cur.execute("SELECT COUNT(*) FROM issue WHERE lower(type)='bug'").fetchone()[0]
        if "change_set_link" in tables and "issue" in tables:
            linked_bugs = cur.execute(
                "SELECT COUNT(DISTINCT i.issue_id) FROM issue i JOIN change_set_link c ON i.issue_id=c.issue_id WHERE lower(i.type)='bug'"
            ).fetchone()[0]
        audit = {"file": chosen["filename"], "tables": counts, "bug_issues": bug_issues, "linked_bug_issues": linked_bugs}
        with open(os.path.join(ROOT, "results", "seoss33_sample_audit.json"), "w", encoding="utf-8") as fp:
            json.dump(audit, fp, indent=2)
        print("SEOSS-33 sample audit:", json.dumps(audit, indent=2))
