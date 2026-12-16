#!/usr/bin/env python3
"""Clone BugsInPy bare git repositories and inspect D4J / SEOSS-33 availability."""
import os
import re
import subprocess
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIP = os.path.join(ROOT, "datasets", "BugsInPy", "projects")
OUT = os.path.join(ROOT, "datasets", "bugsinpy_repos")
os.makedirs(OUT, exist_ok=True)

DEV_PY = ["PySnooper", "black", "cookiecutter", "httpie", "luigi", "sanic", "thefuck", "tqdm"]
TEST_PY = ["fastapi", "tornado", "scrapy", "spacy", "youtube-dl", "keras", "ansible", "matplotlib", "pandas"]

for group, plist in [("dev", DEV_PY), ("locked_test", TEST_PY)]:
    print(f"=== Cloning {group} Python repos ===")
    for p in plist:
        dst = os.path.join(OUT, p)
        if os.path.exists(dst):
            print(f"  {p}: already present")
            continue
        pinfo = os.path.join(BIP, p, "project.info")
        txt = open(pinfo, encoding="utf-8", errors="ignore").read()
        m = re.search(r'github_url="([^"]+)"', txt)
        if not m:
            print(f"  {p}: NO URL")
            continue
        url = m.group(1)
        print(f"  Cloning {p} from {url} ...")
        r = subprocess.run(["git", "clone", "--bare", url, dst], capture_output=True, text=True, timeout=300)
        print(f"    rc={r.returncode}")

d4j_repos = os.path.join(ROOT, "datasets", "defects4j", "project_repos")
print("D4J project_repos:", sorted(os.listdir(d4j_repos)))

try:
    r = requests.get(
        "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/PDDZ4Q",
        timeout=20,
    ).json()
    files = r.get("data", {}).get("latestVersion", {}).get("files", [])
    print(f"SEOSS-33 files ({len(files)}):")
    for f in files:
        df = f.get("dataFile", {})
        print(f"  id={df.get('id')} name={df.get('filename')} size_mb={df.get('filesize', 0)/1e6:.2f}")
except Exception as e:
    print("SEOSS-33 query failed:", e)
