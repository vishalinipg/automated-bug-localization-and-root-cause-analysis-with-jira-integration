#!/usr/bin/env python3
"""Fetch real bug report summaries and descriptions for Defects4J (Apache Jira & GitHub)."""
import concurrent.futures
import csv
import html
import json
import os
import re
import time
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D4J = os.path.join(ROOT, "datasets", "defects4j", "framework", "projects")
CACHE_PATH = os.path.join(ROOT, "datasets", "reports_cache.json")


def fetch_apache_jira(key: str) -> dict:
    url = f"https://issues.apache.org/jira/rest/api/2/issue/{key}?fields=summary,description,issuetype,created,resolutiondate"
    r = requests.get(url, timeout=15)
    if r.status_code != 200:
        return {"status": r.status_code}
    data = r.json().get("fields", {})
    return {
        "status": 200,
        "source": "apache_jira",
        "issue_type": (data.get("issuetype") or {}).get("name", ""),
        "summary": (data.get("summary") or "").strip(),
        "description": (data.get("description") or "").strip(),
        "created": data.get("created", ""),
    }


def fetch_github_issue_html(url: str) -> dict:
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    if r.status_code != 200:
        return {"status": r.status_code}
    txt = r.text
    # Extract title from <title>...</title> or og:title
    m_title = re.search(r'<meta property="og:title" content="([^"]*)"', txt)
    title = html.unescape(m_title.group(1)).strip() if m_title else ""
    m_desc = re.search(r'<meta property="og:description" content="([^"]*)"', txt)
    desc = html.unescape(m_desc.group(1)).strip() if m_desc else ""
    # Try JSON-LD or comment-body if available
    m_body = re.search(r'<td class="d-block comment-body markdown-body[^"]*">(.*?)</td>', txt, flags=re.S)
    if m_body:
        body_clean = re.sub(r"<[^>]+>", " ", m_body.group(1))
        body_clean = re.sub(r"\s+", " ", html.unescape(body_clean)).strip()
        if len(body_clean) > len(desc):
            desc = body_clean
    return {
        "status": 200,
        "source": "github_html",
        "issue_type": "Bug",
        "summary": title,
        "description": desc,
    }


def fetch_one(item):
    bug_id, rurl = item
    try:
        if "issues.apache.org/jira/browse/" in rurl:
            key = rurl.rstrip("/").split("/")[-1]
            res = fetch_apache_jira(key)
        elif "github.com/" in rurl:
            res = fetch_github_issue_html(rurl)
        else:
            res = {"status": 0, "source": "other"}
        res["url"] = rurl
        return bug_id, res
    except Exception as e:
        return bug_id, {"status": -1, "error": str(e), "url": rurl}


def main():
    cache = {}
    if os.path.isfile(CACHE_PATH):
        cache = json.load(open(CACHE_PATH, encoding="utf-8"))

    targets = []
    # Fetch for ALL 17 D4J projects (dev first, then locked_test)
    for proj in sorted(os.listdir(D4J)):
        ab = os.path.join(D4J, proj, "active-bugs.csv")
        if not os.path.isfile(ab):
            continue
        with open(ab, encoding="utf-8", errors="ignore") as f:
            for r in csv.DictReader(f):
                bug_id = f"java/{proj}-{r['bug.id']}"
                rurl = (r.get("report.url") or "").strip()
                if not rurl or rurl.upper() == "UNKNOWN":
                    continue
                if bug_id in cache and cache[bug_id].get("status") == 200 and cache[bug_id].get("summary"):
                    continue
                targets.append((bug_id, rurl))

    print(f"Fetching {len(targets)} Defects4J bug reports (cached={len(cache)})...", flush=True)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for bug_id, res in ex.map(fetch_one, targets):
            cache[bug_id] = res
            done += 1
            if done % 50 == 0:
                with open(CACHE_PATH, "w", encoding="utf-8") as f:
                    json.dump(cache, f, indent=2)
                print(f"  fetched {done}/{len(targets)}", flush=True)

    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)

    ok = sum(1 for v in cache.values() if v.get("status") == 200 and v.get("summary"))
    print(f"Total cached={len(cache)}, usable_reports={ok}", flush=True)


if __name__ == "__main__":
    main()
