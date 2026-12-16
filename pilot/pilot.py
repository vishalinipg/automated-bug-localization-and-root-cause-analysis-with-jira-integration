#!/usr/bin/env python3
"""
Week-1 pilot: file-level bug localization on a Java subset (Defects4J) and a Python
subset (BugsInPy) using one common evidence representation.

Rankers (all unsupervised, weights fixed BEFORE any result was seen):
  random   : seeded random order
  bm25     : text similarity between the query and each file at the pre-fix snapshot
  evidence : trace proximity (Java) and test-to-code name overlap (both languages)
  history  : change frequency and recency strictly before the buggy commit
  hybrid   : 0.5*bm25 + 0.3*evidence + 0.2*history (fixed, not tuned)

Leakage controls: only the pre-fix snapshot is read; history is read from the buggy
commit backwards; the fix commit is asserted not to be an ancestor of the buggy commit.
The fix is used only to build ground truth.

Usage: python pilot.py --d4j defects4j --bip BugsInPy --repos repos --out results
"""
import argparse, csv, json, math, os, random, re, subprocess, sys
from collections import defaultdict, Counter
import numpy as np
from scipy import stats

JAVA_PROJECTS = ["Lang", "Cli", "Codec", "Csv", "Gson"]
PY_PROJECTS = ["black", "thefuck", "tqdm", "luigi", "httpie", "cookiecutter", "PySnooper", "sanic"]
WEIGHTS = {"bm25": 0.5, "evidence": 0.3, "history": 0.2}
STOP = set("""public private protected static final void return import package class new this int string null true false
if else for while throws throw try catch extends implements def self from none elif in is not and or with as except raise
pass lambda python unittest pytest tests test py java org com apache the of to a an at by on it be""".split())


def git(repo, *args, check=True):
    r = subprocess.run(["git", "-C", repo, *args], capture_output=True)
    if check and r.returncode != 0:
        raise RuntimeError(r.stderr.decode(errors="ignore"))
    return r


def tokens(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    out = []
    for t in re.split(r"[^A-Za-z0-9]+", text.lower()):
        if len(t) >= 2 and not t.isdigit() and t not in STOP:
            out.append(t)
    return out


def is_test_path(p):
    low = p.lower()
    parts = low.split("/")
    return any("test" in x for x in parts) or low.endswith("setup.py") or parts[0] in ("docs", "doc", "examples", "benchmarks", "scripts")


def read_blobs(repo, commit, paths):
    inp = "".join(f"{commit}:{p}\n" for p in paths).encode()
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=inp, capture_output=True)
    data, pos, out = p.stdout, 0, {}
    for path in paths:
        nl = data.index(b"\n", pos)
        header = data[pos:nl].split()
        if len(header) < 3 or header[1] != b"blob":
            pos = nl + 1
            continue
        size = int(header[2])
        out[path] = (header[0].decode(), data[nl + 1: nl + 1 + size].decode("utf-8", errors="ignore"))
        pos = nl + 1 + size + 1
    return out


class Bm25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 1.0
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - v + 0.5) / (v + 0.5)) for t, v in df.items()}

    def score(self, q):
        qs = set(q)
        out = []
        for c, L in zip(self.tf, self.len):
            s = 0.0
            for t in qs:
                f = c.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
            out.append(s)
        return out


def norm(v):
    m = max(v) if v else 0
    return [x / m if m > 0 else 0.0 for x in v]


def history_features(repo, buggy, cands):
    ts = int(git(repo, "show", "-s", "--format=%ct", buggy).stdout.decode().strip())
    since = ts - 365 * 86400
    log = git(repo, "log", buggy, f"--since={since}", "--name-only", "--pretty=format:@@%ct").stdout.decode(errors="ignore")
    cnt, last, cur = Counter(), {}, None
    for line in log.splitlines():
        if line.startswith("@@"):
            cur = int(line[2:])
            assert cur <= ts, "history commit newer than buggy commit"  # leakage check
        elif line.strip() and cur is not None:
            cnt[line.strip()] += 1
            last[line.strip()] = max(last.get(line.strip(), 0), cur)
    c = [cnt.get(p, 0) for p in cands]
    mx = math.log1p(max(c)) if c else 0
    out = []
    for p in cands:
        n = cnt.get(p, 0)
        a = math.log1p(n) / mx if mx > 0 else 0.0
        days = (ts - last[p]) / 86400 if p in last else 9999
        out.append(0.5 * a + 0.5 * math.exp(-days / 90))
    return out, ts


# ---------------- dataset adapters (one per language) -----------------
def java_bugs(d4j, proj):
    base = os.path.join(d4j, "framework", "projects", proj)
    with open(os.path.join(base, "active-bugs.csv")) as f:
        for r in csv.DictReader(f):
            bid = r["bug.id"]
            trig = open(os.path.join(base, "trigger_tests", bid), errors="ignore").read()
            mod = [l.strip() for l in open(os.path.join(base, "modified_classes", f"{bid}.src")) if l.strip()]
            yield dict(lang="java", proj=proj, bug=bid, buggy=r["revision.id.buggy"], fixed=r["revision.id.fixed"],
                       trace=trig, gt_names=mod)


def py_bugs(bip, proj):
    base = os.path.join(bip, "projects", proj, "bugs")
    for bid in sorted(os.listdir(base), key=int):
        d = os.path.join(base, bid)
        info = dict(re.findall(r'(\w+)="([^"]*)"', open(os.path.join(d, "bug.info")).read()))
        run = open(os.path.join(d, "run_test.sh"), errors="ignore").read()
        patch = open(os.path.join(d, "bug_patch.txt"), errors="ignore").read()
        files = re.findall(r"^diff --git a/(\S+) b/", patch, flags=re.M)
        yield dict(lang="python", proj=proj, bug=bid, buggy=info["buggy_commit_id"], fixed=info["fixed_commit_id"],
                   trace="", run=run, test_file=info.get("test_file", ""), gt_paths=files)


def java_candidates(paths):
    return [p for p in paths if p.endswith(".java") and not is_test_path(p)]


def py_candidates(paths):
    return [p for p in paths if p.endswith(".py") and not is_test_path(p)]


def java_query_and_trace(trace):
    keep = []
    for line in trace.splitlines():
        s = line.strip()
        if s.startswith("at ") and re.match(r"at (java|jdk|sun|javax|org\.junit|junit)\.", s):
            continue
        keep.append(line)
    frames = re.findall(r"at [\w.$]+\(([\w$]+)\.java:\d+\)", "\n".join(keep))
    header = re.search(r"^--- ([\w.$]+)::(\w+)", trace, flags=re.M)
    test_cls = header.group(1).split(".")[-1] if header else ""
    return "\n".join(keep), frames, test_cls


def py_query(run, test_file):
    return run + " " + test_file


def name_overlap(stem, test_stems):
    a = set(tokens(stem))
    if not a:
        return 0.0
    best = 0.0
    for t in test_stems:
        b = set(tokens(t))
        if b:
            best = max(best, len(a & b) / len(a | b))
    return best


# --------------------------- evaluation ----------------------------------
def metrics(order, gt):
    ranks = sorted(i + 1 for i, p in enumerate(order) if p in gt)
    if not ranks:
        return None
    ap = sum((k + 1) / r for k, r in enumerate(ranks)) / len(gt)
    return dict(first=ranks[0], rr=1 / ranks[0], ap=ap)


def holm(pvals):
    idx = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, prev, m = [0] * len(pvals), 0, len(pvals)
    for k, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - k) * pvals[i]))
        adj[i] = prev
    return adj


def paired_test(a, b, rng):
    d = np.array(a) - np.array(b)
    nz = d[d != 0]
    if len(nz) < 5:
        return dict(p=1.0, r=0.0, lo=0.0, hi=0.0, mean=float(d.mean()))
    p = stats.wilcoxon(nz).pvalue
    ranks = stats.rankdata(np.abs(nz))
    wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    r = (wp - wm) / (wp + wm)
    boots = [rng.choice(d, len(d)).mean() for _ in range(10000)]
    return dict(p=float(p), r=float(r), lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), mean=float(d.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d4j", default="defects4j")
    ap.add_argument("--bip", default="BugsInPy")
    ap.add_argument("--repos", default="repos")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ablate", default="none",
                    choices=["none", "py_nopath", "java_msgonly", "java_notestname"],
                    help="diagnostic shortcut ablations; not realistic inputs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    bugs = [b for p in JAVA_PROJECTS for b in java_bugs(a.d4j, p)] + [b for p in PY_PROJECTS for b in py_bugs(a.bip, p)]
    excluded, rows, leak = Counter(), [], dict(checked=0, fix_is_ancestor=0)
    exclusion_log = []
    cache = {}
    for b in bugs:
        repo = os.path.join(a.repos, b["proj"])
        tag = f'{b["lang"]}/{b["proj"]}-{b["bug"]}'

        def skip(reason):
            excluded[(b["lang"], reason)] += 1
            exclusion_log.append((tag, reason))

        if git(repo, "cat-file", "-e", b["buggy"] + "^{commit}", check=False).returncode or \
           git(repo, "cat-file", "-e", b["fixed"] + "^{commit}", check=False).returncode:
            skip("commit_missing"); continue
        # leakage check: the fix must not be an ancestor of the buggy snapshot
        leak["checked"] += 1
        if git(repo, "merge-base", "--is-ancestor", b["fixed"], b["buggy"], check=False).returncode == 0:
            leak["fix_is_ancestor"] += 1; skip("fix_is_ancestor"); continue
        allp = git(repo, "ls-tree", "-r", "--name-only", b["buggy"]).stdout.decode().splitlines()
        cands = java_candidates(allp) if b["lang"] == "java" else py_candidates(allp)
        if not cands:
            skip("no_candidates"); continue
        if b["lang"] == "java":
            gt = set()
            for n in b["gt_names"]:
                suf = n.split("$")[0].replace(".", "/") + ".java"
                gt |= {c for c in cands if c.endswith("/" + suf) or c == suf}
            query, frames, test_cls = java_query_and_trace(b["trace"])
            if a.ablate == "java_msgonly":      # exception type and message only: no class or method names
                first = [l for l in b["trace"].splitlines() if l and not l.startswith("---") and not l.strip().startswith("at ")][:1]
                query, frames, test_cls = " ".join(first), [], ""
            elif a.ablate == "java_notestname":  # keep app frames, drop the failing test's class name
                query = re.sub(r"^--- .*$", "", query, flags=re.M); test_cls = ""
            test_stems = [test_cls]
        else:
            gt = {p for p in b["gt_paths"] if p in cands}
            if not [p for p in b["gt_paths"] if p.endswith(".py") and not is_test_path(p)]:
                skip("no_source_gt"); continue
            query = py_query(b["run"], b["test_file"])
            frames = []
            test_stems = [os.path.basename(b["test_file"]).replace(".py", "")] if b["test_file"] else []
            if a.ablate == "py_nopath":          # keep only the failing test method name; drop module, class, path and name overlap
                names = []
                for line in b["run"].splitlines():
                    toks = line.split()
                    if not toks:
                        continue
                    last = toks[-1]
                    if "::" in last:
                        nm = last.split("::")[-1]
                    elif "." in last and "/" not in last:
                        nm = last.split(".")[-1]
                    else:
                        nm = ""
                    if nm.startswith("test"):
                        names.append(nm)
                query, test_stems = " ".join(names), []
        if not gt:
            skip("gt_not_in_snapshot"); continue
        blobs = read_blobs(repo, b["buggy"], cands)
        docs = []
        for p in cands:
            sha, txt = blobs.get(p, ("", ""))
            if sha not in cache:
                cache[sha] = tokens(txt)
            docs.append(tokens(p) * 3 + cache[sha])
        bm = norm(Bm25(docs).score(tokens(query)))
        stems = [os.path.basename(p).rsplit(".", 1)[0] for p in cands]
        nameo = [name_overlap(s, test_stems) for s in stems]
        tr = []
        for s in stems:
            tr.append(1.0 / (1 + frames.index(s)) if s in frames else 0.0)
        ev = [0.7 * t + 0.3 * n for t, n in zip(tr, nameo)] if b["lang"] == "java" else nameo
        hist, ts = history_features(repo, b["buggy"], cands)
        rng = random.Random(f'{tag}')
        perm = list(range(len(cands))); rng.shuffle(perm)  # same random tie-break for every ranker
        scores = {
            "random": [rng.random() for _ in cands],
            "bm25": bm, "evidence": ev, "history": hist,
            "hybrid": [WEIGHTS["bm25"] * x + WEIGHTS["evidence"] * y + WEIGHTS["history"] * z for x, y, z in zip(bm, ev, hist)],
        }
        row = dict(lang=b["lang"], proj=b["proj"], bug=b["bug"], n_cand=len(cands), n_gt=len(gt), ts=ts,
                   has_trace=int(bool(frames)), has_report_text=0,
                   query_type=("trigger_test_trace" if b["lang"] == "java" else "test_name_only") if a.ablate == "none" else a.ablate)
        for name, sc in scores.items():
            order = sorted(perm, key=lambda i: -sc[i])
            m = metrics([cands[i] for i in order], gt)
            row.update({f"{name}_{k}": v for k, v in m.items()})
        rows.append(row)

    # ----------------------------- report ----------------------------------
    rankers = ["random", "bm25", "evidence", "history", "hybrid"]
    report = dict(leakage=leak, excluded={f"{k[0]}:{k[1]}": v for k, v in excluded.items()}, groups={})
    rngs = np.random.default_rng(0)
    for lang in ("java", "python"):
        g = [r for r in rows if r["lang"] == lang]
        if not g:
            continue
        res = {"n_bugs": len(g), "n_projects": len({r["proj"] for r in g}),
               "median_candidates": float(np.median([r["n_cand"] for r in g])),
               "bugs_with_trace_frames": int(sum(r["has_trace"] for r in g)),
               "date_range": [min(r["ts"] for r in g), max(r["ts"] for r in g)], "metrics": {}, "tests": {}}
        for k in rankers:
            first = np.array([r[f"{k}_first"] for r in g])
            res["metrics"][k] = dict(top1=float((first <= 1).mean()), top5=float((first <= 5).mean()),
                                     top10=float((first <= 10).mean()),
                                     mrr=float(np.mean([r[f"{k}_rr"] for r in g])),
                                     map=float(np.mean([r[f"{k}_ap"] for r in g])))
        tests = {o: paired_test([r["hybrid_rr"] for r in g], [r[f"{o}_rr"] for r in g], rngs) for o in rankers if o != "hybrid"}
        adj = holm([t["p"] for t in tests.values()])
        for (o, t), q in zip(tests.items(), adj):
            t["p_holm"] = q
        res["tests"] = tests
        report["groups"][lang] = res
    json.dump(report, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    with open(os.path.join(a.out, "per_bug.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "exclusions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["bug", "reason"]); w.writerows(exclusion_log)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
