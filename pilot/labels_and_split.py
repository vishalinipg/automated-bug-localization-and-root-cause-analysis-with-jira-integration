#!/usr/bin/env python3
"""Builds (1) the manual label-validation sheet and (2) the frozen split definition."""
import csv, json, os, random
import pandas as pd

D4J, BIP = "defects4j/framework/projects", "BugsInPy/projects"
d = pd.read_csv("results/per_bug.csv")
rng = random.Random(7)
rows = []
for lang, n in (("java", 20), ("python", 20)):
    sample = d[d.lang == lang].sample(n=n, random_state=7)
    for _, r in sample.iterrows():
        proj, bid = r.proj, str(r.bug)
        if lang == "java":
            base = f"{D4J}/{proj}"
            gt = [l.strip() for l in open(f"{base}/modified_classes/{bid}.src") if l.strip()]
            patch = open(f"{base}/patches/{bid}.src.patch", errors="ignore").read()
            url = [x for x in csv.DictReader(open(f"{base}/active-bugs.csv")) if x["bug.id"] == bid][0]["report.url"]
        else:
            base = f"{BIP}/{proj}/bugs/{bid}"
            patch = open(f"{base}/bug_patch.txt", errors="ignore").read()
            gt = [l.split(" a/")[1].split(" b/")[0] for l in patch.splitlines() if l.startswith("diff --git")]
            url = ""
        rows.append(dict(bug=f"{lang}/{proj}-{bid}", changed_source_files=" | ".join(gt), n_changed=len(gt),
                         patch_lines=len(patch.splitlines()), report_url=url, patch_excerpt=patch[:1500].replace("\n", "\\n"),
                         annotator1="", annotator2="", notes=""))
os.makedirs("results", exist_ok=True)
with open("results/label_validation_sheet.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---- frozen split: pilot projects = development, untouched projects = locked test ----
java_all = sorted(p for p in os.listdir(D4J) if os.path.isfile(f"{D4J}/{p}/active-bugs.csv"))
py_all = sorted(os.listdir(BIP))
java_dev = sorted(d[d.lang == "java"].proj.unique()); py_dev = sorted(d[d.lang == "python"].proj.unique())
split = dict(
    rule="Pilot projects are development data. Projects below marked locked_test were never loaded, queried or inspected by any experiment; "
         "run them once, after features, weights and the model are frozen. No tuning on them.",
    development={"java": java_dev, "python": py_dev},
    locked_test={"java": [p for p in java_all if p not in java_dev], "python": [p for p in py_all if p not in py_dev]},
    dev_temporal_split="within each language, sort development bugs by buggy-commit date; earliest 70% train, latest 30% validation",
    dev_bugs={})
for lang in ("java", "python"):
    g = d[d.lang == lang].sort_values("ts")
    cut = int(len(g) * 0.7)
    split["dev_bugs"][lang] = dict(train=[f"{r.proj}-{r.bug}" for r in g.iloc[:cut].itertuples()],
                                   validation=[f"{r.proj}-{r.bug}" for r in g.iloc[cut:].itertuples()])
json.dump(split, open("results/frozen_split.json", "w"), indent=2)
print({k: (len(v["train"]), len(v["validation"])) for k, v in split["dev_bugs"].items()})
print(split["locked_test"])
print(pd.DataFrame(rows)[["n_changed", "patch_lines"]].describe().round(1))
