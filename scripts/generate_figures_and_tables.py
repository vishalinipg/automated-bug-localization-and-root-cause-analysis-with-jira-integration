#!/usr/bin/env python3
"""Generate publication-quality 300-DPI figures and CSV/Markdown tables from verified result JSONs."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RES, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def make_architecture_figure():
    """Draw the end-to-end language-independent system architecture diagram."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    boxes = [
        (0.15, 2.25, 1.65, 1.75, "#EBF3FE", "#1D4ED8", "1. Jira Ingestion\n& Preprocessing", "Webhook / JSON\nJava & Python\ntrace parsers\nIdentifier split"),
        (2.15, 2.25, 1.75, 1.75, "#EEFBF3", "#15803D", "2. Pre-fix Indexing\n(Tree-sitter)", "AST file & method\nchunks at commit t\nStrictly <= bug ts\nNo path features"),
        (4.25, 2.25, 1.75, 1.75, "#FEF9E7", "#B45309", "3. Unified Evidence\n& LTR Ranker", "BM25 + Struct IR\nTrace + History\nLambdaRank (3/2/1/0)\nWithin & Zero-shot"),
        (6.35, 2.25, 1.75, 1.75, "#F5F3FF", "#6D28D9", "4. Grounded RCA\n& Verifier", "Top-k code + diffs\nTaxonomy (8 classes)\nCitation check vs.\npre-fix snapshot"),
        (8.45, 2.25, 1.40, 1.75, "#FFF1F2", "#BE123C", "5. Jira Output\n& Console", "Ranked files/methods\nVerified citations\nJira comment +\nWeb dashboard"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08", facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="top", fontweight="bold", fontsize=7.5, color="#111827")
        ax.text(x + w / 2, y + 0.14, body, ha="center", va="bottom", fontsize=6.6, color="#374151", linespacing=1.28)

    for x0, x1 in [(1.82, 2.13), (3.92, 4.23), (6.02, 6.33), (8.12, 8.43)]:
        ax.annotate("", xy=(x1, 3.12), xytext=(x0, 3.12), arrowprops=dict(arrowstyle="->", lw=1.4, color="#374151"))

    # Bottom bar: Leakage controls & Cross-language adapters
    bot1 = patches.FancyBboxPatch((0.15, 0.30), 4.6, 1.35, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#F9FAFB", edgecolor="#6B7280", linewidth=1.0, linestyle="--")
    bot2 = patches.FancyBboxPatch((5.05, 0.30), 4.8, 1.35, boxstyle="round,pad=0.05,rounding_size=0.08", facecolor="#F9FAFB", edgecolor="#6B7280", linewidth=1.0, linestyle="--")
    ax.add_patch(bot1)
    ax.add_patch(bot2)
    ax.text(2.45, 1.48, "Temporal & Project Leakage Controls", ha="center", va="top", fontweight="bold", fontsize=7.6, color="#111827")
    ax.text(2.45, 0.44, "• Assert fix_commit is not ancestor of buggy snapshot\n• All git log history commits strictly <= buggy timestamp\n• 70/30 temporal dev split; untouched locked_test projects", ha="center", va="bottom", fontsize=6.6, color="#374151", linespacing=1.3)
    ax.text(7.45, 1.48, "Cross-Language Adapter Boundary", ha="center", va="top", fontweight="bold", fontsize=7.6, color="#111827")
    ax.text(7.45, 0.44, "• Language-specific: tree-sitter grammar + stack-trace parser\n• Language-neutral: 16 core + 1 shortcut schema (no paths)\n• Evaluated: Java, Python, and bidirectional zero-shot transfer", ha="center", va="bottom", fontsize=6.6, color="#374151", linespacing=1.3)

    ax.annotate("", xy=(3.0, 2.20), xytext=(2.45, 1.70), arrowprops=dict(arrowstyle="->", lw=1.0, ls="--", color="#6B7280"))
    ax.annotate("", xy=(5.2, 2.20), xytext=(6.4, 1.70), arrowprops=dict(arrowstyle="->", lw=1.0, ls="--", color="#6B7280"))

    fig.savefig(os.path.join(FIG_DIR, "fig1_architecture.png"))
    plt.close(fig)


def make_localization_comparison(full_res: dict, blaze_res: dict):
    """Bar chart comparing baselines, Fixed Hybrid, LambdaRank (within & zero-shot), and BLAZE on locked test."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), sharey=True)
    order_keys = [
        ("bm25", "BM25"),
        ("bluir_struct", "BLUiR-Struct"),
        ("evidence", "Trace/Evid."),
        ("history", "History"),
        ("fixed_hybrid", "Fixed Hybrid"),
        ("lambdarank_within", "LambdaRank"),
    ]
    for ax, (lang, title, zs_key) in zip(
        axes,
        [
            ("java", "Java Locked Test (No Shortcuts)", "lambdarank_zeroshot_from_py"),
            ("python", "Python Locked Test (No Shortcuts)", "lambdarank_zeroshot_from_java"),
        ],
    ):
        metrics = full_res["no_shortcuts"]["file_level"][f"{lang}_locked_test"]["metrics"]
        labels, mrrs, top5s = [], [], []
        for k, lbl in order_keys + [(zs_key, "Zero-Shot LTR")]:
            if k in metrics:
                labels.append(lbl)
                mrrs.append(metrics[k]["mrr"])
                top5s.append(metrics[k]["top5"])
        if lang in blaze_res and "summary" in blaze_res[lang]:
            labels.append("BLAZE (TSE'25)")
            mrrs.append(blaze_res[lang]["summary"]["mrr"])
            top5s.append(blaze_res[lang]["summary"]["top5"])

        x = np.arange(len(labels))
        w = 0.36
        b1 = ax.bar(x - w / 2, mrrs, w, label="MRR", color="#2563EB")
        b2 = ax.bar(x + w / 2, top5s, w, label="Top-5", color="#10B981")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 1.08)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        for rect in b1:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=5.4)
        for rect in b2:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=5.4)

    axes[0].set_ylabel("Score")
    axes[1].legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_locked_test_comparison.png"))
    plt.close(fig)


def make_ablation_figure(full_res: dict):
    """Plot MRR change across feature-group ablations on locked test (no shortcuts)."""
    abl = full_res["no_shortcuts"]["ablations_locked_test"]
    groups = [
        ("full_model", "Full Model"),
        ("no_bm25_lexical", "- Lexical (BM25)"),
        ("no_struct_ast", "- Struct AST"),
        ("no_trace_exception", "- Trace & Exc."),
        ("no_history", "- History"),
        ("no_size_density", "- Size/Density"),
    ]
    labels = [lbl for _, lbl in groups]
    j_vals = [abl["java"].get(k, {}).get("mrr", 0.0) for k, _ in groups]
    p_vals = [abl["python"].get(k, {}).get("mrr", 0.0) for k, _ in groups]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.8, 2.45))
    b1 = ax.bar(x - w / 2, j_vals, w, label="Java Locked Test", color="#1D4ED8")
    b2 = ax.bar(x + w / 2, p_vals, w, label="Python Locked Test", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylabel("MRR")
    ax.set_title("Leave-One-Group-Out Feature Ablation (No-Shortcut Locked Test)")
    ax.set_ylim(0, max(j_vals + p_vals + [0.5]) * 1.28)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, ncol=2, loc="upper left")
    for rect in list(b1) + list(b2):
        h = rect.get_height()
        ax.text(rect.get_x() + rect.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=6.2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_ablation.png"))
    plt.close(fig)


def make_transfer_and_shortcut_figure(full_res: dict):
    """Show shortcut sensitivity and 5-setting cross-language generalization matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.55))

    # Left: With vs Without test-name shortcuts on locked test
    cats = ["Java\nBM25", "Java\nHybrid", "Java\nLTR", "Python\nBM25", "Python\nHybrid", "Python\nLTR"]
    ws_j = full_res["with_shortcuts"]["file_level"]["java_locked_test"]["metrics"]
    ns_j = full_res["no_shortcuts"]["file_level"]["java_locked_test"]["metrics"]
    ws_p = full_res["with_shortcuts"]["file_level"]["python_locked_test"]["metrics"]
    ns_p = full_res["no_shortcuts"]["file_level"]["python_locked_test"]["metrics"]
    with_s = [ws_j["bm25"]["mrr"], ws_j["fixed_hybrid"]["mrr"], ws_j["lambdarank_within"]["mrr"],
              ws_p["bm25"]["mrr"], ws_p["fixed_hybrid"]["mrr"], ws_p["lambdarank_within"]["mrr"]]
    no_s = [ns_j["bm25"]["mrr"], ns_j["fixed_hybrid"]["mrr"], ns_j["lambdarank_within"]["mrr"],
            ns_p["bm25"]["mrr"], ns_p["fixed_hybrid"]["mrr"], ns_p["lambdarank_within"]["mrr"]]
    x = np.arange(len(cats))
    w = 0.35
    ax1.bar(x - w / 2, with_s, w, label="With Shortcuts", color="#93C5FD")
    ax1.bar(x + w / 2, no_s, w, label="No Shortcuts", color="#1E40AF")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.0)
    ax1.set_ylabel("MRR")
    ax1.set_title("(a) Test-Name Shortcut Sensitivity")
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(frameon=True, fontsize=6.8)

    # Right: 2x2 Train->Test Cross-Language Transfer Heatmap (No Shortcuts)
    mat = np.array([
        [ns_j["lambdarank_within"]["mrr"], ns_p["lambdarank_zeroshot_from_java"]["mrr"]],
        [ns_j["lambdarank_zeroshot_from_py"]["mrr"], ns_p["lambdarank_within"]["mrr"]],
    ])
    im = ax2.imshow(mat, cmap="Blues", vmin=0.0, vmax=max(0.85, float(mat.max()) + 0.1))
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Test: Java", "Test: Python"])
    ax2.set_yticklabels(["Train: Java", "Train: Python"])
    ax2.set_title("(b) Cross-Language Transfer MRR (No Shortcuts)")
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            ax2.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if val > 0.45 else "black", fontweight="bold", fontsize=9.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_shortcuts_and_transfer.png"))
    plt.close(fig)


def make_jira_latency_figure():
    csv_path = os.path.join(RES, "jira_replay_results.csv")
    if not os.path.isfile(csv_path):
        return
    df = pd.read_csv(csv_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3))
    ax1.hist(df["wall_latency_ms"] / 1000.0, bins=10, color="#2563EB", edgecolor="white")
    ax1.set_xlabel("End-to-End Webhook Latency (s)")
    ax1.set_ylabel("Number of Issues")
    ax1.set_title("(a) Jira Webhook Replay Latency")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    ax2.scatter(df["n_cands"], df["wall_latency_ms"] / 1000.0, alpha=0.8, color="#059669", s=24)
    ax2.set_xlabel("Candidate Source Files in Repo")
    ax2.set_ylabel("Latency (s)")
    ax2.set_title("(b) Latency vs. Repository Size")
    ax2.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_jira_latency.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_architecture_figure()
    full_p = os.path.join(RES, "full_experiment_results.json")
    blaze_p = os.path.join(RES, "blaze_baseline_results.json")
    if os.path.isfile(full_p):
        full_res = json.load(open(full_p, encoding="utf-8"))
        blaze_res = json.load(open(blaze_p, encoding="utf-8")) if os.path.isfile(blaze_p) else {}
        make_localization_comparison(full_res, blaze_res)
        make_ablation_figure(full_res)
        make_transfer_and_shortcut_figure(full_res)
    make_jira_latency_figure()
    print("Generated figures in", FIG_DIR)
