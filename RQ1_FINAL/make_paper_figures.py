"""Figures of the paper from the result CSVs. Usage: python make_paper_figures.py <results_dir> <out_dir>"""
import os, sys, glob, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
R = sys.argv[1].rstrip("/") + "/"; OUT = sys.argv[2]; os.makedirs(OUT, exist_ok=True)
C = {"lex": "#7a7a7a", "frozen": "#d98c3f", "ft": "#2a6f9e", "cat": "#6a9a5b"}
a = pd.read_csv(R + "colab_v7b_finetune_pinned/finetune_summary_clean.csv").set_index("model")
cb = pd.read_csv(R + "category_baseline/summary.csv").set_index("model")
ENC = [("MiniLM", "SBERT-MiniLM-L6-v2"), ("mpnet", "SBERT-mpnet-base-v2"), ("e5", "e5-base-v2"), ("bge", "bge-base-en-v1.5"), ("gte", "gte-base"), ("JobBERT-v2", "JobBERT-v2")]
tf = a.loc["TF-IDF head", "acc_mean"]
# --- fig_accuracy
rows = [("TF-IDF head", tf, a.loc["TF-IDF head", "acc_sd"], "lex"), ("TF-IDF cosine", a.loc["TF-IDF cosine (zero-shot)", "acc_mean"], a.loc["TF-IDF cosine (zero-shot)", "acc_sd"], "lex")]
for n, k in ENC: rows.append((f"{n} frozen", a.loc[f"{k} frozen head", "acc_mean"], a.loc[f"{k} frozen head", "acc_sd"], "frozen"))
for n, k in ENC: rows.append((f"{n} fine-tuned", a.loc[f"{k} fine-tuned head", "acc_mean"], a.loc[f"{k} fine-tuned head", "acc_sd"], "ft"))
for n, k in (("TF-IDF", "TF-IDF"), ("mpnet", "SBERT-mpnet-base-v2"), ("JobBERT-v2", "JobBERT-v2")): rows.append((f"{n} category clf.", cb.loc[f"Category classifiers ({k})", "acc_mean"], cb.loc[f"Category classifiers ({k})", "acc_std"], "cat"))
fig, ax = plt.subplots(figsize=(6.4, 3.6)); x = np.arange(len(rows))
ax.bar(x, [r[1] for r in rows], yerr=[r[2] for r in rows], color=[C[r[3]] for r in rows], capsize=2, width=.7)
ax.axhline(0.667, color="r", ls=":", lw=1); ax.text(len(rows) - .4, 0.672, "majority 0.667", color="r", ha="right", fontsize=7); ax.axhline(tf, ls="--", color="k", lw=.7)
for i, r in enumerate(rows): ax.text(i, r[1] + r[2] + .006, f"{r[1]:.2f}", ha="center", fontsize=6.5, rotation=90)
ax.set_xticks(x); ax.set_xticklabels([r[0] for r in rows], rotation=60, ha="right", fontsize=7); ax.set_ylim(0.6, 1.08); ax.set_ylabel("Accuracy (mean ± SD, 5 seeds)")
ax.legend(handles=[Patch(color=C[k], label=l) for k, l in (("lex", "TF-IDF"), ("frozen", "frozen encoder + head"), ("ft", "fine-tuned encoder + head"), ("cat", "category classifiers"))], frameon=False, fontsize=7, loc="upper left", ncol=2)
fig.savefig(f"{OUT}/fig_accuracy.pdf"); plt.close()
# --- fig_confusion
pp = pd.read_csv(R + "colab_v7b_finetune_pinned/pair_predictions.csv")
fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4))
for ax, (m, t) in zip(axs, [("TF-IDF head", "TF-IDF head"), ("SBERT-mpnet-base-v2 frozen head", "mpnet frozen head"), ("SBERT-mpnet-base-v2 fine-tuned head", "mpnet fine-tuned head")]):
    x = pp[pp.model == m]; M = np.array([[((x.label == i) & (x.pred == j)).sum() for j in (0, 1)] for i in (0, 1)])
    ax.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in (0, 1):
        for j in (0, 1): ax.text(j, i, f"{M[i,j]}\n({100*M[i,j]/M[i].sum():.0f}%)", ha="center", va="center", fontsize=8, color="white" if M[i, j] / M[i].sum() > .6 else "black")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["no match", "match"]); ax.set_yticklabels(["no match", "match"]); ax.set_title(t, fontsize=8.5); ax.set_xlabel("Predicted")
axs[0].set_ylabel("True label")
fig.savefig(f"{OUT}/fig_confusion.pdf"); plt.close()
# --- fig_learning_curve
g = pd.read_csv(R + "colab_v7b_learning_curve_pinned/learning_curve_summary.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True)
for ax, enc in zip(axs, ["SBERT-mpnet-base-v2", "JobBERT-v2"]):
    spec = [(g[(g.encoder == enc) & (g.model == "TF-IDF head")], "TF-IDF head", C["lex"], "-"), (g[(g.encoder == enc) & (g.model == "frozen head")], "frozen head", C["frozen"], "-"),
            (g[(g.encoder == enc) & (g.model == "frozen cosine")], "frozen cosine (zero-shot)", C["frozen"], ":"), (g[(g.encoder == enc) & (g.model == "fine-tuned head")], "fine-tuned head", C["ft"], "-")]
    for s, lab, c, ls in spec:
        s = s.sort_values("n_train_resumes"); ax.errorbar(s.n_train_resumes, s.acc, yerr=s.acc_sd, marker="o", ms=3, color=c, ls=ls, label=lab, capsize=2, lw=1.1)
    ax.axhline(0.667, color="r", ls=":", lw=.8); ax.set_xscale("log"); ax.set_xticks([12, 29, 58, 116]); ax.set_xticklabels([12, 29, 58, 116]); ax.minorticks_off(); ax.set_xlabel("Training resumes"); ax.set_title(enc.replace("SBERT-", ""), fontsize=9)
axs[0].set_ylabel("Accuracy (mean ± SD, 5 seeds)"); axs[1].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.savefig(f"{OUT}/fig_learning_curve.pdf"); plt.close()
# --- fig_seen_unseen
l = pd.read_csv(R + "leave_category_out/summary.csv").set_index("model")
M = [("Category clf. (TF-IDF)", cb.loc["Category classifiers (TF-IDF)", "auc_mean"], l.loc[[i for i in l.index if i.startswith("Category classifiers")][0], "auc_mean"], "cat"),
     ("TF-IDF head", a.loc["TF-IDF head", "auc_mean"], l.loc["TF-IDF head", "auc_mean"], "lex"), ("TF-IDF cosine", a.loc["TF-IDF cosine (zero-shot)", "auc_mean"], l.loc["TF-IDF cosine (zero-shot)", "auc_mean"], "lex")]
for n, k in (("MiniLM", "SBERT-MiniLM-L6-v2"), ("mpnet", "SBERT-mpnet-base-v2"), ("JobBERT-v2", "JobBERT-v2")): M.append((f"{n} frozen head", a.loc[f"{k} frozen head", "auc_mean"], l.loc[f"{k} frozen head", "auc_mean"], "frozen"))
for n, k in (("MiniLM", "SBERT-MiniLM-L6-v2"), ("mpnet", "SBERT-mpnet-base-v2"), ("JobBERT-v2", "JobBERT-v2")): M.append((f"{n} fine-tuned head", a.loc[f"{k} fine-tuned head", "auc_mean"], l.loc[f"{k} fine-tuned head", "auc_mean"], "ft"))
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, (n, s, u, c) in enumerate(M[::-1]):
    ax.plot([u, s], [i, i], color="#bbbbbb", lw=1, zorder=1); ax.scatter([s], [i], color=C[c], marker="o", s=22, zorder=2); ax.scatter([u], [i], color=C[c], marker="s", s=22, facecolors="white", zorder=3, linewidths=1.2)
ax.set_yticks(range(len(M))); ax.set_yticklabels([m[0] for m in M[::-1]], fontsize=7.5); ax.set_xlabel("AUC"); ax.axvline(0.5, color="k", lw=.5, ls=":"); ax.set_xlim(0.45, 1.0)
ax.legend(handles=[plt.Line2D([], [], marker="o", color="k", ls="", ms=4, label="seen categories"), plt.Line2D([], [], marker="s", color="k", mfc="white", ls="", ms=4, label="unseen categories")], frameon=False, fontsize=7, loc="lower left")
fig.savefig(f"{OUT}/fig_seen_unseen.pdf"); plt.close()
# --- fig_typos
RS = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(R + "robust_stronger/*/robust_summary.csv"))]); T = RS[(RS.side == "both") & (RS.kind == "typo")]
spec = [("TF-IDF head", "TF-IDF head", "lex"), ("SBERT-MiniLM-L6-v2 frozen head", "MiniLM frozen", "frozen"), ("SBERT-mpnet-base-v2 frozen head", "mpnet frozen", "frozen"), ("bge-base-en-v1.5 frozen head", "bge frozen", "frozen"), ("e5-base-v2 frozen head", "e5 frozen", "frozen"),
        ("gte-base frozen head", "gte frozen", "frozen"), ("JobBERT-v2 frozen head", "JobBERT-v2 frozen", "frozen"), ("SBERT-MiniLM-L6-v2 fine-tuned head", "MiniLM fine-tuned", "ft"), ("SBERT-mpnet-base-v2 fine-tuned head", "mpnet fine-tuned", "ft"), ("JobBERT-v2 fine-tuned head", "JobBERT-v2 fine-tuned", "ft"), ("TF-IDF cosine", "TF-IDF cosine", "lex")]
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.8))
for m, lab, c in spec:
    s = T[T.model == m].sort_values("param"); xs = [0] + list(s.param * 100)
    axs[0].plot(xs, [0] + list(s.dacc * 100), marker="o", ms=2.5, color=C[c], lw=1, alpha=.9, label=lab); axs[1].plot(xs, [0] + list(s.flip * 100), marker="o", ms=2.5, color=C[c], lw=1, alpha=.9)
axs[0].set_ylabel("Change in accuracy (points)"); axs[1].set_ylabel("Pair decisions flipped (%)")
for ax in axs: ax.set_xlabel("Words with a typo (%)"); ax.set_xticks([0, 5, 10, 20])
axs[0].legend(frameon=False, fontsize=5.8, loc="lower left", ncol=1)
fig.savefig(f"{OUT}/fig_typos.pdf"); plt.close()
# --- fig_checklist
CK = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(R + "robust_stronger/*/checklist_summary.csv"))])
rows = [("TF-IDF cosine", "TF-IDF cosine", "lex"), ("TF-IDF head", "TF-IDF head", "lex")] + [(f"{k} frozen head", f"{n} frozen", "frozen") for n, k in ENC if n != "JobBERT-v2"] + [("JobBERT-v2 frozen head", "JobBERT-v2 frozen", "frozen")]
rows += [(f"{k} fine-tuned head", f"{n} fine-tuned", "ft") for n, k in ENC if n in ("MiniLM", "mpnet", "JobBERT-v2")]
tests = [("INV_filler", "Filler sentence\n(expect no change)"), ("INV_punct", "Punctuation, case\n(expect no change)"), ("DIR_up_copy_job", "Copy job words\n(expect score up)"), ("DIR_down_foreign", "Add foreign text\n(expect score down)")]
rows = [r for r in rows if r[0] in set(CK.model)]; fig, axs = plt.subplots(1, 4, figsize=(7.2, 3.2), sharex=True)
for ax, (t, lab) in zip(axs, tests):
    for i, (m, lb, c) in enumerate(rows[::-1]):
        x = CK[(CK.model == m) & (CK.test == t)].iloc[0]; ax.errorbar(x.pass_rate, i, xerr=[[x.pass_rate - x.ci_lo], [x.ci_hi - x.pass_rate]], fmt="o", color=C[c], ms=3.5, lw=1)
    ax.set_title(lab, fontsize=7.5); ax.set_xlim(0, 1.02); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]] if ax is axs[0] else []); ax.grid(axis="x", color="#e5e5e5", lw=.6); ax.set_xlabel("Pass rate")
fig.savefig(f"{OUT}/fig_checklist.pdf"); plt.close(); print("figures ok", len(rows))
