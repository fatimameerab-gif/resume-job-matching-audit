import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(sys.argv[1]).set_index("model"); out = sys.argv[2]
reps = [("TF-IDF", "TF-IDF"), ("SBERT-MiniLM-L6-v2 frozen", "MiniLM frozen"), ("SBERT-mpnet-base-v2 frozen", "mpnet frozen"), ("JobBERT-v2 frozen", "JobBERT-v2 frozen"), ("SBERT-MiniLM-L6-v2 fine-tuned", "MiniLM fine-tuned"), ("SBERT-mpnet-base-v2 fine-tuned", "mpnet fine-tuned"), ("JobBERT-v2 fine-tuned", "JobBERT-v2 fine-tuned")]
lay = [("cosine", "cosine", "#9ecae1"), ("LR", "logistic regression", "#3182bd"), ("GradientBoosting", "gradient boosting", "#08306b")]
fig, ax = plt.subplots(figsize=(6.6, 3.0)); w = .26
for j, (k, lab, c) in enumerate(lay):
    v = [S.loc[f"{r} + {k}", "mrr_per_resume"] for r, _ in reps]; ax.bar(np.arange(len(reps)) + (j - 1) * w, v, w, color=c, label=lab)
    for i, y in enumerate(v): ax.text(i + (j - 1) * w, y + .008, f"{y:.2f}", ha="center", fontsize=5.5, rotation=90)
ax.axhline(0.141, color="r", ls=":", lw=1); ax.set_xticks(range(len(reps))); ax.set_xticklabels([l for _, l in reps], rotation=30, ha="right", fontsize=7.5)
ax.set_ylabel("MRR (per-resume mean over seeds)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
fig.savefig(out, bbox_inches="tight")
