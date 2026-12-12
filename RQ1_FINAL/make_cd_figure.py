"""Critical-difference diagram (Nemenyi) for the eight classifiers on TF-IDF features (Design B). Usage: python make_cd_figure.py <rq3_results_dir> <out.pdf>"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8.5, "font.family": "serif"})
R = sys.argv[1].rstrip("/"); out = sys.argv[2]
mr = pd.read_csv(f"{R}/mean_ranks_B_auc.csv"); mr = mr[mr.representation == "TF-IDF"].sort_values("mean_rank")
cd = pd.read_csv(f"{R}/friedman_B_auc.csv").query("representation=='TF-IDF'").nemenyi_cd.iloc[0]
lab = {"GradientBoosting": "Gradient boosting", "RBF-SVM": "RBF-SVM", "CosineThreshold": "Cosine threshold", "LR": "Logistic regression", "LinearSVM": "Linear SVM", "RandomForest": "Random forest", "kNN": "kNN", "MLP": "MLP"}
names = [lab[c] for c in mr.classifier]; ranks = list(mr.mean_rank); k = len(ranks)
fig, ax = plt.subplots(figsize=(6.4, 2.6)); ax.set_xlim(0.5, k + 0.5); ax.set_ylim(0, 3.2); ax.axis("off")
ax.plot([1, k], [2.6, 2.6], color="k", lw=1)
for t in range(1, k + 1): ax.plot([t, t], [2.6, 2.7], color="k", lw=1); ax.text(t, 2.8, str(t), ha="center", fontsize=8)
ax.plot([1, 1 + cd], [3.1, 3.1], color="k", lw=1.5); ax.text(1 + cd / 2, 3.15, f"CD = {cd:.2f}", ha="center", fontsize=7.5)
half = (k + 1) // 2
for i, (n, r) in enumerate(zip(names, ranks)):
    left = i < half; y = 2.3 - 0.35 * (i if left else i - half); x = 0.6 if left else k + 0.4
    ax.plot([r, r], [2.6, y], color="#444", lw=.7); ax.plot([r, x + (0.05 if left else -0.05)], [y, y], color="#444", lw=.7)
    ax.text(x + (0.08 if left else -0.08) * 0, y + 0.04, f"{n} ({r+1e-9:.2f})", ha="left" if left else "right", fontsize=7.5, va="bottom")
# groups: maximal sets of consecutive ranks within CD
groups = []
for i in range(k):
    j = i
    while j + 1 < k and ranks[j + 1] - ranks[i] < cd: j += 1
    if j > i and not any(a <= i and j <= b for a, b in groups): groups.append((i, j))
for g, (a, b) in enumerate(groups):
    ax.plot([ranks[a] - 0.03, ranks[b] + 0.03], [0.25 + 0.12 * g, 0.25 + 0.12 * g], color="#c0392b", lw=3, solid_capstyle="round")
fig.savefig(out, bbox_inches="tight"); print("groups", [(names[a], names[b]) for a, b in groups])
