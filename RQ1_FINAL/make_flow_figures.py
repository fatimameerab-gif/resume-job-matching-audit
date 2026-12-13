"""Flow-chart figures of the paper (fig_pipeline, fig_lit_to_rq)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
C = dict(grey=("#e8e8e8", "#444444"), blue=("#dce8f8", "#4a7fc1"), purple=("#e6dff2", "#7a5fb0"),
         yellow=("#fff0c4", "#d9a520"), orange=("#fde3cc", "#e08a3c"), red=("#f8d4d4", "#c9504f"),
         green=("#dcefd8", "#5aa24f"))

def box(ax, cx, cy, w, h, text, col, fs=7.2):
    f, e = C[col]
    ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.0,rounding_size=1.6",
                                fc=f, ec=e, lw=1.1))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.25)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0))

def line(ax, xs, ys):
    ax.plot(xs, ys, color="black", lw=0.9, solid_capstyle="butt")

def pipeline():
    fig, ax = plt.subplots(figsize=(5.4, 6.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 128); ax.axis("off")
    box(ax, 50, 120, 60, 8, "Resume & job data\n(Kaggle resumes, SEEK job postings, ESCO)", "grey")
    box(ax, 50, 105, 86, 8.5, "Data preprocessing\n(de-duplication, e-mail / phone / URL removal, name redaction)", "grey", 6.2)
    box(ax, 50, 90, 76, 8.5, "Weak labels and train / validation / test split\n(same category = match; grouped by resume)", "orange")
    box(ax, 16, 73, 30, 10, "Sentence encoders\n(6 models, frozen\nand fine-tuned)", "blue", 6.4)
    box(ax, 50, 73, 28, 9, "TF-IDF vectors\n(also BM25, LSA)", "purple")
    box(ax, 84, 73, 30, 10, "Category classifiers\n(pair-blind baseline)", "grey", 6.4)
    box(ax, 52, 58, 90, 8.5, "Classifier layer\n(cosine threshold, logistic regression vs 8 tuned classifiers)", "yellow", 6.4)
    box(ax, 14, 42, 26, 13, "Robustness tests:\nperturbed test inputs\n(typos, synonyms,\norder, LLM rewrite)", "red", 6.0)
    box(ax, 63, 42, 58, 8.5, "Predictions / match score\n(ranked jobs for each resume)", "blue")
    box(ax, 30, 26, 44, 9, "Metrics: accuracy, AUC,\nHit@1, MRR, nDCG@10", "grey")
    box(ax, 76, 26, 40, 9, "Statistics: resume-level\nbootstrap, Holm, Friedman", "grey")
    box(ax, 50, 9, 70, 9, "External checks: 222 LLM-rated\npairs, TalentCLEF transfer", "green")
    arrow(ax, 50, 116, 50, 109); arrow(ax, 50, 101, 50, 94.3)
    line(ax, [50, 50], [85.7, 81]); line(ax, [16, 84], [81, 81])
    for x in (16, 50, 84): arrow(ax, x, 81, x, 78)
    for x in (16, 50, 84): line(ax, [x, x], [68, 64.5])
    line(ax, [16, 84], [64.5, 64.5]); arrow(ax, 50, 64.5, 50, 62.3)
    arrow(ax, 62, 53.7, 62, 46.3)
    arrow(ax, 27, 42, 34, 42)
    line(ax, [62, 62], [37.7, 33]); line(ax, [30, 76], [33, 33])
    arrow(ax, 30, 33, 30, 30.5); arrow(ax, 76, 33, 76, 30.5)
    line(ax, [30, 30], [21.5, 17]); line(ax, [76, 76], [21.5, 17]); line(ax, [30, 76], [17, 17]); arrow(ax, 50, 17, 50, 13.5)
    fig.savefig(f"{OUT}/fig_pipeline.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

def lit():
    fig, ax = plt.subplots(figsize=(5.4, 6.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 118); ax.axis("off")
    box(ax, 50, 111, 86, 11, "Literature review\n(person-job fit, dense vs lexical retrieval, weak labels,\nrobustness, classifier choice)", "grey", 6.6)
    xs = (17, 50, 83)
    gaps = ["Dense encoders are the\ndefault, yet TF-IDF is a\nstrong zero-shot baseline;\nno controlled resume study",
            "Dense models may be\nfragile to typos and\ninput changes; resumes\nare noisy",
            "No classifier family wins\neverywhere; the layer\nabove embeddings is\nrarely compared"]
    cols = ("blue", "purple", "yellow")
    rqs = ["RQ1 Representation\nencoder vs TF-IDF,\nfrozen vs fine-tuned", "RQ2 Robustness\nlexical variation and\nharmless edits", "RQ3 Decision layer\nclassifier vs\nrepresentation"]
    ans = ["Frozen and fine-tuned\nencoders, unseen\ncategories, full pool", "ESCO synonyms, typos,\nsentence order, LLM\nrewrite, CheckList", "8 tuned classifiers,\ncomplete pipelines,\nfull pool"]
    line(ax, [50, 50], [105.5, 101]); line(ax, [17, 83], [101, 101])
    for x, g, c, r, a in zip(xs, gaps, cols, rqs, ans):
        arrow(ax, x, 101, x, 96); box(ax, x, 88, 30, 15, g, c, 6.4)
        arrow(ax, x, 80.5, x, 75); box(ax, x, 68, 30, 12, r, "orange", 6.6)
        arrow(ax, x, 62, x, 57); box(ax, x, 49.5, 30, 13, a, "grey", 6.4)
    for x in xs: line(ax, [x, x], [43, 39])
    line(ax, [17, 83], [39, 39]); arrow(ax, 50, 39, 50, 35)
    box(ax, 50, 29.5, 82, 11, "Weak labels (same category): label noise and shortcuts\n→ category-classifier baseline and 222-pair LLM-rated audit", "red", 6.6)
    arrow(ax, 50, 24, 50, 19)
    box(ax, 50, 12.5, 82, 11, "Evidence: resume-level paired statistics, LLM-rated audit,\nTalentCLEF transfer test", "green", 6.6)
    fig.savefig(f"{OUT}/fig_lit_to_rq.pdf", bbox_inches="tight", pad_inches=0.03); plt.close(fig)

pipeline(); lit()
