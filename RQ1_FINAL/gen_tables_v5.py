"""Builds LaTeX table bodies from the result CSVs (no hand-typed numbers). Output: gen/<name>.tex"""
import pandas as pd, numpy as np, glob, os, sys
R = "/tmp/full5/R/results/"; O = "/home/claude/w/v5/gen/"; PRR="/home/claude/w/repo_x/repo/RQ1_FINAL/results/paraphrase_robust/"
def f3(x): return f"{x:.3f}"
def f2(x): return f"{x:.2f}"
def sg(x, d=3):
    s = f"{abs(x):.{d}f}"; return ("$+$" if x >= 0 else "$-$") + s if False else (f"$+{s}$" if x >= 0 else f"$-{s}$")
def ci(lo, hi, d=3):
    a = f"{lo:.{d}f}".replace("-", "$-$"); b = f"{hi:.{d}f}".replace("-", "$-$"); return f"[{a}, {b}]"
def pf(p, d=3):
    return "$<0.001$" if p < 0.001 else f"{p:.{d}f}" if p < 0.1 else f"{p:.2f}"
def w(name, rows): open(O + name + ".tex", "w").write("\n".join(rows) + "\n")

# ---- rq1 main table
a = pd.read_csv(R + "colab_v7b_finetune_pinned/finetune_summary_clean.csv").set_index("model")
def r(m): return a.loc[m]
rows = []
tf = r("TF-IDF head"); tc = r("TF-IDF cosine (zero-shot)")
rows.append(f"TF-IDF (head) & \\multicolumn{{2}}{{c}}{{{f3(tf.acc_mean)} $\\pm$ {f3(tf.acc_sd)} \\ / \\ {f3(tf.auc_mean)}}} & \\multicolumn{{2}}{{c}}{{---}}\\\\")
rows.append(f"TF-IDF (cosine) & \\multicolumn{{2}}{{c}}{{{f3(tc.acc_mean)} $\\pm$ {f3(tc.acc_sd)} \\ / \\ {f3(tc.auc_mean)}}} & \\multicolumn{{2}}{{c}}{{---}}\\\\")
ENC = [("MiniLM-L6-v2", "SBERT-MiniLM-L6-v2"), ("mpnet-base-v2", "SBERT-mpnet-base-v2"), ("e5-base-v2", "e5-base-v2"), ("bge-base-en-v1.5", "bge-base-en-v1.5"), ("gte-base", "gte-base"), ("JobBERT-v2", "JobBERT-v2")]
for lab, k in ENC:
    fz = r(f"{k} frozen head"); ft = r(f"{k} fine-tuned head")
    rows.append(f"{lab} & {f3(fz.acc_mean)} $\\pm$ {f3(fz.acc_sd)} & {f3(fz.auc_mean)} & {f3(ft.acc_mean)} $\\pm$ {f3(ft.acc_sd)} & {f3(ft.auc_mean)}\\\\")
rows.append("\\midrule")
for lab, k in [("mpnet", "SBERT-mpnet-base-v2"), ("JobBERT-v2", "JobBERT-v2")]:
    fz = r(f"Hybrid TF-IDF + {k} frozen (weighted)"); ft = r(f"Hybrid TF-IDF + {k} fine-tuned (weighted)")
    rows.append(f"Hybrid TF-IDF + {lab} (weighted) & {f3(fz.acc_mean)} $\\pm$ {f3(fz.acc_sd)} & {f3(fz.auc_mean)} & {f3(ft.acc_mean)} $\\pm$ {f3(ft.acc_sd)} & {f3(ft.auc_mean)}\\\\")
c = pd.read_csv(R + "category_baseline/summary.csv").set_index("model")
cc = lambda n: c.loc[f"Category classifiers ({n})"]
rows.append("\\midrule")
rows.append(f"Category classifiers$^{{\\dagger}}$: TF-IDF / mpnet / JobBERT-v2 & \\multicolumn{{4}}{{c}}{{{f3(cc('TF-IDF').acc_mean)} / {f3(cc('SBERT-mpnet-base-v2').acc_mean)} / {f3(cc('JobBERT-v2').acc_mean)} \\ (AUC {f3(cc('TF-IDF').auc_mean)} / {f3(cc('SBERT-mpnet-base-v2').auc_mean)} / {f3(cc('JobBERT-v2').auc_mean)})}}\\\\")
w("rq1", rows)

# ---- category baseline table
rows = []
for lab, k in [("TF-IDF", "TF-IDF"), ("MiniLM-L6-v2", "SBERT-MiniLM-L6-v2"), ("mpnet-base-v2", "SBERT-mpnet-base-v2"), ("e5-base-v2", "e5-base-v2"), ("bge-base-en-v1.5", "bge-base-en-v1.5"), ("gte-base", "gte-base"), ("JobBERT-v2", "JobBERT-v2")]:
    x = cc(k); rows.append(f"{lab} & {f3(x.acc_mean)} & {f3(x.auc_mean)} & {f3(x.hit1_mean)} & {f3(x.mrr_mean)} & {f3(x.resume_cat_acc_mean)} & {f3(x.job_cat_acc_mean)}\\\\")
w("cat", rows)

# ---- resume-level table
d = pd.read_csv(R + "resume_level/resume_level_pairwise.csv")
NM = {"SBERT-mpnet-base-v2 fine-tuned head": "mpnet fine-tuned", "SBERT-MiniLM-L6-v2 fine-tuned head": "MiniLM fine-tuned", "JobBERT-v2 fine-tuned head": "JobBERT-v2 fine-tuned",
      "JobBERT-v2 frozen head": "JobBERT-v2 frozen", "SBERT-mpnet-base-v2 frozen head": "mpnet frozen", "SBERT-MiniLM-L6-v2 frozen head": "MiniLM frozen", "TF-IDF cosine (zero-shot)": "TF-IDF cosine",
      "TF-IDF head": "TF-IDF head", "Category classifiers (SBERT-mpnet-base-v2)": "Category clf.\\ (mpnet)", "Category classifiers (JobBERT-v2)": "Category clf.\\ (JobBERT-v2)", "Category classifiers (TF-IDF)": "Category clf.\\ (TF-IDF)"}
rows = []
for _, x in d.iterrows():
    rows.append(f"{NM[x.model_a]} & {NM[x.model_b]} & {sg(x['diff'])} {ci(x.ci_lo, x.ci_hi)} & {pf(x.p_holm)}\\\\")
w("resume", rows)

# ---- leave-category-out
l = pd.read_csv(R + "leave_category_out/summary.csv").set_index("model")
order = [("JobBERT-v2 fine-tuned head", "JobBERT-v2 fine-tuned head"), ("SBERT-mpnet-base-v2 fine-tuned head", "mpnet fine-tuned head"), ("SBERT-MiniLM-L6-v2 fine-tuned head", "MiniLM fine-tuned head"),
         ("JobBERT-v2 frozen head", "JobBERT-v2 frozen head"), ("JobBERT-v2 frozen cosine (zero-shot)", "JobBERT-v2 frozen cosine"), ("SBERT-MiniLM-L6-v2 frozen head", "MiniLM frozen head"),
         ("SBERT-mpnet-base-v2 frozen head", "mpnet frozen head"), ("SBERT-mpnet-base-v2 frozen cosine (zero-shot)", "mpnet frozen cosine"), ("TF-IDF cosine (zero-shot)", "TF-IDF cosine"), ("TF-IDF head", "TF-IDF head")]
rows = [f"{lab} & {f3(l.loc[k].auc_mean)} & {f3(l.loc[k].acc_mean)} & {f3(l.loc[k].hit1_mean)} & {f3(l.loc[k].mrr_mean)}\\\\" for k, lab in order]
k = [i for i in l.index if i.startswith("Category classifiers")][0]
rows.append(f"Category clf.\\ (TF-IDF; cannot predict unseen categories) & {f3(l.loc[k].auc_mean)} & {f3(l.loc[k].acc_mean)} & {f3(l.loc[k].hit1_mean)} & {f3(l.loc[k].mrr_mean)}\\\\")
w("lco", rows)

# ---- full pool
p = pd.read_csv(R + "fullpool_ranking/summary.csv").set_index("model")
order = [("Category classifiers (JobBERT-v2)", "Category clf., JobBERT-v2 features"), ("JobBERT-v2 fine-tuned cosine", "JobBERT-v2 fine-tuned"), ("SBERT-mpnet-base-v2 fine-tuned cosine", "mpnet fine-tuned"), ("e5-base-v2 fine-tuned cosine", "e5 fine-tuned"),
         ("bge-base-en-v1.5 fine-tuned cosine", "bge fine-tuned"), ("gte-base fine-tuned cosine", "gte fine-tuned"), ("SBERT-MiniLM-L6-v2 fine-tuned cosine", "MiniLM fine-tuned"), ("JobBERT-v2 frozen cosine", "JobBERT-v2 frozen"),
         ("Category classifiers (SBERT-mpnet-base-v2)", "Category clf., mpnet features"), ("Category classifiers (TF-IDF)", "Category clf., TF-IDF"), ("TF-IDF cosine", "TF-IDF"), ("SBERT-mpnet-base-v2 frozen cosine", "mpnet frozen"),
         ("SBERT-MiniLM-L6-v2 frozen cosine", "MiniLM frozen"), ("bge-base-en-v1.5 frozen cosine", "bge frozen"), ("gte-base frozen cosine", "gte frozen"), ("e5-base-v2 frozen cosine", "e5 frozen"), ("Random (simulated)", "Random (simulated)")]
order = sorted(order, key=lambda t: -p.loc[t[0]].ndcg10_mean) if False else order
rows = []
for k, lab in sorted(order, key=lambda t: (t[0].startswith("Random"), -p.loc[t[0]].ndcg10_mean)):
    x = p.loc[k]; rows.append(f"{lab} & {f3(x.mrr_mean)} & {f3(x.hit10_mean)} & {f3(x.p10_mean)} & {f3(x.ndcg10_mean)} & {f3(x.map_mean)}\\\\")
w("pool", rows)

# ---- design B
b = pd.read_csv(R + "design_b_dense/summary.csv").set_index("model"); nb = pd.read_csv(R + "design_b_dense/vs_tfidf_nadeau_bengio.csv"); nb = nb[nb.metric == "acc"].set_index("model")
order = [("JobBERT-v2 fine-tuned head", "JobBERT-v2 fine-tuned"), ("SBERT-mpnet-base-v2 fine-tuned head", "mpnet fine-tuned"), ("SBERT-MiniLM-L6-v2 fine-tuned head", "MiniLM fine-tuned"), ("TF-IDF head", "TF-IDF head"),
         ("JobBERT-v2 frozen head", "JobBERT-v2 frozen"), ("gte-base frozen head", "gte-base frozen"), ("bge-base-en-v1.5 frozen head", "bge-base-en-v1.5 frozen"), ("SBERT-mpnet-base-v2 frozen head", "mpnet frozen"),
         ("SBERT-MiniLM-L6-v2 frozen head", "MiniLM frozen"), ("e5-base-v2 frozen head", "e5-base-v2 frozen")]
rows = []
for k, lab in order:
    x = b.loc[k]
    if k == "TF-IDF head": rows.append(f"{lab} & {f3(x.acc)} & {f3(x.auc)} & reference & ---\\\\")
    else:
        y = nb.loc[k]; rows.append(f"{lab} & {f3(x.acc)} & {f3(x.auc)} & {sg(y.mean_diff_vs_tfidf)} {ci(y.ci_lo, y.ci_hi)} & {pf(y.p_holm)}\\\\")
w("designb", rows)

# ---- CheckList table (scaled tolerance, all models)
C = pd.concat([pd.read_csv(p_) for p_ in sorted(glob.glob(R + "robust_stronger/*/checklist_summary.csv"))])
C["model"] = C.model.str.replace("SBERT-", "").str.replace("-base-v2", "").str.replace("-L6-v2", "").str.replace("-base-en-v1.5", "").str.replace("-base", "")
order = [("TF-IDF cosine", "TF-IDF cosine"), ("TF-IDF head", "TF-IDF head"), ("MiniLM frozen head", "MiniLM frozen"), ("mpnet frozen head", "mpnet frozen"), ("bge frozen head", "bge frozen"), ("e5-base-v2 frozen head".replace("-base-v2", ""), "e5 frozen"),
         ("gte frozen head", "gte frozen"), ("JobBERT-v2 frozen head", "JobBERT-v2 frozen"), ("MiniLM fine-tuned head", "MiniLM fine-tuned"), ("mpnet fine-tuned head", "mpnet fine-tuned"), ("JobBERT-v2 fine-tuned head", "JobBERT-v2 fine-tuned")]
piv = C.pivot_table(index="model", columns="test", values="pass_rate")
rows = []
tests = ["INV_filler", "INV_punct", "DIR_up_copy_job", "DIR_down_foreign"]
for k, lab in order:
    if k not in piv.index: print("missing", k, list(piv.index)); continue
    rows.append(f"{lab} & " + " & ".join(f2(piv.loc[k, t]) for t in tests) + "\\\\")
w("rq2", rows)
# n tested pairs
print(C.groupby("test")[["n_pairs", "n_resumes"]].first())
# ---- robustness table
RS = pd.concat([pd.read_csv(p_) for p_ in sorted(glob.glob(R + "robust_stronger/*/robust_summary.csv"))]); RS = RS[RS.side == "both"]
PR = pd.concat([pd.read_csv(p_) for p_ in sorted(glob.glob(PRR + "*/robust_summary.csv"))]); PR = PR[PR.side == "both"]
def g(df, model, kind, param):
    x = df[(df.model == model) & (df.kind == kind) & (np.isclose(df.param, param))]; return x.iloc[0]
MODELS = [("TF-IDF cosine", "TF-IDF cosine"), ("TF-IDF head", "TF-IDF head"), ("SBERT-MiniLM-L6-v2 frozen head", "MiniLM frozen"), ("SBERT-mpnet-base-v2 frozen head", "mpnet frozen"), ("bge-base-en-v1.5 frozen head", "bge frozen"),
          ("e5-base-v2 frozen head", "e5 frozen"), ("gte-base frozen head", "gte frozen"), ("JobBERT-v2 frozen head", "JobBERT-v2 frozen"), ("SBERT-MiniLM-L6-v2 fine-tuned head", "MiniLM fine-tuned"),
          ("SBERT-mpnet-base-v2 fine-tuned head", "mpnet fine-tuned"), ("JobBERT-v2 fine-tuned head", "JobBERT-v2 fine-tuned")]
rows = []
def pp(x): return f"{x*100:+.1f}".replace("-", "$-$").replace("+", "$+$") if abs(x*100) >= 0.05 else "0.0"
for k, lab in MODELS:
    e = g(RS, k, "esco_all", 1.0); t = g(RS, k, "typo", 0.2); ro = g(RS, k, "reorder", 1.0); pa = g(PR, k, "paraphrase", 1.0)
    rows.append(f"{lab} & {pp(e.dacc)} ({e.flip*100:.1f}) & {pp(t.dacc)} ({t.flip*100:.1f}) & {pp(ro.dacc)} ({ro.flip*100:.1f}) & {pp(pa.dacc)} ({pa.flip*100:.1f})\\\\")
w("rob", rows)
print(open(O + "rob.tex").read())

# ---- RQ3 tables
Q = "/tmp/full5/R3/results/rq3/"
pc = pd.read_csv(Q + "pipeline_comparison.csv").set_index("model"); pv = pd.read_csv(Q + "pipeline_vs_tfidf_head.csv").set_index("model")
rows = []
order = [("mpnet fine-tuned", "SBERT-mpnet-base-v2 fine-tuned head"), ("Hybrid TF-IDF + mpnet fine-tuned (weighted)", "Hybrid TF-IDF + SBERT-mpnet-base-v2 fine-tuned (weighted)"), ("JobBERT-v2 fine-tuned", "JobBERT-v2 fine-tuned head"),
         ("MiniLM fine-tuned", "SBERT-MiniLM-L6-v2 fine-tuned head"), ("TF-IDF + tuned gradient boosting", "TF-IDF + tuned GradientBoosting (RQ3)"), ("LSA + tuned RBF-SVM", "LSA + tuned RBF-SVM (RQ3)"),
         ("TF-IDF cosine (zero-shot)", "TF-IDF cosine (zero-shot)"), ("JobBERT-v2 frozen head", "JobBERT-v2 frozen head"), ("Hybrid TF-IDF + mpnet frozen (weighted)", "Hybrid TF-IDF + SBERT-mpnet-base-v2 frozen (weighted)"),
         ("TF-IDF head (untuned)", "TF-IDF head"), ("mpnet frozen head", "SBERT-mpnet-base-v2 frozen head")]
for lab, k in order:
    x = pc.loc[k]
    gain = "reference" if k == "TF-IDF head" else f"{sg(pv.loc[k].dMRR)} {ci(pv.loc[k].lo, pv.loc[k].hi)}"
    rows.append(f"{lab} & {f3(x.auc)} & {f3(x.hit1)} & {f3(x.mrr)} & {gain}\\\\")
w("rq3", rows)
pp_ = pd.read_csv(R + "pipeline_paired/pipeline_paired.csv")
NM2 = {"SBERT-mpnet-base-v2 fine-tuned head": "mpnet fine-tuned", "SBERT-MiniLM-L6-v2 fine-tuned head": "MiniLM fine-tuned", "JobBERT-v2 fine-tuned head": "JobBERT-v2 fine-tuned",
       "TF-IDF + tuned gradient boosting": "TF-IDF + tuned gradient boosting", "TF-IDF head": "TF-IDF head (untuned)", "TF-IDF cosine (zero-shot)": "TF-IDF cosine"}
rows = [f"{NM2[x.a]} & {NM2[x.b]} & {sg(x['diff'])} {ci(x.ci_lo, x.ci_hi)} & {pf(x.p_holm)}\\\\" for _, x in pp_.iterrows()]
w("pipe", rows)
print(open(O + "rq3.tex").read())
