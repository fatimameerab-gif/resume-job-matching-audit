"""
AI-label report (replaces rq1_human_annotation_report.py; no human raters are involved).

Labels: one blind pass of one LLM (Claude Sonnet 5.5, claude-sonnet-5-5) scored each pair on a 0-2 fit scale
from the resume and job text, each truncated to the first 1,500 characters, without seeing the weak label.
AI fit = score >= 1. See results/ai_labels/README.md for the rubric and the limits.

Usage (from the RQ1 folder, after the embeddings in results/embeddings_pinned were regenerated from the name-redacted texts):
  python rq1_ai_label_report.py [--same-private PATH]  [--no-dense]
Inputs : results/ai_labels/item_scores_ai.csv, results/ai_labels/lexicon_items_ai.csv, data/resume_job_pairs_v3.csv,
         results/embeddings_pinned/*.npz  (not needed with --no-dense), and optionally the PRIVATE same-category file
         (item_id,resume_id,resume_text,job_text,ai_score; contains resume text, never publish it).
Outputs: results/ai_labels/{weak_label_audit.csv, model_vs_ai.csv, lexicon_summary.csv, same_category_summary.csv, same_category_models.csv}
"""
import argparse, hashlib, os
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.stats import spearmanr

OUT = "results/ai_labels"
ENC = ["SBERT-MiniLM-L6-v2", "SBERT-mpnet-base-v2", "e5-base-v2", "bge-base-en-v1.5", "gte-base", "JobBERT-v2"]
sha = lambda t: hashlib.sha1(str(t).encode("utf8")).hexdigest()


def clustered_boots(groups, n=2000, seed=0):
    u = np.unique(groups); g = {r: np.where(groups == r)[0] for r in u}
    rng = np.random.default_rng(seed)
    return [np.concatenate([g[r] for r in rng.choice(u, len(u))]) for _ in range(n)]


def score_table(m, mods, y, ybin_name, spearman_col, boots):
    def auc(col, yy, idx=None):
        idx = np.arange(len(m)) if idx is None else idx
        z = yy[idx]
        return roc_auc_score(z, m[col].values[idx]) if 0 < z.sum() < len(z) else np.nan
    out = []
    for c in mods:
        b = np.array([auc(c, y, i) for i in boots])
        r = {"model": c, f"auc_vs_{ybin_name}": auc(c, y), "lo": np.nanpercentile(b, 2.5), "hi": np.nanpercentile(b, 97.5),
             "spearman_vs_ai_score": spearmanr(m[c], m[spearman_col]).correlation}
        if c != mods[0]:
            d = np.array([auc(c, y, i) - auc(mods[0], y, i) for i in boots])
            r.update(diff_vs_tfidf=auc(c, y) - auc(mods[0], y), diff_lo=np.nanpercentile(d, 2.5), diff_hi=np.nanpercentile(d, 97.5))
        out.append(r)
    return pd.DataFrame(out).round(4)


def add_scores(m, ref, dense):
    R = ref.drop_duplicates("resume_id"); J = ref.drop_duplicates("job_id")
    v = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english").fit(pd.concat([R.resume_text, J.job_text]))
    m["TF-IDF"] = np.asarray(v.transform(m.resume_text).multiply(v.transform(m.job_text)).sum(1)).ravel()
    mods = ["TF-IDF"]
    if dense:
        for e in ENC:
            z = np.load(f"results/embeddings_pinned/{e}.npz", allow_pickle=True)
            E = dict(zip(z["keys"], z["vectors"]))
            m[e] = [float(E[sha(r)] @ E[sha(j)]) for r, j in zip(m.resume_text, m.job_text)]
            mods.append(e)
    return mods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--same-private", default=None)
    ap.add_argument("--no-dense", action="store_true")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    P = pd.read_csv("data/resume_job_pairs_v3.csv")

    d = pd.read_csv(f"{OUT}/item_scores_ai.csv")
    w, h = d.label.values, d.ai_fit_binary.values
    pd.DataFrame([dict(n=len(d), n_weak_pos=int(w.sum()), n_ai_fit=int(h.sum()), agreement=round((w == h).mean(), 4),
        weak_pos_rated_nofit=int(((w == 1) & (h == 0)).sum()), weak_neg_rated_fit=int(((w == 0) & (h == 1)).sum()),
        kappa_weak_vs_ai=round(cohen_kappa_score(w, h), 4), n_ai_score_2=int((d.ai_score == 2).sum()))]).to_csv(f"{OUT}/weak_label_audit.csv", index=False)

    m = d.merge(P[["resume_id", "job_id", "resume_text", "job_text"]], on=["resume_id", "job_id"], how="left")
    assert m.resume_text.notna().all() and len(m) == len(d)
    mods = add_scores(m, P, not a.no_dense)
    boots = clustered_boots(m.resume_id.values)
    t = score_table(m, mods, h, "ai", "ai_score", boots)
    tw = score_table(m, mods, w, "weak", "ai_score", boots)[["model", "auc_vs_weak"]]
    t.merge(tw, on="model").to_csv(f"{OUT}/model_vs_ai.csv", index=False)

    L = pd.read_csv(f"{OUT}/lexicon_items_ai.csv")
    pd.DataFrame([dict(n_items=len(L), preserved=int(L.ai_meaning_preserved.sum()), share=round(L.ai_meaning_preserved.mean(), 4),
        n_main=int((L.in_main_lexicon == 1).sum()), main_preserved=int(L[L.in_main_lexicon == 1].ai_meaning_preserved.sum()),
        n_extra=int((L.in_main_lexicon == 0).sum()), extra_preserved=int(L[L.in_main_lexicon == 0].ai_meaning_preserved.sum()))]).to_csv(f"{OUT}/lexicon_summary.csv", index=False)

    if a.same_private:
        S = pd.read_csv(a.same_private)
        c = S.ai_score.value_counts().reindex([0, 1, 2], fill_value=0)
        pd.DataFrame([dict(n=len(S), score0=int(c[0]), score1=int(c[1]), score2=int(c[2]), mean=round(S.ai_score.mean(), 3),
            share_fit_ge1=round((S.ai_score >= 1).mean(), 3))]).to_csv(f"{OUT}/same_category_summary.csv", index=False)
        mods = add_scores(S, P, not a.no_dense)
        sb = clustered_boots(S.resume_id.values)
        score_table(S, mods, (S.ai_score >= 1).astype(int).values, "ai", "ai_score", sb).to_csv(f"{OUT}/same_category_models.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.read_csv(f"{OUT}/weak_label_audit.csv").to_string(index=False)); print(pd.read_csv(f"{OUT}/model_vs_ai.csv").to_string(index=False))


if __name__ == "__main__":
    main()
