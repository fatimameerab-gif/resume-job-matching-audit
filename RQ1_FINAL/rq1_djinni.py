"""External benchmark on the Djinni Recruitment Dataset (MIT licence; Drobyshevskiy & Chaplynskyi, UNLP 2024): English candidate profiles and English job descriptions
of the Djinni IT platform. Both carry a 'Primary Keyword' (the candidate's / the job's main technology), used here as the category, exactly like the weak label of the main study.
Design (same as the main study, larger): per seed, resumes and jobs are split disjointly (resumes 200 train / 100 validation / 200 test; jobs 50/25/25 percent within each keyword);
every resume gets one job of its own keyword (label 1) and two jobs of other keywords (label 0). Models: TF-IDF (3,000 features, 1-2 grams, English stop words), BM25,
frozen cosine of the encoders, a pair-blind category classifier (TF-IDF + logistic regression on each text separately), and fine-tuned encoders (cosine loss, main recipe).
Threshold: chosen on validation. Metrics: AUC, accuracy, MRR over each resume's 3 candidates. No text is written to the results; only ids, keywords and scores.
Usage: python rq1_djinni.py [--encoders ...] [--finetune mpnet,JobBERT] [--seeds 5]"""
import os, re, time, argparse, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
warnings.filterwarnings("ignore")
OUT = "results/djinni"; N_KEYWORDS = 12; JOBS_PER_KW = 120; CAND_CANDIDATES_PER_KW = 120
RES_COLS = ["Position", "Highlights", "Looking For", "Moreinfo", "CV"]; JOB_COLS = ["Position", "Long Description"]


def load_djinni():
    from datasets import load_dataset
    last = None
    for rn in ("lang-uk/recruitment-dataset-candidate-profiles-english",):
        try: R = load_dataset(rn, split="train").to_pandas(); break
        except Exception as e: last = e; R = None
    if R is None: raise SystemExit(f"candidate-profile dataset not loadable: {last}")
    J = load_dataset("lang-uk/recruitment-dataset-job-descriptions-english", split="train").to_pandas()
    print("candidate columns:", list(R.columns), len(R), "| job columns:", list(J.columns), len(J), flush=True)
    return R, J


def _text(df, cols):
    cols = [c for c in cols if c in df.columns]
    return df[cols].fillna("").astype(str).agg("\n".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()


def prepare(R, J, seed=0, n_kw=N_KEYWORDS, per_kw=JOBS_PER_KW, min_len=300):
    kwc = "Primary Keyword"
    R = R.assign(text=_text(R, RES_COLS), kw=R[kwc].astype(str).str.strip()); J = J.assign(text=_text(J, JOB_COLS), kw=J[kwc].astype(str).str.strip())
    R = R[R.text.str.len() >= min_len]; J = J[J.text.str.len() >= min_len]
    cnt = pd.concat([R.kw.value_counts().rename("r"), J.kw.value_counts().rename("j")], axis=1).dropna()
    kws = cnt[(cnt.r >= 2 * per_kw) & (cnt.j >= 2 * per_kw)].assign(m=lambda x: x.min(axis=1)).sort_values("m", ascending=False).head(n_kw).index.tolist()
    rng = np.random.RandomState(1234)       # the keyword set and the pool are fixed; seeds only change splits and negatives
    Rp = pd.concat([R[R.kw == k].sample(per_kw, random_state=rng) for k in kws]).reset_index(drop=True)
    Jp = pd.concat([J[J.kw == k].sample(per_kw, random_state=rng) for k in kws]).reset_index(drop=True)
    Rp["rid"] = range(len(Rp)); Jp["jid"] = range(len(Jp))
    print("keywords:", kws, "| resumes", len(Rp), "| jobs", len(Jp), flush=True)
    return Rp[["rid", "kw", "text"]], Jp[["jid", "kw", "text"]], kws


def make_pairs(Rp, Jp, seed):
    rng = np.random.RandomState(seed); jsplit = {}
    for k, g in Jp.groupby("kw"):
        ids = rng.permutation(g.jid.values); n = len(ids); a, b = int(0.5 * n), int(0.75 * n)
        for i in ids[:a]: jsplit[i] = "train"
        for i in ids[a:b]: jsplit[i] = "val"
        for i in ids[b:]: jsplit[i] = "test"
    Jp = Jp.assign(split=Jp.jid.map(jsplit)); rows = []
    Rs = Rp.sample(frac=1, random_state=seed); take = {"train": 200, "val": 100, "test": 200}; pos = 0
    for sp, n in take.items():
        for _, r in Rs.iloc[pos:pos + n].iterrows():
            pool = Jp[Jp.split == sp]; same = pool[pool.kw == r.kw]; other = pool[pool.kw != r.kw]
            js = [same.iloc[rng.randint(len(same))]] + [other.iloc[i] for i in rng.choice(len(other), 2, replace=False)]
            for j in js: rows.append(dict(split=sp, resume_id=r.rid, job_id=j.jid, resume_kw=r.kw, job_kw=j.kw, resume_text=r.text, job_text=j.text, label=int(j.kw == r.kw)))
        pos += n
    return pd.DataFrame(rows)


def mrr(df, s):
    d = df.assign(s=s); rr = []
    for _, g in d.groupby("resume_id"):
        p = g.s[g.label == 1].iloc[0]; o = g.s[g.label == 0].values; rr.append(1 / (1 + (o > p).sum() + 0.5 * (o == p).sum()))
    return float(np.mean(rr))


def best_thr(s, y):
    c = np.unique(np.quantile(s, np.linspace(0.02, 0.98, 97))); a = np.array([accuracy_score(y, s >= t) for t in c]); b = c[a == a.max()]
    return float(b[np.argmin(np.abs(b - np.median(s)))])


def tfidf_cos(tr, X):
    v = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english", sublinear_tf=False).fit(pd.concat([tr.resume_text, tr.job_text]))
    f = lambda d: (v.transform(d.resume_text).multiply(v.transform(d.job_text))).sum(1).A1
    return [f(d) for d in X]


def bm25_scores(tr, X):
    from rank_bm25 import BM25Okapi
    tk = lambda t: re.findall(r"[a-z0-9+#.]+", t.lower())
    out = []
    for d in X:
        jobs = d.drop_duplicates("job_id"); bm = BM25Okapi([tk(t) for t in jobs.job_text]); idx = {j: i for i, j in enumerate(jobs.job_id)}; s = []
        cache = {}
        for r, j, rt in zip(d.resume_id, d.job_id, d.resume_text):
            if r not in cache: cache[r] = bm.get_scores(tk(rt))
            s.append(cache[r][idx[j]])
        s = np.array(s); out.append(s / (np.abs(s).max() + 1e-9))
    return out


def category_clf(tr, X):
    cats = sorted(set(tr.resume_kw) | set(tr.job_kw))
    R = tr.drop_duplicates("resume_id"); Jb = tr.drop_duplicates("job_id")
    vr = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english").fit(R.resume_text); vj = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english").fit(Jb.job_text)
    mr = LogisticRegression(max_iter=2000).fit(vr.transform(R.resume_text), R.resume_kw); mj = LogisticRegression(max_iter=2000).fit(vj.transform(Jb.job_text), Jb.job_kw)
    out = []
    for d in X:
        Pr = mr.predict_proba(vr.transform(d.resume_text)); Pj = mj.predict_proba(vj.transform(d.job_text))
        Pr = pd.DataFrame(Pr, columns=mr.classes_).reindex(columns=cats, fill_value=0).values; Pj = pd.DataFrame(Pj, columns=mj.classes_).reindex(columns=cats, fill_value=0).values
        out.append((Pr * Pj).sum(1))
    return out


def main(encoders="SBERT-MiniLM-L6-v2,SBERT-mpnet-base-v2,e5-base-v2,bge-base-en-v1.5,gte-base,JobBERT-v2", finetune="SBERT-mpnet-base-v2,JobBERT-v2", seeds=5, out=OUT, data=None):
    os.makedirs(out, exist_ok=True); t0 = time.time()
    R, J = data if data is not None else load_djinni(); Rp, Jp, kws = prepare(R, J)
    rows, preds = [], []
    enc_keys = [e for e in encoders.split(",") if e]; ft_keys = [e for e in finetune.split(",") if e]
    from colab_common import Encoder, ENCODERS
    from colab_v7b_finetune_hybrid import _pair_feats, _finetune, EPOCHS, BATCH_SIZE, LEARNING_RATE
    for seed in range(seeds):
        P = make_pairs(Rp, Jp, seed); tr, va, te = [P[P.split == s].reset_index(drop=True) for s in ("train", "val", "test")]
        sc = {}
        sc["TF-IDF cosine"] = tfidf_cos(tr, [va, te]); sc["BM25"] = bm25_scores(tr, [va, te]); sc["Category classifier (pair-blind)"] = category_clf(tr, [va, te])
        for k in enc_keys:
            enc = Encoder(k, chunk_long=True) if k == "stub" else Encoder(k, ENCODERS[k][0], ENCODERS[k][1], ENCODERS[k][2], chunk_long=True)
            sc[f"{k} frozen cosine"] = [_pair_feats(enc, d)[1] for d in (va, te)]; del enc
        for k in ft_keys:
            import gc, torch
            m = _finetune(k, tr, seed, EPOCHS, BATCH_SIZE, LEARNING_RATE); enc = Encoder(f"FT[{k}]", ENCODERS[k][0], ENCODERS[k][1], ENCODERS[k][2], chunk_long=True, model=m)
            sc[f"{k} fine-tuned cosine"] = [_pair_feats(enc, d)[1] for d in (va, te)]; del m, enc; gc.collect(); torch.cuda.empty_cache()
        for name, (sv, st) in sc.items():
            thr = best_thr(np.asarray(sv), va.label.values); p = (np.asarray(st) >= thr).astype(int)
            rows.append(dict(seed=seed, model=name, n_test=len(te), acc=accuracy_score(te.label, p), auc=roc_auc_score(te.label, st), mrr=mrr(te, np.asarray(st))))
            preds.append(pd.DataFrame(dict(seed=seed, model=name, resume_id=te.resume_id, job_id=te.job_id, resume_kw=te.resume_kw, job_kw=te.job_kw, label=te.label, score=np.asarray(st), pred=p)))
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(f"{out}/djinni_per_seed.csv", index=False); pd.concat(preds).to_csv(f"{out}/djinni_pair_predictions.csv", index=False)
    d = pd.DataFrame(rows); s = d.groupby("model")[["acc", "auc", "mrr"]].agg(["mean", "std"]).round(4); s.columns = ["_".join(c) for c in s.columns]
    s = s.reset_index().sort_values("auc_mean", ascending=False); s.to_csv(f"{out}/djinni_summary.csv", index=False)
    pd.DataFrame(dict(keyword=kws)).to_csv(f"{out}/djinni_keywords.csv", index=False); print(s.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--encoders", default="SBERT-MiniLM-L6-v2,SBERT-mpnet-base-v2,e5-base-v2,bge-base-en-v1.5,gte-base,JobBERT-v2")
    ap.add_argument("--finetune", default="SBERT-mpnet-base-v2,JobBERT-v2"); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args(); main(a.encoders, a.finetune, a.seeds)
