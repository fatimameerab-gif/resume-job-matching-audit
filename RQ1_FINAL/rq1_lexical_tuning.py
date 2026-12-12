"""Sensitivity analysis: tune TF-IDF and BM25 on the training pairs of each frozen seed only
(resume-grouped 3-fold CV), evaluate on the 150 test pairs. Output: results/lexical_tuning/summary.csv"""
import itertools, os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from rank_bm25 import BM25Okapi
from representations import build_pair_features
import warnings; warnings.filterwarnings("ignore")
OUT="results/lexical_tuning"; os.makedirs(OUT,exist_ok=True)
def best_thr(s,y):
    c=np.unique(s); c=(c[:-1]+c[1:])/2 if len(c)>1 else c
    return max(c,key=lambda t:((s>=t)==y).mean())
def mrr_of(df,s):
    d=df.assign(s=s); r=[]
    for _,g in d.groupby("resume_id"):
        if g.label.sum()==0: continue
        rk=g.s.rank(ascending=False,method="average"); r.append(1/rk[g.label==1].min())
    return float(np.mean(r))
def tf_cos(cfg,trn,oth):
    v=TfidfVectorizer(max_features=cfg[0],sublinear_tf=cfg[1],min_df=cfg[2],ngram_range=cfg[3],stop_words="english")
    v.fit(pd.concat([trn.resume_text,trn.job_text]))
    f=lambda d:np.asarray((v.transform(d.resume_text).multiply(v.transform(d.job_text))).sum(1)).ravel()
    return f(trn),f(oth),v
def bm_scores(cfg,df,corpus_col="resume_text",q_col="job_text"):
    k1,b=cfg; docs=df[corpus_col].drop_duplicates().tolist(); idx={d:i for i,d in enumerate(docs)}
    bm=BM25Okapi([d.split() for d in docs],k1=k1,b=b); cache={}; out=[]
    for r,j in zip(df[corpus_col],df[q_col]):
        if j not in cache: cache[j]=bm.get_scores(j.split())
        out.append(cache[j][idx[r]]/max(len(j.split()),1))
    return np.array(out)
TG=[(m,s,d,n) for m in (3000,20000,None) for s in (False,True) for d in (1,2) for n in ((1,1),(1,2))]
BG=[(k,b) for k in (0.9,1.2,1.5,2.0) for b in (0.25,0.5,0.75,1.0)]
rows=[]
for seed in range(5):
    d=pd.read_csv(f"data/eval_v7/frozen_seeds/pairs_seed{seed}.csv"); tr=d[d.split=="train"].reset_index(drop=True); te=d[d.split=="test"].reset_index(drop=True)
    folds=list(GroupKFold(3).split(tr,groups=tr.resume_id))
    def inner_tf(cfg):
        a=[];oof=np.zeros(len(tr))
        for i,j in folds:
            s_tr,s_te,_=tf_cos(cfg,tr.iloc[i],tr.iloc[j]); a.append(roc_auc_score(tr.label.iloc[j],s_te)); oof[j]=s_te
        return np.mean(a),oof
    def evaluate_tf(cfg,tag,thr_from_oof):
        s_tr,s_te,v=tf_cos(cfg,tr,te)
        thr=best_thr(inner_tf(cfg)[1] if thr_from_oof else s_tr,tr.label.values)
        acc=((s_te>=thr)==te.label.values).mean(); auc=roc_auc_score(te.label,s_te); m=mrr_of(te,s_te)
        R=lambda x:v.transform(x).toarray()
        Xtr,_=build_pair_features(R(tr.resume_text),R(tr.job_text),mode="absdiff_cos"); Xte,_=build_pair_features(R(te.resume_text),R(te.job_text),mode="absdiff_cos")
        lr=LogisticRegression(max_iter=2000,class_weight="balanced",random_state=42).fit(Xtr,tr.label)
        p=lr.predict_proba(Xte)[:,1]
        rows.append(dict(seed=seed,model=tag,acc_cos=acc,auc_cos=auc,mrr=m,acc_head=(lr.predict(Xte)==te.label.values).mean(),auc_head=roc_auc_score(te.label,p),cfg=str(cfg)))
    evaluate_tf((3000,False,1,(1,2)),"TF-IDF, default",False)
    best=max(TG,key=lambda c:inner_tf(c)[0]); evaluate_tf(best,"TF-IDF, tuned",True)
    # BM25 (query = job text, document = resume text; score divided by query length)
    def inner_bm(cfg):
        a=[];oof=np.zeros(len(tr))
        for i,j in folds:
            s=bm_scores(cfg,tr.iloc[j]); a.append(roc_auc_score(tr.label.iloc[j],s)); oof[j]=s
        return np.mean(a),oof
    def evaluate_bm(cfg,tag):
        s_tr=bm_scores(cfg,tr); s_te=bm_scores(cfg,te); thr=best_thr(inner_bm(cfg)[1],tr.label.values)
        rows.append(dict(seed=seed,model=tag,acc_cos=((s_te>=thr)==te.label.values).mean(),auc_cos=roc_auc_score(te.label,s_te),mrr=mrr_of(te,s_te),acc_head=np.nan,auc_head=np.nan,cfg=str(cfg)))
    evaluate_bm((1.2,0.75),"BM25, default, normalized"); evaluate_bm(max(BG,key=lambda c:inner_bm(c)[0]),"BM25, tuned")
    print("seed",seed,"done",flush=True)
p=pd.DataFrame(rows); p.to_csv(f"{OUT}/per_seed.csv",index=False)
g=p.groupby("model").agg(["mean",lambda x:x.std(ddof=1)]); g.to_csv(f"{OUT}/summary.csv"); print(g.round(3).to_string())
