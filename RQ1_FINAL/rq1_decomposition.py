"""Decomposition of the fine-tuning gain over the TF-IDF head: Delta_total = Delta_cat + Delta_rem (resume level, percentile bootstrap over resumes, 10,000 draws)."""
import numpy as np, pandas as pd, os
from rq1_resume_level_tests import load, per_resume
d=load(); ref=per_resume(d,"TF-IDF head"); rng=np.random.default_rng(0); rows=[]
for tag,enc in [("MiniLM-L6","SBERT-MiniLM-L6-v2"),("mpnet-base","SBERT-mpnet-base-v2"),("e5-base","e5-base-v2"),("bge-base","bge-base-en-v1.5"),("gte-base","gte-base"),("JobBERT-v2","JobBERT-v2")]:
    ft=per_resume(d,f"{enc} fine-tuned head"); cat=per_resume(d,f"Category classifiers ({enc})")
    j=pd.concat([ref,cat,ft],axis=1,keys=["r","c","f"]).dropna(); n=len(j); idx=rng.integers(0,n,(10000,n))
    tot=(j.f-j.r).values*100; dc=(j.c-j.r).values*100; dr=(j.f-j.c).values*100
    row=dict(encoder=tag,n=n,cat_acc=j.c.mean(),ft_acc=j.f.mean(),ref_acc=j.r.mean())
    for k,v in (("total",tot),("cat",dc),("rem",dr)):
        b=v[idx].mean(1); row[k]=v.mean(); row[k+"_lo"],row[k+"_hi"]=np.percentile(b,[2.5,97.5])
    rows.append(row)
os.makedirs("results/decomposition",exist_ok=True); R=pd.DataFrame(rows); R.round(4).to_csv("results/decomposition/decomposition.csv",index=False); print(R.round(3).to_string())
