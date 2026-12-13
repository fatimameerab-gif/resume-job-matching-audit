"""Table of the full-pool ranking (RQ1), per-resume means over seeds (same definition as Figure 10 / Section 7.3)."""
import pandas as pd, sys
R = pd.read_csv(sys.argv[1] + "fullpool_ranking/per_resume.csv")
pr = R.groupby(["model", "resume_id"])[["mrr", "hit10", "p10", "ndcg10", "map"]].mean().groupby("model").mean()
nm = lambda m: (m.replace("SBERT-MiniLM-L6-v2", "MiniLM").replace("SBERT-mpnet-base-v2", "mpnet").replace("bge-base-en-v1.5", "bge")
                 .replace("e5-base-v2", "e5").replace("gte-base", "gte").replace(" cosine", "").replace("TF-IDF", "TF-IDF")
                 .replace("Random (simulated)", "Random"))
pr = pr.sort_values("ndcg10", ascending=False)
rows = [f"{nm(m)} & " + " & ".join(f"{pr.loc[m, c]:.3f}" for c in ["mrr", "hit10", "p10", "ndcg10", "map"]) + "\\\\" for m in pr.index]
open(sys.argv[2], "w").write("\n".join(rows) + "\n")
print(R.groupby("model").resume_id.nunique().unique(), R.n_candidates.min(), R.n_candidates.max())
