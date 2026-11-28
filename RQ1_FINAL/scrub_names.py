"""Remove personal names from the Kaggle resume texts (UpdatedResumeDataSet.csv) with Presidio (spaCy en_core_web_lg).
Row order and index are NOT changed, so resume_ids and the frozen splits stay valid. Run BEFORE any experiment.
Usage: python scrub_names.py --inp UpdatedResumeDataSet.csv --out UpdatedResumeDataSet_scrubbed.csv
Outputs: scrubbed CSV (same two columns), scrub_report.csv (per row: n_names) and scrub_examples.txt (what was removed, for manual spot-check; DO NOT publish it).
Filter: only PERSON spans that look like names (1-3 capitalised words, never seen in lowercase in the resumes, not found in the job postings) are removed; this protects technical terms (Docker, Kafka, Tableau) that Presidio alone wrongly flags. Limits: NER is not perfect (misses and false positives); report it as 'automatic name removal with Presidio, spot-checked on N resumes'."""
import argparse, re, pandas as pd
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
ap = argparse.ArgumentParser(); ap.add_argument('--inp', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--jobs', required=True, help='job postings CSV: its words protect technical terms from being removed')
ap.add_argument('--placeholder', default='', help='text that replaces a name; empty by default because the pipeline lowercases and strips brackets')
ap.add_argument('--min_score', type=float, default=0.6); a = ap.parse_args()
nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_lg"}]}).create_engine()
an = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
df = pd.read_csv(a.inp); tcol = [c for c in df.columns if c.lower() == 'resume'][0]
jb = pd.read_csv(a.jobs); jw = set(re.findall(r"[a-z0-9+#.]+", " ".join(jb.astype(str).agg(" ".join, axis=1)).lower()))
low = {}
for t in df[tcol].astype(str).unique():
    for w in set(re.findall(r'\b[a-z]{3,}\b', t)): low[w] = low.get(w, 0) + 1
def looks_like_name(sp):
    tk = sp.split()  # protect: tech terms (seen in job posts), ordinary words (seen in lowercase), long/odd spans
    return 1 <= len(tk) <= 3 and all(re.fullmatch(r"[A-Z][a-z]{2,}", t) and t.lower() not in jw and t.lower() not in low for t in tk)
out, rep, ex = [], [], []
for i, t in enumerate(df[tcol].astype(str)):
    res = [r for r in an.analyze(text=t, language="en", entities=["PERSON"], score_threshold=a.min_score)]
    res = sorted([r for r in res if looks_like_name(t[r.start:r.end])], key=lambda r: r.start); s = t; k = 0
    for r in reversed(res):
        ex.append(f"{i}\t{t[r.start:r.end]!r}\t{r.score:.2f}"); s = s[:r.start] + a.placeholder + s[r.end:]; k += 1
    out.append(s); rep.append(dict(row=i, n_names=k))
df[tcol] = out; df.to_csv(a.out, index=False)
pd.DataFrame(rep).to_csv("scrub_report.csv", index=False); open("scrub_examples.txt", "w").write("\n".join(ex))
r = pd.DataFrame(rep); print(f"rows={len(df)} rows_with_names={(r.n_names>0).sum()} total_names={r.n_names.sum()}")
