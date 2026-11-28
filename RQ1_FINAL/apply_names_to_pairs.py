"""Step 2 after scrub_names.py: replace resume_text in the pair files (frozen seeds etc.) by the text built from the NAME-SCRUBBED raw resumes.
Run from RQ1_FINAL (needs data_loading.py and pii_scrub.py of the repo). Keeps every id, label and split: only resume_text changes.
Usage: python apply_names_to_pairs.py --raw data/UpdatedResumeDataSet.csv --scrubbed UpdatedResumeDataSet_scrubbed.csv --files "data/eval_v7/frozen_seeds/pairs_seed*.csv" [--apply]
Dry run by default; with --apply it writes a .bak copy first. Then also replace data/UpdatedResumeDataSet.csv by the scrubbed file (keep the original elsewhere) so that pool texts and embeddings are rebuilt from scrubbed texts."""
import argparse, glob, shutil, pandas as pd
from data_loading import clean_text
from pii_scrub import scrub
ap = argparse.ArgumentParser(); ap.add_argument('--raw', required=True); ap.add_argument('--scrubbed', required=True); ap.add_argument('--files', required=True); ap.add_argument('--apply', action='store_true'); a = ap.parse_args()
raw = pd.read_csv(a.raw); new = pd.read_csv(a.scrubbed); assert len(raw) == len(new) and (raw.Category == new.Category).all()
col = [c for c in raw.columns if c.lower() == 'resume'][0]
key = {}
for i, t in enumerate(raw[col].astype(str)):
    c = clean_text(t); n = scrub(clean_text(new[col].iloc[i]))
    key.setdefault(c, n); key.setdefault(scrub(c), n)
for f in sorted(glob.glob(a.files, recursive=True)):
    d = pd.read_csv(f)
    if 'resume_text' not in d.columns: continue
    nn = d.resume_text.notna(); old = d.resume_text.astype(str); miss = nn & ~old.isin(key); assert not miss.any(), (f, int(miss.sum()), 'resume texts not found in raw data')
    out = old.where(~nn, old.map(key)); out = out.where(nn, d.resume_text); print(f, 'rows changed:', int(((out != old) & nn).sum()), 'of', len(d), '| rows without text (skipped):', int((~nn).sum()))
    if a.apply: shutil.copy(f, f + '.bak'); d['resume_text'] = out; d.to_csv(f, index=False)
