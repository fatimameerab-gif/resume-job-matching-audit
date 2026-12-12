"""TKDD version: replace every pair slot that used a Kaggle/Glassdoor job by a SEEK job of the SAME job category.
Everything else in every pair file (resumes, labels, splits, other jobs) stays identical, so the 240 annotated pairs (except those on Kaggle jobs) and all id-keyed files stay valid.
Needs data_protocol_v2.py with the Kaggle jobs dropped after id assignment (ids < 440 are the old Kaggle ids). Replacement is deterministic (seeded by file name and row).
Design B file: the replacement job must not occur in another split (checked by job text). Writes swap_log.csv (file, row, old job_id, new job_id, category). Run from RQ1_FINAL."""
import glob, hashlib, io, contextlib, numpy as np, pandas as pd
import data_protocol_v2 as dp
with contextlib.redirect_stdout(io.StringIO()): pool = dp.build_deduped_job_pool()
pool = pool[pool.job_source.isin(["seek_australia"])].reset_index(drop=True)   # SEEK only (same source type as the removed Kaggle jobs; ESCO descriptions are a different style)
KAGGLE_MAX_ID = 439
log = []
for f in sorted(glob.glob("data/**/*.csv", recursive=True)):
    try: head = pd.read_csv(f, nrows=0).columns
    except Exception: continue
    if not {"resume_id", "job_id", "job_category", "split"} <= set(head): continue
    d = pd.read_csv(f, dtype={"job_text": str}, keep_default_na=False)
    jid = d.job_id.astype(int); mask = jid <= KAGGLE_MAX_ID
    if not mask.any(): continue
    seed = int(hashlib.sha1(f.encode()).hexdigest()[:8], 16); rng = np.random.RandomState(seed)
    grouped = "job_text_key" in d.columns and "resume_and_job_grouped" in f
    keys_by_split = {}
    if grouped:
        pool_key = pool.set_index("job_id").text_clean.map(dp._job_text_key) if hasattr(dp, "_job_text_key") else None
    for i in np.where(mask.values)[0]:
        cat = d.at[i, "job_category"]; r = d.at[i, "resume_id"]; sp = d.at[i, "split"]
        cand = pool[pool.mapped_category == cat]
        used = set(d.loc[d.resume_id == r, "job_id"].astype(int))
        c2 = cand[~cand.job_id.isin(used)]
        if grouped:
            from eval_protocol_v7 import _job_text_key
            other_keys = set(d.loc[(d.split != sp) & (~mask), "job_text_key"])
            c2 = c2[~c2.text_clean.map(_job_text_key).isin(other_keys)]
        if len(c2) == 0: c2 = cand
        new = c2.iloc[int(rng.randint(0, len(c2)))]
        log.append(dict(file=f, row=int(i), old_job_id=int(d.at[i, "job_id"]), new_job_id=int(new.job_id), category=cat))
        d.at[i, "job_id"] = int(new.job_id); d.at[i, "job_text"] = new.text_clean
        if "job_text_key" in d.columns: d.at[i, "job_text_key"] = dp._job_text_key(new.text_clean) if hasattr(dp, "_job_text_key") else d.at[i, "job_text_key"]
        if "job_source" in d.columns: d.at[i, "job_source"] = "seek_australia"
    d.to_csv(f, index=False); print(f, "slots replaced:", int(mask.sum()))
pd.DataFrame(log).to_csv("swap_log.csv", index=False)
print("total replaced:", len(log))
