"""Second fine-tuning recipe: MultipleNegativesRankingLoss (MNRL) on the training pairs, to check that the fine-tuning result
does not depend on the CosineSimilarityLoss recipe of the main run.
Training: only the POSITIVE training pairs (resume, job with the same category) are used; the other jobs in the batch are the negatives (scale 20,
symmetric cross-entropy, AdamW, 10% linear warm-up, AMP, grad clip 1.0). Same epochs, batch size, learning rate and text length as the main recipe.
NOTE: with category-equality labels, two positives in one batch can belong to the same category, so some in-batch negatives are false negatives; we did not remove them.
Evaluation on the same five frozen Design-A test sets (150 pairs each): cosine score, threshold chosen on the validation resumes, AUC, accuracy, Hit@1 and MRR over each resume's candidates.
Per-pair scores are saved so the decomposition (category part vs. remainder) can be computed afterwards.
Usage: python rq1_mnrl.py [--encoders SBERT-mpnet-base-v2,SBERT-MiniLM-L6-v2,JobBERT-v2] [--seeds 5]"""
import os, time, argparse
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from colab_common import find_seed_dir, load_seed_pairs, ENCODERS, Encoder, load_st
from colab_v7b_finetune_hybrid import _pair_feats, _scored_cos, TRAIN_MAX_SEQ_LENGTH, USE_AMP, EPOCHS, BATCH_SIZE, LEARNING_RATE
from rq1_leave_category_out import rank_metrics
OUT = "results/mnrl"; SCALE = 20.0


def _train_mnrl(enc_key, tr, seed, epochs=EPOCHS, batch=BATCH_SIZE, lr=LEARNING_RATE):
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(seed); np.random.seed(seed)
    model = load_st(ENCODERS[enc_key][0]); orig = model.max_seq_length; model.max_seq_length = min(orig, TRAIN_MAX_SEQ_LENGTH)
    jp, rp = ENCODERS[enc_key][1], ENCODERS[enc_key][2]
    pos = tr[tr.label == 1]; R = [rp + r for r in pos.resume_text]; J = [jp + j for j in pos.job_text]
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
    n = len(R); steps = int(np.ceil(n / batch)) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr); sch = get_linear_schedule_with_warmup(opt, max(1, int(0.1 * steps)), steps)
    use_amp = (dev == "cuda") and USE_AMP; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    to_dev = lambda f: {k: v.to(dev) for k, v in f.items() if torch.is_tensor(v)}
    model.train()
    for _ in range(epochs):
        perm = np.random.permutation(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2: continue
            fa, fb = to_dev(model.tokenize([R[k] for k in idx])), to_dev(model.tokenize([J[k] for k in idx]))
            with torch.autocast(device_type="cuda", enabled=use_amp):
                ea, eb = model(fa)["sentence_embedding"].float(), model(fb)["sentence_embedding"].float()
            ea, eb = torch.nn.functional.normalize(ea, dim=-1), torch.nn.functional.normalize(eb, dim=-1)
            sim = SCALE * ea @ eb.T; lab = torch.arange(len(idx), device=dev)
            l = 0.5 * (torch.nn.functional.cross_entropy(sim, lab) + torch.nn.functional.cross_entropy(sim.T, lab))
            opt.zero_grad(); scaler.scale(l).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
    model.eval(); model.max_seq_length = orig
    return model


def main(encoders="SBERT-mpnet-base-v2,SBERT-MiniLM-L6-v2,JobBERT-v2", seeds=5, out=OUT):
    import gc, torch
    os.makedirs(out, exist_ok=True); sd = find_seed_dir(None); rows, preds = [], []; t0 = time.time()
    for seed in range(seeds):
        full_tr, te = load_seed_pairs(sd, seed)
        i_tr, i_va = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(full_tr, groups=full_tr.resume_id))
        tr, va = full_tr.iloc[i_tr].reset_index(drop=True), full_tr.iloc[i_va].reset_index(drop=True); yva, yte = va.label.values, te.label.values
        for key in [e.strip() for e in encoders.split(",") if e.strip()]:
            m = _train_mnrl(key, tr, seed); jp, rp = ENCODERS[key][1], ENCODERS[key][2]
            ft = Encoder(f"MNRL[{key}]", ENCODERS[key][0], jp, rp, chunk_long=True, model=m)
            _, cva = _pair_feats(ft, va); _, cte = _pair_feats(ft, te); sc = _scored_cos(f"{key} MNRL cosine", cva, cte, yva); p = sc.pred()
            h, mrr = rank_metrics(te, sc.test)
            rows.append(dict(seed=seed, encoder=key, recipe="MNRL", n_test=len(te), threshold=sc.thr, acc=accuracy_score(yte, p), bal_acc=balanced_accuracy_score(yte, p), auc=roc_auc_score(yte, sc.test), hit1=h, mrr=mrr))
            preds.append(pd.DataFrame(dict(seed=seed, encoder=key, recipe="MNRL", resume_id=te.resume_id.values, job_id=te.job_id.values, resume_category=te.resume_category.values,
                                           job_category=te.job_category.values, label=yte, score=sc.test, pred=p)))
            print(f"seed {seed} {key}: acc {rows[-1]['acc']:.3f} auc {rows[-1]['auc']:.3f} mrr {mrr:.3f} ({time.time() - t0:.0f}s)", flush=True)
            del m, ft; gc.collect(); torch.cuda.empty_cache()
            pd.DataFrame(rows).to_csv(f"{out}/mnrl_per_seed.csv", index=False); pd.concat(preds).to_csv(f"{out}/mnrl_pair_predictions.csv", index=False)
    d = pd.DataFrame(rows); s = d.groupby("encoder")[["acc", "bal_acc", "auc", "hit1", "mrr"]].agg(["mean", "std"]).round(4); s.columns = ["_".join(c) for c in s.columns]
    s.reset_index().to_csv(f"{out}/mnrl_summary.csv", index=False); print(s.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--encoders", default="SBERT-mpnet-base-v2,SBERT-MiniLM-L6-v2,JobBERT-v2"); ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(); main(a.encoders, a.seeds)
