# Is It Matching or Category Recognition? Auditing Weakly Supervised Text Matching, with a Case Study in Resume–Job Fit

Code, derived data, results and notebooks for the paper of the same name (submitted to ACM TKDD, release v3.0). **The repository contains no resume texts.**

## Main findings (weak label = same category)
- Frozen general-purpose encoders gave no advantage over TF-IDF (head accuracy 0.703–0.763 against 0.812); frozen JobBERT-v2 (0.825) was not significantly higher.
- Fine-tuning helps (accuracy 0.889–0.931), but a category classifier that never sees the pair explains most of the gain: for JobBERT-v2, 9.5 of 11.4 points.
- The advantage does not shrink on unseen categories, so it is a transferable same-topic similarity; we do not read it as better skill matching.
- Frozen dense encoders were less stable than TF-IDF under typos and reordering; fine-tuning removed most of this.
- The representation mattered more than the classifier on top of it.
- The labels are weak, the data are small (498 pairs, 166 resumes) and in-domain; nothing here says anything about real hiring decisions.

## Layout
- `RQ1_FINAL/`: data, all code, all results, tests (shared by the three research questions). Start with `RQ1_FINAL/README.md`.
- `RQ2_FINAL/`, `RQ3_FINAL/`: result tables of RQ2 and RQ3 with a README (the scripts are in `RQ1_FINAL/`).
- `notebooks/`: Kaggle notebooks (outputs removed); `notebooks/README.md`.
- `figures/`: paper figures.

## Data
SEEK postings (CC BY 4.0), ESCO and TalentCLEF are included. The Kaggle resume texts are not: download them and run `python restore_texts.py` in `RQ1_FINAL/` (personal names, addresses, profile URLs and e-mails are replaced by placeholders; spans and hashes are in `RQ1_FINAL/data`). See `RQ1_FINAL/DATA_STATEMENT.md` and `THIRD_PARTY_NOTICES.md`.

## Not repeated in this version
Paraphrase test, Djinni benchmark and cost/scalability numbers (incl. SPLADE timing) come from earlier runs (`notebooks/earlier_runs/`). SPLADE accuracy and the MNRL recipe are not reported.

## Ethics, AI use, contact
No human participants; no formal ethics approval was sought; only public data. All ratings are LLM ratings (Claude Sonnet 5.5). Claude (Anthropic) was also used for code correction and manuscript editing (disclosed in the paper). Meerab Fatima (first author); corresponding author: Dr Rania Shibl.

Code: MIT (`LICENSE`). Third-party data keep their own licences.
