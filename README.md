# Is It Matching or Category Recognition? Auditing Weakly Supervised Text Matching, with a Case Study in Resume–Job Fit

Code, derived data, results and notebooks for the paper of the same name (resubmission to ACM TKDD, release **v2.0**).

**Short version.** Resume–job matching models are often trained and evaluated with a weak label: "the resume category equals the job category". We audit what such a label measures: how much of an encoder's gain is real matching, and how much is just recognising the category.

![Evaluation pipeline](figures/Fig_evaluation_pipeline.png)

## Main findings (weak label = same category)

- **Frozen general-purpose encoders gave no advantage over a tuned TF-IDF cosine baseline** (head accuracy 0.685–0.765 against 0.805). Frozen JobBERT-v2 was higher but not significantly so after correction.
- **Fine-tuning helps a lot** (accuracy 0.885–0.931), but a **category classifier that never sees the pair already reaches 0.829–0.895**, so much of the gain can be category recognition. Fine-tuned JobBERT-v2 does not exceed its own category-classifier baseline by a significant margin.
- **The fine-tuning advantage did not shrink on unseen categories** and also held against independent human labels, so it is a transferable same-topic similarity. We do not read it as better skill matching.
- **Frozen dense encoders were less stable than TF-IDF under typos and reordering; fine-tuning removed most of this.**
- **The representation mattered more than the classifier on top of it.**
- The labels are weak, the data are small (498 pairs, 166 resumes) and in-domain, and nothing here says anything about real hiring decisions. See the paper for all caveats and exact numbers.

## Repository layout

```
RQ1_FINAL/   data, code, results, tests for RQ1 (+ shared pipeline code)
RQ2_FINAL/   code and results for RQ2
RQ3_FINAL/   code and results for RQ3
notebooks/   Kaggle notebooks 01-07 (final numbers) + archive_earlier_runs/
figures/     figure used in this README
```


| Folder | Research question | What is inside |
|---|---|---|
| `RQ1_FINAL/` | Where does the benefit of sentence encoders come from? | Data, code, results. Lexical baselines, six encoders (frozen and fine-tuned), category-classifier baseline, decomposition with bootstrap CI, leave-category-out, full-pool ranking, Design A/B, learning curve, MNRL, SPLADE and cross-encoder, Djinni, TalentCLEF, human labels. Start with `RQ1_FINAL/README.md`. |
| `RQ2_FINAL/` | How robust are TF-IDF and the encoders to lexical variation and source change? | Robustness suite (abbreviations, typos, reordering, CheckList, paraphrase), cross-source test, name-swap probe, anonymised human ratings. |
| `RQ3_FINAL/` | How much does the decision layer matter on a fixed representation? | Eight classifiers on TF-IDF, LSA and six dense encoders, Friedman/Nemenyi, Holm, Nadeau–Bengio, pipeline comparison. |
| `notebooks/` | – | Kaggle notebooks that reproduce the final numbers (`01`–`07`) and `archive_earlier_runs/` (earlier iterations, kept for transparency). See `notebooks/README.md`. |

Each RQ folder has its own `README.md`, `DATA_STATEMENT.md`, `NOTICE.md` and `TECHNICAL_NOTES.md`. If a README and the paper ever disagree, the paper tables (generated from the `results/` CSVs) are right.

## Data: what is and is not in this repository

| Source | Licence | In this repo? |
|---|---|---|
| SEEK Australia job postings (Zenodo 10.5281/zenodo.1220874) | CC BY 4.0 | Selected postings (563) included |
| ESCO occupations and skills (European Commission) | free reuse with acknowledgement | Derived files included |
| TalentCLEF 2026 Task A, English dev set | CC BY 4.0 | Included |
| Djinni job postings and candidates | MIT | See `RQ1_FINAL/results/djinni/` (derived results) |
| Kaggle "Updated Resume Dataset" (resumes) | CC0 as declared by the uploader, origin undocumented | **Texts removed.** Treated as potentially real personal data |
| Kaggle job postings used in earlier versions | declared CC0, origin undocumented | **Removed** |
| Human ratings | collected from three independent raters with consent | Anonymised item-level ratings only (raters A, B, C; no texts, no names, no free-text notes) |

Resume embeddings are not redistributed either. To rerun the experiments that need resume text, download the Kaggle file yourself (link and version in `RQ1_FINAL/NOTICE.md`) and run `python restore_texts.py`. Personal names were removed automatically (Presidio plus a filter) and personal identifiers by pattern. Two residual names were found afterwards; this is disclosed in the paper and in `DATA_STATEMENT.md`. Please read `DATA_STATEMENT.md` and `NOTICE.md` before reusing any data.

## Reproducing the results

1. **Quick check (CPU).** `pip install -r RQ1_FINAL/requirements.txt`, then `python RQ1_FINAL/check_environment.py` and `python -m pytest RQ1_FINAL/tests -q`.
2. **Final numbers (GPU).** Run the Kaggle notebooks in `notebooks/` in order (`01` … `07`) on a T4 with the pinned environment (`RQ1_FINAL/requirements_gpu_pinned.txt`, `RQ1_FINAL/kaggle_setup.py`). The saved outputs of our runs are in the `results/` folders.
3. **Long CPU jobs** (`rq3_fullpool_pipelines.py`, `rq3_classifier_grid_v3.py`) write checkpoints and resume after interruption.

## Limitations

- Labels are weak (category equality), the data come from three sources, and everything is in-domain.
- The five seeds reuse the same resumes, so they are not independent replications; we report resume-level paired tests and clustered intervals.
- Human labels cover a small sample; paraphrase raters disagreed on meaning preservation (kappa 0.04), so the paraphrase test is reported as a meaning-altering stress test.
- No claim is made about real hiring decisions, fairness or skill matching.

## Ethics and AI use

Only publicly available or properly licensed data and consented human ratings were used. The use of large language models, including an LLM paraphraser and an LLM judge in the robustness study, as well as Claude (Anthropic) for code correction and manuscript editing, is transparently disclosed in the paper’s AI-use statement.
## Citation
@article{fatima2026matching,
  title   = {Is It Matching or Category Recognition? Auditing Weakly Supervised Text Matching, with a Case Study in Resume--Job Fit},
  author  = {Fatima, Meerab and Ahmed, Hassan and Saremi, Shahrzad and Shibl, Rania and Nguyen, Thanh Thi},
  journal = {ACM Transactions on Knowledge Discovery from Data},
  year    = {2026},
  note    = {Under review. Code release v2.0}
}
```

## Contact

Meerab Fatima (first author); corresponding author: Dr Shahrzad Saremi.

## Licence

Code: MIT (`LICENSE`). Third-party data keep their own licences (table above and `NOTICE.md`).
