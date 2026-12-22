<div align="center">

# Is It Matching or Category Recognition?
### Auditing Weakly Supervised Text Matching, with a Case Study in Resume–Job Fit

[![License: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![Status](https://img.shields.io/badge/paper-in%20preparation-orange.svg)
![Release](https://img.shields.io/badge/release-v3.2-informational.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25539254.svg)](https://doi.org/10.5281/zenodo.25539254)
![Resume texts](https://img.shields.io/badge/resume%20texts-not%20included-red.svg)

**Meerab Fatima · Hassan Ahmed · Shahrzad Saremi · Rania Shibl · Thanh Thi Nguyen**

</div>

Code, derived data, results and notebooks for the paper. **No resume texts are included**; they are rebuilt locally from the public Kaggle file (see [Data](#data)).

**In one sentence.** Resume–job matchers are often trained and scored with a weak label, "the resume category equals the job category". We audit how much of an encoder's gain is real matching and how much is just recognising the category.

<p align="center">
  <img src="figures/Fig_evaluation_pipeline.png" alt="Evaluation pipeline" width="85%">
</p>

## Main findings

| # | Finding |
|---|---|
| 1 | Frozen general-purpose encoders gave **no advantage over TF-IDF** (head accuracy 0.703–0.763 vs 0.812); frozen JobBERT-v2 (0.825) was not significantly higher. |
| 2 | **Fine-tuning helps** (accuracy 0.889–0.931), but a category classifier that never sees the pair explains most of the gain (JobBERT-v2: 9.5 of 11.4 points). |
| 3 | The advantage **does not shrink on unseen categories**, so it is a transferable same-topic similarity. We do not read it as better skill matching. |
| 4 | Frozen dense encoders are **less stable than TF-IDF** under typos and reordering; fine-tuning removes most of this. |
| 5 | The **representation mattered more than the classifier** on top of it. |

The labels are weak, the data are small (498 pairs, 166 resumes) and in-domain. Nothing here says anything about real hiring decisions.

## Repository layout

| Folder | What is inside |
|---|---|
| [`RQ1_FINAL/`](RQ1_FINAL) | Data, **all code**, all results and tests (shared by the three research questions). Start with its `README.md`. |
| [`RQ2_FINAL/`](RQ2_FINAL) | RQ2 result tables: robustness (typos, reordering, abbreviations, CheckList, paraphrase), cross-source test, name-swap probe. |
| [`RQ3_FINAL/`](RQ3_FINAL) | RQ3 result tables: eight classifiers on fixed features, Friedman/Holm tests, pipeline comparison, full-pool ranking. |
| [`notebooks/`](notebooks) | Kaggle notebooks (outputs removed) and earlier runs. |
| [`figures/`](figures) | Figures of the paper. |
| [`extended_study/`](extended_study) | A second pipeline on public benchmarks (Djinni, TalentCLEF) with a security and robustness test: notebooks, result tables, figures. No texts. |

## Research questions

1. **RQ1.** Where does the benefit of sentence encoders come from? (lexical baselines, six encoders frozen and fine-tuned, category-classifier baseline, leave-category-out, full-pool ranking, Design A/B)
2. **RQ2.** How robust are TF-IDF and the encoders to lexical variation and source change?
3. **RQ3.** How much does the decision layer matter on a fixed representation?

## Data

| Source | Licence | In this repository? |
|---|---|---|
| SEEK Australia job postings ([Zenodo](https://doi.org/10.5281/zenodo.1220874)) | CC BY 4.0 | 563 selected postings |
| ESCO occupations and skills | free reuse with acknowledgement | derived files |
| TalentCLEF 2026 Task A, English dev set | CC BY 4.0 | yes |
| Djinni job postings and candidates | MIT | derived results only |
| Kaggle "Updated Resume Dataset" (resumes) | CC0 as declared, origin undocumented | **no texts** (treated as potentially real personal data) |

Personal names, addresses, profile URLs and e-mails were removed in two passes; the spans and SHA-256 hashes are in `RQ1_FINAL/data/`. To rebuild the texts, download the Kaggle file yourself and run `python restore_texts.py` inside `RQ1_FINAL/`. Please read `RQ1_FINAL/DATA_STATEMENT.md` and `THIRD_PARTY_NOTICES.md` before reusing any data.

## Reproducing

```bash
cd RQ1_FINAL
pip install -r requirements.txt
python check_environment.py
python restore_texts.py          # after downloading the Kaggle resume file
python -m pytest tests -q
```

GPU results come from two Kaggle T4 runs in a pinned environment (Python 3.13.16, torch 2.11.0, transformers 5.20.2, sentence-transformers 5.7.0); see `RQ1_FINAL/GPU_RUNBOOK.md` and `notebooks/README.md`. Saved outputs are in the `results/` folders. Long CPU jobs write checkpoints and resume after interruption.

**Not repeated in this version:** the paraphrase test, the Djinni benchmark and the cost/scalability numbers (incl. SPLADE timing) come from earlier runs (`notebooks/earlier_runs/`).

## Ethics and AI use

No human participants took part; only public data was used and no formal ethics approval was sought. All ratings (label audit, checks) were produced by an LLM (Claude Sonnet 5.5). Claude (Anthropic) was also used for code correction and manuscript editing, as disclosed in the paper. This is a research benchmark, not a hiring tool.

## Citation

```bibtex
@article{fatima2026matching,
  title   = {Is It Matching or Category Recognition? Auditing Weakly Supervised Text Matching, with a Case Study in Resume--Job Fit},
  author  = {Fatima, Meerab and Ahmed, Hassan and Saremi, Shahrzad and Shibl, Rania and Nguyen, Thanh Thi},
  journal = {ACM Transactions on Knowledge Discovery from Data},
  year    = {2026},
  note    = {In preparation. Code release v3.2}
}
```

## Contact and licence

Meerab Fatima (first author); corresponding author: Dr Rania Shibl.
Code: MIT ([`LICENSE`](LICENSE)). Third-party data keep their own licences.
