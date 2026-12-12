# Is It Matching or Category Recognition? Auditing weakly supervised text matching (resume–job fit)

Code, derived data, results and notebooks for the paper of the same name (submitted to ACM TKDD, release v3.0).

## Main findings (weak label = same category)
- Frozen general-purpose encoders gave no advantage over TF-IDF (head accuracy 0.703–0.763 against 0.812); frozen JobBERT-v2 (0.825) was not significantly higher.
- Fine-tuning helps (accuracy 0.889–0.931), but a category classifier that never sees the pair explains most of the gain: for JobBERT-v2, 9.5 of 11.4 points.
- The advantage does not shrink on unseen categories, so it is a transferable same-topic similarity; we do not read it as better skill matching.
- Frozen dense encoders were less stable than TF-IDF under typos and reordering; fine-tuning removed most of this.
- The representation mattered more than the classifier on top of it.
- The labels are weak, the data are small (498 pairs, 166 resumes) and in-domain; nothing here says anything about real hiring decisions.

Code is MIT (`LICENSE`); third-party data keep their own licences (`NOTICE.md`, `THIRD_PARTY_NOTICES.md`).
 **The repository contains no resume texts.** Resume texts and the Kaggle job texts are not redistributed; they are rebuilt locally from the original Kaggle files (see "Restoring the texts").

Labels are weak: a pair is positive when the resume category equals the job category. Data: 166 unique resumes (25 categories), 498 pairs, five frozen seeds (150 test pairs each), 20 job-grouped splits (Design B).

## Folders
- `data/`: pair files (texts blanked where needed), SEEK postings (CC BY 4.0), ESCO, TalentCLEF dev set, `name_redaction_spans.csv` and `resume_text_hashes.csv` (name/address redaction spans and SHA-256 hashes of the texts).
- `results/`: every CSV behind the paper tables and figures (`rq1…`, `rq2/`, `rq3/`, `rq3_dense/`, `lexical_tuning/`, `decomposition/`, `fullpool_*`, `resume_level/`, `robust_stronger/`, `ai_labels/`, `ENVIRONMENT.txt`).
- `results/ai_labels/`: LLM-rater outputs (Claude Sonnet 5.5, single blind pass, 0/1/2 rubric); see its README. No human raters were used.
- - Scripts: `rq1_*.py`, `rq2_*.py`, `rq3_*.py`, `colab_*.py`/`run_*.py` (GPU), `make_paper_figures.py`, `make_cd_figure.py`, `make_fullpool_figure.py`, `gen_tables_v5.py` (tables and figures from `results/`).

## Restoring the texts
1. Download from Kaggle: `UpdatedResumeDataSet.csv` (Jillani SofTech, CC0) and `data_science_job_postings_672.csv` / `Uncleaned_DS_jobs.csv` (Rashik Rahman, CC0; only used in earlier data versions) into `data/`.
2. `python restore_texts.py` rebuilds the pair files and checks the SHA-256 hashes. Person names, addresses, profile URLs and e-mails are replaced by placeholders (` NAME `, ` ADDRESS `, …) using `scrub_names.py` (Presidio) and `data/name_redaction_spans.csv`.

## Reproducing
- `pip install -r requirements.txt`, `python check_environment.py`, `python -m pytest tests -q` (after restoring the texts; the tests need the Kaggle files).
- CPU steps: `full_comparison.py`, `run_v7_local.py`, `rq1_*.py`, `rq2_*.py`, `rq3_classifier_grid_v3.py`, `rq3_dense_per_rep.py <encoder> 0`, `rq3_pipeline_comparison.py`, `rq3_fullpool_pipelines.py 0,1,2,3,4`. On a 2-core machine run at most two jobs at a time with `OMP_NUM_THREADS=1`.
- GPU steps (embeddings, fine-tuning, robustness): `GPU_RUNBOOK.md`, pinned environment in `requirements_gpu_pinned.txt` and `results/ENVIRONMENT.txt` (Kaggle T4, Python 3.13.16, torch 2.11.0, transformers 5.20.2, sentence-transformers 5.7.0).
- Embedding files are not included (they are derived from resume text); the GPU scripts regenerate them.

## Not repeated in this version
The paraphrase test, the Djinni external benchmark and the cost/scalability measurements (including SPLADE timing) come from earlier runs; their notebooks are in `notebooks/earlier_runs/` (outputs removed) and the paper says they were not repeated. The SPLADE accuracy and the MNRL recipe are not reported.

## Contact
Meerab Fatima (first author); corresponding author: Dr Rania Shibl.

## Citation
See `CITATION.cff`.

## Ethics
No human participants. No formal ethics approval was sought; only public data was used. A research benchmark, not a hiring tool. See `DATA_STATEMENT.md` and `NOTICE.md`.

AI use: an LLM (Claude Sonnet 5.5) served as rater in the label audit and checks, and Claude (Anthropic) was used for code correction and manuscript editing; this is disclosed in the paper.
