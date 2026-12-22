# Extended study: a second pipeline on public benchmarks

A separate end-to-end pipeline (Kaggle, 2 x T4) that re-asks the audit question on public ranking benchmarks and adds a security and robustness test. It does not use the Kaggle resume set, and **no resume or job texts are stored here**.

| Item | Where |
|---|---|
| Pipeline code (patched only for GPU memory) | `notebooks/rjm_v2_t4x2_pipeline.ipynb` |
| Executed full run (T4 x2, 3 h 20 min, 9 of 9 stages succeeded) | `notebooks/rjm_v2_t4x2_executed_full_run.ipynb` |
| Result tables (CSV, JSON, LaTeX) | `tables/` |
| Figures (PDF, PNG) | `figures/` |

**Tasks:** candidate-to-job (c2j) and job-to-candidate (j2c) on Djinni; TalentCLEF English and Spanish.
**Systems:** BM25, TF-IDF, a pair-blind keyword classifier, seven zero-shot dense encoders, a fine-tuned bi-encoder (five seeds), cross-encoder rerankers, an LLM judge and an LLM matcher.
**Security tests:** keyword stuffing, prompt injection, homoglyphs, a sanitizer, an injection detector, and a name-swap fairness test.

Ratings by the LLM judge are LLM ratings, not human ratings. TalentCLEF English has only ten queries and several systems are near the ceiling. The input data are public (Djinni, TalentCLEF) and are not redistributed here; see their licences.
