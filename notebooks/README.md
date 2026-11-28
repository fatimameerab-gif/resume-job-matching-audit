# Notebooks

All notebooks are shipped with outputs cleared. Run order = file number. Kaggle notebooks need a T4 GPU and the dataset attached (see `kaggle_setup.py` in the code folders).

## Final notebooks (these produce the numbers in the resubmitted paper)
| File | What it runs |
|---|---|
| 01_RQ1_run_all_stages_kaggle | Main RQ1/RQ2 pipeline: lexical baselines, six encoders, fine-tuning, decomposition, paraphrase test |
| 02_SPLADE_and_cross_encoder_kaggle | SPLADE and cross-encoder comparison |
| 03_MNRL_fine_tuning_kaggle | MNRL fine-tuning recipe, Design A (5 seeds) and Design B (20 splits) |
| 04_Djinni_benchmark_kaggle | Second dataset (Djinni, MIT) |
| 05_human_labels_and_TalentCLEF_kaggle | Independent human labels, TalentCLEF |
| 06_scalability_1k_to_100k_kaggle | Scalability 1k to 100k |
| 07_SPLADE_100k_sparse_index_kaggle | SPLADE sparse index at 100k |

## archive_earlier_runs/
Notebooks from earlier iterations (first-submission and intermediate runs). Kept for transparency and reproducibility of earlier results; the final paper numbers come from 01-07 above. Some depend on zip files/scripts from those earlier code versions.
