# AI-rated checks (`results/ai_labels/`)

All ratings in this folder were produced by a large language model, not by people. No human participants or human raters took part in this study.

- Judge: Claude Sonnet 5.5 (`claude-sonnet-5-5`), one blind pass per item. Paraphrase checks (not in this folder) were judged by `claude-opus-5-5`.
- The judge saw the resume text (first 1,500 characters), the job text (first 1,500 characters) and the rubric below. It did not see the weak label, the category names, the data split, or any model output.
- Rubric for fit (0-2): 0 = not a fit, 1 = partial fit, 2 = clear fit. "AI fit" = score >= 1.

| File | Content |
|---|---|
| `item_scores_ai.csv` | 222 resume-job pairs (random negatives): `ai_score` (0-2), `ai_fit_binary` (score >= 1), weak `label`, ids and categories |
| `same_category_ai_scores.csv` | 161 same-category resume-job pairs rated on the same scale, with a one-line reason |
| `lexicon_items_ai.csv` | 131 abbreviation/expansion substitutions: was the meaning preserved? (`in_main_lexicon` marks the 109 items of the main lexicon) |
| `category_mapping_check_ai.csv` | 150 jobs: is the assigned category field correct (`Yes` / `No` / `Unsure`)? |

The resume texts that were shown to the judge are not part of this repository (they contain third-party personal data); use `restore_texts.py` to rebuild them from the original Kaggle file. Ratings of one model in one pass may share that model's biases and should be read as a check, not as ground truth.
