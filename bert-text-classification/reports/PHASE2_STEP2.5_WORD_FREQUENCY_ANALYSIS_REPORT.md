# Phase 2 – Step 2.5: Word Frequency Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All 79 cells executed cleanly; 6 new visuals / 17 total inline PNGs; 0 errors)

## 1. Files Modified / Created

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `notebooks/01_data_exploration.ipynb` | Appended Step 2.5 sections, tables, 4 bar charts, and 2 word clouds (79 cells total) |
| Created | `reports/PHASE2_STEP2.5_WORD_FREQUENCY_ANALYSIS_REPORT.md` | This report |

- **Package note:** Installed `wordcloud==1.9.6` (`>=1.9.3,<2.0.0`) into `.venv` to generate word clouds; `pip check` reported `No broken requirements found.`
- No original IMDb files, Phase 1 files, or configuration files were modified.

## 2. Temporary Text Preparation (Analysis Only)

Applied solely to temporary copies (`pos_temp_texts`, `neg_temp_texts`) without modifying `train_df` or `test_df`:
- Lowercased text and replaced HTML `<br />` break tags with spaces (for counting only).
- Stripped non-alphabetic characters and kept tokens with length ≥ 2.
- Removed scikit-learn's `ENGLISH_STOP_WORDS` (`318` words).
- No stemming, no lemmatization, no permanent preprocessing.

## 3. Top 10 Unigrams (Training Split)

| Rank | Positive Unigram | Count | Negative Unigram | Count |
| --- | --- | ---: | --- | ---: |
| 1 | `film` | 20,941 | `movie` | 24,969 |
| 2 | `movie` | 19,078 | `film` | 19,221 |
| 3 | `like` | 9,040 | `like` | 11,241 |
| 4 | `good` | 7,724 | `just` | 10,620 |
| 5 | `just` | 7,154 | `good` | 7,423 |
| 6 | `story` | 6,780 | `bad` | 7,401 |
| 7 | `time` | 6,516 | `really` | 6,263 |
| 8 | `great` | 6,419 | `time` | 6,211 |
| 9 | `really` | 5,476 | `don` | 5,363 |
| 10 | `people` | 4,480 | `story` | 5,210 |

*(Full Top 20 tables and horizontal bar charts are saved inline in `notebooks/01_data_exploration.ipynb`.)*

## 4. Top 10 Bigrams (`CountVectorizer(ngram_range=(2, 2))`)

| Rank | Positive Bigram | Count | Negative Bigram | Count |
| --- | --- | ---: | --- | ---: |
| 1 | `ve seen` | 942 | `ve seen` | 1,179 |
| 2 | `new york` | 485 | `waste time` | 759 |
| 3 | `don know` | 458 | `special effects` | 687 |
| 4 | `special effects` | 428 | `looks like` | 641 |
| 5 | `good movie` | 384 | `don know` | 624 |
| 6 | `real life` | 383 | `low budget` | 596 |
| 7 | `years ago` | 380 | `movie just` | 540 |
| 8 | `year old` | 371 | `year old` | 507 |
| 9 | `great movie` | 345 | `bad movie` | 457 |
| 10 | `sci fi` | 336 | `look like` | 444 |

*(Full Top 20 tables and horizontal bar charts are saved inline in the notebook.)*

## 5. Word Cloud Observations

- Both Positive (`Blues` colormap) and Negative (`Reds` colormap) word clouds were rendered with identical dimensions (`900x450`), `max_words=150`, `collocations=False`, and `random_state=SEED`.
- High-frequency domain words (`film`, `movie`, `like`, `good`, `story`) dominate **both** word clouds visually; word clouds are exploratory frequency summaries only and are **not** evidence of predictive sentiment importance by themselves.

## 6. Sentiment Vocabulary Comparisons (Count Difference)

- **Positive-leaning unigrams (`pos - neg`):** `great` (`+3,777`), `best` (`+2,224`), `love` (`+2,150`), `life` (`+1,774`), `film` (`+1,720`), `story` (`+1,570`), `excellent` (`+1,295`), `wonderful` (`+1,086`).
- **Negative-leaning unigrams (`pos - neg`):** `movie` (`-5,891`), `bad` (`-5,494`), `just` (`-3,466`), `worst` (`-2,228`), `like` (`-2,201`), `don` (`-1,878`), `plot` (`-1,721`), `acting` (`-1,618`), `awful` (`-1,389`), `waste` (`-1,260`), `boring` (`-1,146`).
- **Positive-leaning bigrams:** `great movie` (`+230`), `great film` (`+218`), `highly recommend` (`+201`), `highly recommended` (`+197`), `great job` (`+173`), `love movie` (`+157`).
- **Negative-leaning bigrams:** `waste time` (`-718`), `looks like` (`-428`), `bad movie` (`-383`), `bad acting` (`-325`), `low budget` (`-310`), `really bad` (`-303`).
- **Domain-generic overlap:** Words such as `movie`, `film`, `like`, `good`, and `time` appear heavily in both classes. Notably, `good movie` appears almost equally (`384` pos vs. `374` neg), illustrating why raw frequency counts without negation/context (e.g., *"not a good movie"*) do not equate to predictive importance.

## 7. Notebook Execution Status & Integrity

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_data_exploration.ipynb`
- **Total cells:** `79`
- **Step 2.5 inline PNG visuals:** **`6`** (`4` horizontal bar charts + `2` word clouds; `17` total PNGs in notebook)
- **Total errors:** **`0`**
- **Notebook size:** `1,365,864` bytes
- **Original DataFrames:** Verified via assertion that `train_df` and `test_df` remain unchanged at `(25,000, 3)`.

## 8. Warnings or Discrepancies

- **No errors.**
- **Contraction fragments note:** Stripping apostrophes in the temporary regex split contractions like `don't` → `don` and `I've` → `ve`, causing `don`, `ve seen`, `don know`, and `don think` to appear in frequency tables. This is purely an artifact of the exploratory counting regex and does **not** affect the raw dataset.
