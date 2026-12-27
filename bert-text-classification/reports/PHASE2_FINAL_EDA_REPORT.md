# Phase 2 – Final EDA Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** **COMPLETE – Ready for Review Before Phase 3 (Text Preprocessing)**

This report consolidates verified findings from Steps 2.1 through 2.7 of Exploratory Data Analysis. Individual step reports remain intact:
- [PHASE2_STEP2.1_DATA_LOADING_REPORT.md](PHASE2_STEP2.1_DATA_LOADING_REPORT.md)
- [PHASE2_STEP2.2_DATASET_OVERVIEW_REPORT.md](PHASE2_STEP2.2_DATASET_OVERVIEW_REPORT.md)
- [PHASE2_STEP2.3_SENTIMENT_DISTRIBUTION_REPORT.md](PHASE2_STEP2.3_SENTIMENT_DISTRIBUTION_REPORT.md)
- [PHASE2_STEP2.4_TEXT_LENGTH_ANALYSIS_REPORT.md](PHASE2_STEP2.4_TEXT_LENGTH_ANALYSIS_REPORT.md)
- [PHASE2_STEP2.5_WORD_FREQUENCY_ANALYSIS_REPORT.md](PHASE2_STEP2.5_WORD_FREQUENCY_ANALYSIS_REPORT.md)
- [PHASE2_STEP2.6_DUPLICATE_AND_LEAKAGE_ANALYSIS_REPORT.md](PHASE2_STEP2.6_DUPLICATE_AND_LEAKAGE_ANALYSIS_REPORT.md)
- [PHASE2_STEP2.7_TEXT_QUALITY_ANALYSIS_REPORT.md](PHASE2_STEP2.7_TEXT_QUALITY_ANALYSIS_REPORT.md)

---

## 1. Dataset Summary

- **Dataset:** Official IMDb Large Movie Review Dataset v1.0 (`aclImdb_v1`, Stanford AI Lab)
- **Local Paths:** Extracted at `data/raw/aclImdb/`; original archive unmodified at `data/aclImdb_v1.tar` (`298,168,320` bytes)
- **Labeled Splits Loaded:**
  - `train_df`: **`25,000` rows × `3` columns** (`40.26 MB` deep memory) — `12,500` Positive (`1`), `12,500` Negative (`0`)
  - `test_df`: **`25,000` rows × `3` columns** (`39.26 MB` deep memory) — `12,500` Positive (`1`), `12,500` Negative (`0`)
- **Schema:** `review` (`object`), `sentiment` (`int64`), `file_path` (`object`)
- **Data Integrity:** `0` missing values, `0` empty reviews, `0` whitespace-only reviews, `0` UTF-8 decode errors across all `50,000` labeled reviews.
- **Excluded Split:** `train/unsup/` (`50,000` unlabeled reviews) excluded from supervised loading.

## 2. Sentiment Distribution

| Split | Negative (`0`) | Positive (`1`) | Total | Negative (%) | Positive (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Train** | `12,500` | `12,500` | `25,000` | `50.00%` | `50.00%` |
| **Test** | `12,500` | `12,500` | `25,000` | `50.00%` | `50.00%` |

- The dataset is **perfectly balanced** with **no label-distribution shift** between train and test.
- **Class weights are not required.**
- While accuracy is informative on a balanced binary dataset, Precision, Recall, F1-score, ROC-AUC, and confusion matrices should still be reported to inspect error asymmetry.

## 3. Review Length Analysis

| Split | Min (words) | Max (words) | Mean | Median | Std | P75 | P90 | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | `10` | `2,470` | `233.79` | `174.0` | `173.73` | `284.0` | `458.0` | `598.00` |
| **Test** | `4` | `2,278` | `228.53` | `172.0` | `168.88` | `277.0` | `444.0` | `582.05` |

### Word-Count Thresholds

| Threshold (words) | Train Count (%) | Test Count (%) |
| --- | ---: | ---: |
| `> 128` | `18,461` (`73.84%`) | `18,265` (`73.06%`) |
| `> 256` | `7,292` (`29.17%`) | `6,997` (`27.99%`) |
| `> 512` | `1,903` (`7.61%`) | `1,791` (`7.16%`) |
| `> 1,024` | `27` (`0.11%`) | `11` (`0.04%`) |

- **Sentiment-wise comparison:** Closely overlapping — Train medians are identical (`174.0` vs. `174.0` words); Test medians are `170.0` (pos) vs. `173.5` (neg). The longest reviews in both splits are predominantly positive (`max 2,470` train, `2,278` test).
- **Important Tokenization Caveat:** Whitespace-separated **word counts are NOT BERT WordPiece token counts**. We do **not** yet know the exact percentage of reviews exceeding `256` or `512` BERT tokens; that must be measured directly with the `bert-base-uncased` tokenizer during Phase 3/4.

## 4. Word Frequency Analysis

*(Computed on temporary lowercase, stopword-removed, HTML-stripped copies only; raw text untouched.)*
- **Positive-leaning unigrams (`pos - neg`):** `great` (`+3,777`), `best` (`+2,224`), `love` (`+2,150`), `life` (`+1,774`), `film` (`+1,720`), `story` (`+1,570`), `excellent` (`+1,295`), `wonderful` (`+1,086`).
- **Negative-leaning unigrams (`pos - neg`):** `movie` (`-5,891`), `bad` (`-5,494`), `just` (`-3,466`), `worst` (`-2,228`), `like` (`-2,201`), `don` (`-1,878`), `plot` (`-1,721`), `acting` (`-1,618`), `awful` (`-1,389`), `waste` (`-1,260`), `boring` (`-1,146`).
- **Positive-leaning bigrams:** `great movie` (`+230`), `great film` (`+218`), `highly recommend` (`+201`), `highly recommended` (`+197`), `great job` (`+173`).
- **Negative-leaning bigrams:** `waste time` (`-718`), `looks like` (`-428`), `bad movie` (`-383`), `bad acting` (`-325`), `low budget` (`-310`).
- **Why raw frequency alone is insufficient:** Domain terms (`movie`, `film`, `like`, `good`, `time`) dominate both classes, and `good movie` appears almost equally (`384` pos vs. `374` neg) due to negation (*"not a good movie"*). Context and negation are essential.

## 5. Duplicate and Data Leakage Analysis

*(No duplicates or overlapping reviews were removed.)*

| Scope | Total | Unique | Extra Duplicates | Label Conflicts |
| --- | ---: | ---: | ---: | ---: |
| **Train** | `25,000` | `24,904` | `96` (`68` neg, `28` pos) | `0` |
| **Test** | `25,000` | `24,801` | `199` (`139` neg, `60` pos) | `0` |
| **Train ↔ Test Overlap** | — | **`123`** (`95` neg, `28` pos) | `123` (`0.49%` of each split) | `0` |
| **Combined 50k** | `50,000` | **`49,582`** | **`418`** (`96 + 199 + 123`) | **`0`** |

- Exact duplicate accounting reconciles cleanly with Phase 1 Step 1.4 and Phase 2 Step 2.1.
- Train–test overlap creates a modest but real leakage risk; evaluation should report both the official `25,000`-row test benchmark and an overlap-free deduplicated test score.

## 6. Text Quality and Noise Analysis

| Pattern | Train Count (%) | Test Count (%) |
| --- | ---: | ---: |
| `<br />` HTML tag | `14,665` (`58.66%`) | `14,535` (`58.14%`) |
| HTML entities | `7` (`0.03%`) | `4` (`0.02%`) |
| URLs | `95` (`0.38%`) | `100` (`0.40%`) |
| Emails | `23` (`0.092%`) | `25` (`0.100%`) |
| Punctuation (`!?,.;:`) | `24,994` (`99.98%`) | `24,989` (`99.96%`) |
| Apostrophes (`'`) | `22,331` (`89.32%`) | `22,126` (`88.50%`) |
| Hyphens (`-`) | `15,843` (`63.37%`) | `15,606` (`62.42%`) |
| Numbers / Digits | `14,164` (`56.66%`) | `13,841` (`55.36%`) |
| Non-ASCII chars (e.g., `'\x97'`) | `2,347` (`9.39%`) | `2,313` (`9.25%`) |
| Missing space after `.!?` | `4,994` (`19.98%`) | `5,080` (`20.32%`) |
| Repeated letters (`3+` same) | `727` (`2.91%`) | `810` (`3.24%`) |
| `don't` contraction | `6,276` (`25.10%`) | `6,251` (`25.00%`) |
| Empty / whitespace-only | `0` (`0.00%`) | `0` (`0.00%`) |
| Very short (`<15` words) | `6` (`0.02%`) | `7` (`0.03%`) |
| Very long (`>1,000` words) | `51` (`0.20%`) | `31` (`0.12%`) |
| HTML-heavy (`>10%` chars) | `180` (`0.72%`) | `190` (`0.76%`) |

## 7. Preprocessing Recommendations (For Phase 3)

| Text Pattern | Recommended Handling | Reason |
| --- | --- | --- |
| HTML tags (`<br />`, etc.) | Replace with a single space | Pure markup noise present in >58% of reviews |
| HTML entities (`&amp;`, etc.) | Decode via `html.unescape()` | Rare (`<0.05%`), safe normalization |
| Extra whitespace / `\n` / `\t` | Collapse consecutive whitespace | Clean formatting without losing content |
| Contractions (`don't`, `isn't`) | **Preserve** | Carry critical negation polarity |
| Punctuation (`!`, `?`, `...`, `'`) | **Preserve** (light handling for ML baselines only if tested) | Carries emphasis, emotion, and sentence boundaries |
| Negations (`not`, `no`, `never`) | **Preserve** | Essential for reversing sentiment |
| URLs and emails | Optional placeholder/removal tested in Phase 3 | Very rare (`<0.5%`), minimal sentiment signal |
| Non-ASCII characters (e.g., `'\x97'`) | Normalize encoding artifacts safely | Cleans legacy bytes (~9.3% of reviews) without losing valid text |
| Repeated characters (`soooo`) | **Preserve** or test cautiously | Often signals emotional intensity |
| Stopword removal & stemming | **Do NOT use for BERT** (optional ablation for TF-IDF only) | Destroys grammatical context and negation cues |
| BERT-specific tokenization | Use `bert-base-uncased` WordPiece tokenizer | Aligns inputs with pretrained model vocabulary & measures true token lengths |

## 8. Risks and Limitations

1. **Train–test exact overlap (`123` texts, `0.49%`):** Potential minor metric inflation on raw test evaluation.
2. **Within-split duplicates (`96` train / `199` test):** Must deduplicate train *before* train/validation splitting.
3. **Long-review truncation:** `29.17%` of train and `27.99%` of test reviews exceed `256` words; actual WordPiece truncation rates are not yet measured.
4. **Word count vs. token count gap:** Whitespace word counts underestimate WordPiece subword lengths.
5. **Noise & encoding artifacts:** `<br />` tags (`~58.4%`) and legacy non-ASCII bytes (`~9.3%`) require light, targeted cleaning.
6. **Frequency-based limits:** Unigram/bigram frequencies cannot capture sarcasm, negation scope, or long-range discourse.

## 9. Recommendations for Next Phase (Phase 3 – Text Preprocessing)

- Implement modular, **non-destructive** cleaning functions in `src/` (raw data stays untouched).
- Clean HTML `<br />` tags, rare entities, excess whitespace, and legacy encoding artifacts while preserving contractions, punctuation, and negations for BERT.
- Prepare a separate configurable pipeline for traditional TF-IDF baselines vs. lightly cleaned inputs for BERT.
- Deduplicate within `train_df` **prior** to stratified train/validation splitting (`90/10`), and retain metadata to evaluate both official and overlap-free test sets.
- Measure actual `bert-base-uncased` WordPiece token length distributions before finalizing `max_seq_length` (`256` vs. `512`).

## 10. Final EDA Conclusion

Phase 2 Exploratory Data Analysis is **complete**. The IMDb dataset is balanced (`50/50`), clean in UTF-8 encoding (`0` missing/empty/corrupt records), and well-understood across class distributions, lengths, vocabulary, duplicates, and text artifacts. With `418` exact duplicates (`123` train–test overlaps) and `<br />` markup (`~58.4%`) clearly documented, the project is ready for **Phase 3: Text Preprocessing** upon approval.
