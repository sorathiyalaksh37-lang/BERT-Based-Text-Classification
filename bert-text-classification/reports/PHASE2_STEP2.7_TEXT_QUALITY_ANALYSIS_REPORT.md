# Phase 2 – Step 2.7: Text Quality, Noise and Unusual Pattern Analysis Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (All 107 cells executed cleanly; 4 new charts / 24 total inline PNGs; 0 errors)

## 1. Files Modified / Created

| Action | Path | Purpose |
| --- | --- | --- |
| Modified | `notebooks/01_data_exploration.ipynb` | Appended Step 2.7 sections & 4 charts (107 cells total; Steps 2.1–2.6 preserved) |
| Created | `reports/PHASE2_STEP2.7_TEXT_QUALITY_ANALYSIS_REPORT.md` | This report |

No original IMDb review text, Phase 1 files, or configuration files were modified.

## 2. HTML Artifact Findings

| Split | `<br />` Tag | Any HTML Tag | HTML Entity | `&amp;` | `&quot;` | `&#39;`/`&apos;` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | `14,665` (`58.66%`) | `14,667` (`58.67%`) | `7` (`0.03%`) | `0` | `0` | `0` |
| **Test** | `14,535` (`58.14%`) | `14,535` (`58.14%`) | `4` (`0.02%`) | `0` | `0` | `0` |

Over **58%** of all IMDb reviews contain `<br />` tags, making HTML break-tag removal the highest-impact safe cleaning step.

## 3. URL & Email Findings

| Split | URLs | URLs (%) | Emails | Emails (%) |
| --- | ---: | ---: | ---: | ---: |
| **Train** | `95` | `0.38%` | `23` | `0.092%` |
| **Test** | `100` | `0.40%` | `25` | `0.100%` |

Both URLs and email addresses are rare (`< 0.5%` of reviews).

## 4. Special-Character Findings

| Pattern | Train Count | Train (%) | Test Count | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| Punctuation (`!?,.;:`) | `24,994` | `99.98%` | `24,989` | `99.96%` |
| Apostrophes (`'`) | `22,331` | `89.32%` | `22,126` | `88.50%` |
| Hyphens (`-`) | `15,843` | `63.37%` | `15,606` | `62.42%` |
| Numbers / Digits | `14,164` | `56.66%` | `13,841` | `55.36%` |
| Ellipsis (`...`) | `5,592` | `22.37%` | `5,667` | `22.67%` |
| Symbols (`@#$%^&*_+=~\``) | `4,196` | `16.78%` | `4,106` | `16.42%` |
| Non-ASCII chars | `2,347` | `9.39%` | `2,313` | `9.25%` |
| Repeated `!` (`!!+`) | `1,575` | `6.30%` | `1,726` | `6.90%` |
| Repeated `?` (`??+`) | `508` | `2.03%` | `560` | `2.24%` |

Sample non-ASCII character observed: `'\x97'` (legacy Windows-1252 em-dash encoding artifact).

## 5. Contractions & Spacing Findings

| Contraction | Train Reviews | Train (%) | Test Reviews | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| `don't` | `6,276` | `25.10%` | `6,251` | `25.00%` |
| `didn't` | `3,436` | `13.74%` | `3,472` | `13.89%` |
| `I've` | `2,757` | `11.03%` | `2,700` | `10.80%` |
| `isn't` | `2,588` | `10.35%` | `2,564` | `10.26%` |
| `wasn't` | `1,927` | `7.71%` | `1,854` | `7.42%` |
| `wouldn't` | `976` | `3.90%` | `957` | `3.83%` |

| Spacing / Repetition Pattern | Train Count | Train (%) | Test Count | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| Missing space after `.!?` | `4,994` | `19.98%` | `5,080` | `20.32%` |
| Repeated letters (`3+` same) | `727` | `2.91%` | `810` | `3.24%` |
| Newline (`\n`) or tab (`\t`) | `12` | `0.05%` | `15` | `0.06%` |
| Multiple consecutive spaces | `0` | `0.00%` | `0` | `0.00%` |

## 6. Empty & Unusual Review Findings

| Split | Empty | Whitespace-Only | Very Short (`<15` words) | Very Long (`>1000` words) | HTML-Heavy (`>10%` chars) | Symbol-Heavy (`>30%` non-alpha) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Train** | `0` | `0` | `6` | `51` | `180` | `4` |
| **Test** | `0` | `0` | `7` | `31` | `190` | `0` |

## 7. Preprocessing Recommendations (For Later Phases Only)

- **Safe to clean:** Replace `<br />` tags with spaces, decode rare HTML entities, collapse extra whitespace after tag removal, and normalize rare `\n`/`\t` control characters.
- **Handle carefully / preserve (especially for BERT):** Preserve contractions (`don't`, `didn't`, `isn't`, `wasn't`, `wouldn't`), exclamation/question emphasis, stopwords (especially negations like *not*, *no*, *never*), and full word forms (no stemming).
- **Traditional ML vs. BERT:** Classical TF-IDF pipelines may test light punctuation/URL normalization and bigrams; BERT should receive lightly cleaned, natural English sentences.

## 8. Notebook Execution Status & Warnings

- **Executed via:** `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/01_data_exploration.ipynb`
- **Total cells:** `107` | **Step 2.7 charts:** **`4`** (`24` total inline PNGs) | **Errors:** **`0`**
- **Notebook size:** `1,674,772` bytes
- **Original DataFrames:** Verified unchanged at `(25,000, 3)`.
- **Minor non-blocking warnings:**
  - Pandas `UserWarning` in Cell 100 (`str.contains` regex has a capture group for repeated letters).
  - Matplotlib `UserWarning` in Cell 104 (literal tab glyph in Chart 4 y-axis label missing from Arial).
