# Phase 3 – Step 3.1: Basic Text-Cleaning Pipeline Report

**Project:** BERT-Based Intelligent Text Classification System  
**Date:** 2026-12-27  
**Status:** Completed (`24/24` unit tests passed)

## 1. Files Created / Modified

| Action | Path | Purpose |
| --- | --- | --- |
| Created | `src/preprocessing/__init__.py` | Exposes public text-cleaning functions |
| Created | `src/preprocessing/text_cleaner.py` | Conservative, reusable IMDb text-cleaning module |
| Created | `tests/test_text_cleaner.py` | Unit tests covering cleaning rules, preservation, edge cases, and idempotency |
| Created | `reports/PHASE3_STEP3.1_TEXT_CLEANER_REPORT.md` | This report |

No original IMDb dataset files, Phase 2 notebooks, or Phase 2 reports were modified.

## 2. Implemented Functions (`src/preprocessing/text_cleaner.py`)

| Function | Signature | Behavior |
| --- | --- | --- |
| `decode_html_entities` | `(text: str) -> str` | Unescapes HTML entities (`&amp;`, `&quot;`, `&#39;`, `&apos;`, `&lt;`, etc.) via `html.unescape()` |
| `remove_html_tags` | `(text: str) -> str` | Replaces HTML formatting tags (`<br />`, `<br>`, `<i>`, `<b>`, `<a>`, etc.) with a single space while preserving non-tag angle brackets like `<3` or `score < 5` |
| `normalize_encoding_artifacts` | `(text: str) -> str` | Maps legacy Windows-1252 C1 bytes (`\x85`, `\x91`–`\x94`, `\x96`–`\x97`, `\xa0`) to clean equivalents and removes remaining control chars while keeping valid Unicode (`café`, `Amélie`) |
| `normalize_whitespace` | `(text: str) -> str` | Collapses runs of spaces, tabs, and newlines to a single space and trims leading/trailing whitespace |
| `clean_text` | `(text: Optional[str]) -> str` | Main pipeline: returns `""` for `None`, raises `TypeError` for non-`str`/`None`, then runs decode → remove tags → normalize encoding → normalize whitespace |

## 3. What Is Preserved and Why

- **Contractions (`don't`, `didn't`, `isn't`, `I've`, etc.):** Carry critical negation and grammatical polarity.
- **Negations (`not`, `never`, `no`):** Essential for inverting sentiment meaning.
- **Punctuation (`!`, `?`, `.`, `,`, `'`, `...`, `!!!`):** Conveys emphasis, tone, and sentence boundaries.
- **Word-internal hyphens (`well-written`, `sci-fi`):** Part of compound words and meaningful tokens.
- **Casing, stopwords, numbers, repeated letters, and full word forms:** Preserved intentionally so BERT receives natural English text without losing contextual cues.

Not performed: stopword removal, stemming, lemmatization, lowercasing, punctuation stripping, repeated-letter collapsing, or BERT tokenization.

## 4. Manual Illustrative Examples

| Original Text | Cleaned Text | Expected Behavior |
| --- | --- | --- |
| `Great movie!<br /><br />I loved it.` | `Great movie! I loved it.` | Removes `<br />` tags and preserves punctuation |
| `I don't think it's bad, never boring!` | `I don't think it's bad, never boring!` | Preserves contractions, negation, and punctuation |
| `Tom &amp; Jerry: &quot;It&#39;s a 10/10 hit!&quot;` | `Tom & Jerry: "It's a 10/10 hit!"` | Decodes HTML entities; keeps quotes, apostrophe, numbers |
| `   A well-written\t\tsci-fi\nfilm.   ` | `A well-written sci-fi film.` | Collapses tabs/newlines/spaces; preserves hyphen |
| `Not good\x97really disappointing... WHY??` | `Not good-really disappointing... WHY??` | Normalizes `\x97` artifact; keeps negation and emphasis |
| `Amélie is a charming café story <3` | `Amélie is a charming café story <3` | Preserves valid Unicode and non-tag `<3` |

## 5. Unit-Test Results

- **Command:** `python -m pytest -v` (inside `bert-text-classification/.venv`, `pytest 8.4.2`)
- **Result:** **`24 passed in 2.13s`** (`0` failed, `0` warnings)
- Coverage includes: HTML tag removal, entity decoding, entity-encoded tags, non-tag angle brackets, whitespace/tabs/newlines, Windows-1252 artifacts, Unicode preservation, contractions, negations, punctuation, hyphens, casing, repeated letters, empty/whitespace/None/`TypeError` edge cases, and parameterized idempotency checks.

## 6. Known Limitations & Notes

- **Test invocation note:** Running bare `pytest` without `python -m pytest` raised `ModuleNotFoundError: No module named 'src'` because `src/` is not installed as an editable package yet. `python -m pytest -v` resolves the project root cleanly.
- **Conservative tag replacement:** Replacing inline closing tags right before punctuation (e.g., `<a>film</a>.`) can leave a space before punctuation (`film .`). This is minor and keeps words separated safely after `<br /><br />` tags.
- **Missing spaces after `.!?`:** Intentionally not auto-inserted yet in Step 3.1 to avoid corrupting abbreviations, decimals, or URLs; can be evaluated separately if needed.
- **No dataset changes:** Original IMDb files remain completely untouched. No cleaned dataset, deduplication, split, tokenization, or model training was performed.
