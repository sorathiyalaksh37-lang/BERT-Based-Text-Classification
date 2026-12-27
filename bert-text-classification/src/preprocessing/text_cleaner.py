"""Conservative, reusable text-cleaning pipeline for IMDb movie reviews.

Designed to remove pure formatting noise (HTML tags, HTML entities, legacy
Windows-1252 control bytes, and redundant whitespace) while preserving all
sentiment-bearing linguistic cues: contractions, negations, punctuation,
word-internal hyphens, casing, stopwords, numbers, and full word forms.

No stemming, lemmatization, stopword removal, lowercasing, or BERT
tokenization is performed in this module.
"""

from __future__ import annotations

import html
import re
from typing import Optional

import pandas as pd

# Conservative HTML tag pattern: matches tags like <br />, <br>, <i>, </a>,
# <p class="x"> without touching expressive text like "<3" or "score < 5".
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]*)?/?>")

# Inline closing tags immediately followed by punctuation should not insert a space
# (e.g., "<a>film</a>." -> "film." instead of "film .").
_INLINE_CLOSE_BEFORE_PUNCT_RE = re.compile(
    r"</(?:a|i|b|em|strong|span|u|font|small|big|mark|sub|sup)>(?=[.,!?;:)])",
    flags=re.IGNORECASE,
)

# Matches runs of whitespace characters (spaces, tabs, CR/LF, form feed, etc.)
_WHITESPACE_RE = re.compile(r"\s+")

# Common IMDb Windows-1252 C1 control-byte artifacts observed in raw reviews
# (e.g., '\x97' em-dash identified during Phase 2 Step 2.7 EDA).
_ENCODING_ARTIFACT_MAP: dict[int, str] = {
    0x85: "...",  # horizontal ellipsis
    0x91: "'",    # left single quotation mark
    0x92: "'",    # right single quotation mark / apostrophe
    0x93: '"',    # left double quotation mark
    0x94: '"',    # right double quotation mark
    0x96: "-",    # en-dash
    0x97: "-",    # em-dash
    0xA0: " ",    # non-breaking space
}

# Remaining C0/C1 control characters (excluding \t, \n, \r which whitespace handles)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")


def decode_html_entities(text: str) -> str:
    """Decode HTML character entities such as ``&amp;``, ``&quot;``, and ``&#39;``.

    Args:
        text: Input string.

    Returns:
        String with HTML entities unescaped.
    """
    return html.unescape(text)


def remove_html_tags(text: str) -> str:
    """Replace HTML formatting tags (e.g., ``<br />``, ``<br>``, ``<i>``) with spaces.

    Replacing with a space prevents adjacent words separated by ``<br /><br />``
    from merging together. Non-tag angle brackets like ``<3`` or ``a < b`` are
    preserved.

    Args:
        text: Input string.

    Returns:
        String with HTML tags replaced by single spaces.
    """
    text = _INLINE_CLOSE_BEFORE_PUNCT_RE.sub("", text)
    return _HTML_TAG_RE.sub(" ", text)


def normalize_encoding_artifacts(text: str) -> str:
    """Fix common legacy Windows-1252 artifacts while keeping valid non-ASCII text.

    Maps known C1 bytes observed in IMDb reviews (such as ``\\x97``) to clean
    equivalents and strips remaining non-printable control characters. Valid
    accented Unicode characters (e.g., ``café``, ``Amélie``) are preserved.

    Args:
        text: Input string.

    Returns:
        String with known encoding artifacts normalized.
    """
    cleaned = text.translate(_ENCODING_ARTIFACT_MAP)
    return _CONTROL_CHARS_RE.sub("", cleaned)


def normalize_whitespace(text: str) -> str:
    """Collapse consecutive spaces, tabs, and newlines, and trim leading/trailing space.

    Args:
        text: Input string.

    Returns:
        String with normalized single-space separation and trimmed ends.
    """
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text(text: Optional[str]) -> str:
    """Apply the full conservative text-cleaning pipeline to a review string.

    Pipeline order:
        1. Handle ``None`` input by returning ``""``.
        2. Decode HTML entities (``&amp;``, ``&quot;``, ``&#39;``, etc.).
        3. Remove HTML formatting tags (replacing with spaces).
        4. Normalize legacy encoding artifacts while keeping valid Unicode.
        5. Normalize whitespace and trim leading/trailing spaces.

    Preserves contractions, negations, punctuation, word-internal hyphens,
    casing, stopwords, meaningful numbers, repeated letters, and full words.

    Args:
        text: Raw review string or ``None``.

    Returns:
        Conservatively cleaned review string.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"Expected str or None, got {type(text).__name__}")

    cleaned = decode_html_entities(text)
    cleaned = remove_html_tags(cleaned)
    cleaned = normalize_encoding_artifacts(cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned


def clean_dataframe(df: pd.DataFrame, text_col: str = "review") -> pd.DataFrame:
    """Return a copy of ``df`` with ``clean_text()`` applied to ``text_col``.

    Preserves row ordering, labels, metadata columns, and leaves the input
    DataFrame completely unmodified.
    """
    if text_col not in df.columns:
        raise ValueError(f"Missing required text column: {text_col!r}")
    out = df.copy()
    out[text_col] = out[text_col].map(clean_text)
    return out
