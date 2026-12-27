"""Unit tests for the conservative IMDb text-cleaning pipeline."""

import pandas as pd
import pytest

from src.preprocessing.text_cleaner import (
    clean_dataframe,
    clean_text,
    decode_html_entities,
    normalize_encoding_artifacts,
    normalize_whitespace,
    remove_html_tags,
)


class TestHtmlHandling:
    def test_remove_br_tags(self) -> None:
        raw = "Great opening.<br /><br />Terrible ending.<br>Still watchable."
        assert clean_text(raw) == "Great opening. Terrible ending. Still watchable."

    def test_remove_formatting_and_anchor_tags(self) -> None:
        raw = "A <i>brilliant</i> and <b>moving</b> <a href='http://x'>film</a>."
        assert clean_text(raw) == "A brilliant and moving film."

    def test_inline_closing_tag_before_punctuation_no_extra_space(self) -> None:
        assert clean_text("Watch <b>this</b>! Not <i>boring</i>, ever.") == "Watch this! Not boring, ever."

    def test_decode_html_entities(self) -> None:
        raw = "Tom &amp; Jerry: &quot;It&#39;s a classic&quot; &apos;90s hit."
        assert clean_text(raw) == "Tom & Jerry: \"It's a classic\" '90s hit."

    def test_entity_encoded_html_tags_removed(self) -> None:
        raw = "First line&lt;br /&gt;Second line"
        assert clean_text(raw) == "First line Second line"

    def test_preserves_non_tag_angle_brackets(self) -> None:
        assert clean_text("Loved it <3 and rating < 5 is unfair.") == "Loved it <3 and rating < 5 is unfair."

    def test_remove_html_tags_helper(self) -> None:
        assert remove_html_tags("a<br/>b") == "a b"

    def test_decode_html_entities_helper(self) -> None:
        assert decode_html_entities("A &amp; B &#39;C&#39;") == "A & B 'C'"


class TestWhitespaceAndEncoding:
    def test_normalize_spaces_tabs_newlines(self) -> None:
        raw = "Line one.\t\t  Line two.\r\n\nLine three.   "
        assert clean_text(raw) == "Line one. Line two. Line three."

    def test_trim_leading_and_trailing_whitespace(self) -> None:
        assert clean_text("   Amazing movie!   ") == "Amazing movie!"
        assert normalize_whitespace("\n\t  hi   there \n") == "hi there"

    def test_normalize_windows_1252_artifacts(self) -> None:
        raw = "Brilliant\x97really\x85don\x92t miss \x93this\x94 film\xa0today!"
        assert normalize_encoding_artifacts(raw) == "Brilliant-really...don't miss \"this\" film today!"
        assert clean_text(raw) == "Brilliant-really...don't miss \"this\" film today!"

    def test_preserves_valid_unicode_characters(self) -> None:
        raw = "Amélie is a charming café drama."
        assert clean_text(raw) == raw


class TestSentimentPreservation:
    def test_preserves_contractions(self) -> None:
        raw = "I don't think it didn't work; it isn't bad, and I've seen worse."
        assert clean_text(raw) == raw

    def test_preserves_negations(self) -> None:
        raw = "This is not good. I would never recommend it—no way."
        assert clean_text(raw) == raw

    def test_preserves_punctuation_and_emphasis(self) -> None:
        raw = "WOW!!! Really? Yes, it's awesome... 10/10!"
        assert clean_text(raw) == raw

    def test_preserves_hyphens_and_casing_and_repeated_letters(self) -> None:
        raw = "A well-written sci-fi classic that was soooo good in 1999!"
        assert clean_text(raw) == raw


class TestEdgeCasesAndIdempotency:
    def test_empty_and_whitespace_only(self) -> None:
        assert clean_text("") == ""
        assert clean_text("   \t\n  ") == ""

    def test_none_input(self) -> None:
        assert clean_text(None) == ""

    def test_invalid_type_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            clean_text(123)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "sample",
        [
            "Great film!<br /><br />I don't regret watching it.",
            "  Tom &amp; Jerry:\t&#39;not bad!&#39;\n  ",
            "Amélie\x97a well-written, never boring café story!",
            "First&lt;br /&gt;Second   Third",
            "",
            None,
        ],
    )
    def test_idempotency(self, sample: str | None) -> None:
        once = clean_text(sample)
        twice = clean_text(once)
        assert twice == once


class TestCleanDataFrame:
    def test_cleans_column_without_mutating_input(self) -> None:
        df = pd.DataFrame(
            {
                "review": ["Great!<br /><br />Loved it.", "Tom &amp; Jerry"],
                "sentiment": [1, 0],
                "file_path": ["a.txt", "b.txt"],
            }
        )
        snapshot = df.copy(deep=True)
        cleaned = clean_dataframe(df)

        assert list(cleaned["review"]) == ["Great! Loved it.", "Tom & Jerry"]
        assert list(cleaned["sentiment"]) == [1, 0]
        assert list(cleaned["file_path"]) == ["a.txt", "b.txt"]
        pd.testing.assert_frame_equal(df, snapshot)

    def test_missing_column_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Missing required text column"):
            clean_dataframe(pd.DataFrame({"text": ["hello"]}))
