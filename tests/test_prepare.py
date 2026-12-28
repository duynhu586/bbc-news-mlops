"""Unit tests for configurable text preprocessing."""

from __future__ import annotations

from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from omegaconf import OmegaConf

from src.prepare import (
    build_stopword_set,
    clean_document,
    ensure_nltk_resources,
    get_lemmatizer_if_available,
)


def _prep_cfg(method: str) -> OmegaConf:
    return OmegaConf.create(
        {
            "method": method,
            "lowercase": True,
            "remove_non_alpha": True,
            "remove_urls": True,
            "min_token_length": 2,
            "keep_negation_stopwords": True,
            "extra_kept_stopwords": ["not", "no"],
        }
    )


def test_clean_document_lemmatize_and_url_removal() -> None:
    ensure_nltk_resources("lemmatize")
    cfg = _prep_cfg("lemmatize")
    stop_words = build_stopword_set(True, ["not", "no"])
    tok = RegexpTokenizer(r"\w+")
    lem = get_lemmatizer_if_available()
    stem = SnowballStemmer("english") if lem is None else None

    sample = "Breaking NEWS! Visit http://example.com — markets are not crashing 123."
    cleaned = clean_document(sample, cfg, stop_words, tok, lemmatizer=lem, stemmer=stem)
    assert "http" not in cleaned
    assert "123" not in cleaned
    assert "not" in cleaned
    assert "market" in cleaned


def test_clean_document_stem() -> None:
    ensure_nltk_resources("stem")
    cfg = _prep_cfg("stem")
    stop_words = build_stopword_set(True, ["not"])
    tok = RegexpTokenizer(r"\w+")
    stemmer = SnowballStemmer("english")

    sample = "Politicians campaigning aggressively in elections"
    cleaned = clean_document(sample, cfg, stop_words, tok, stemmer=stemmer)
    assert "politician" in cleaned
    assert "campaign" in cleaned


def test_unquoted_yaml_no_is_still_kept() -> None:
    """A bare `no` is parsed as False by OmegaConf but must stay out of the stopword set."""
    kept = OmegaConf.create("words:\n- no\n- not\n").words
    stop_words = build_stopword_set(True, list(kept))
    assert "no" not in stop_words
    assert "not" not in stop_words
