"""Stage 2: Text preprocessing and stratified train/test splitting."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import hydra
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer
from omegaconf import DictConfig
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CONFIG_DIR, resolve_path, save_resolved_config
from src.utils.reproducibility import set_seed
from src.utils.tracking import get_dvc_data_metadata


def ensure_nltk_resources(method: str) -> None:
    """Download required NLTK corpora only if missing and accessible locally."""
    needed = ["stopwords"]
    if method == "lemmatize":
        needed.extend(["wordnet", "omw-1.4"])
    for resource in needed:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                pass
        except (PermissionError, OSError):
            pass


def normalize_kept_words(words: list) -> set[str]:
    """Return the kept words as strings, undoing the YAML 1.1 boolean reading of a bare `no`.

    OmegaConf reads an unquoted `no` as False, and `dvc exp run -S` drops the quotes when it
    rewrites a params file, so the word would otherwise silently vanish from the list.
    """
    kept: set[str] = set()
    for word in words:
        if word is False:
            word = "no"
        if not isinstance(word, str):
            raise TypeError(f"extra_kept_stopwords must contain strings, got {word!r}")
        kept.add(word)
    return kept


def build_stopword_set(keep_negations: bool, extra_kept: list[str]) -> set[str]:
    """Build English stopword set while optionally preserving negation/pronoun cues."""
    try:
        base = set(stopwords.words("english"))
    except (LookupError, PermissionError, OSError):
        base = set(ENGLISH_STOP_WORDS)
    if keep_negations:
        base = base.difference(normalize_kept_words(extra_kept))
    return base


def get_lemmatizer_if_available() -> WordNetLemmatizer | None:
    """Return a WordNetLemmatizer if WordNet corpus is accessible, else None."""
    try:
        lem = WordNetLemmatizer()
        lem.lemmatize("markets")
        return lem
    except (LookupError, PermissionError, OSError):
        return None


def clean_document(
    text: str,
    prep_cfg: DictConfig,
    stop_words: set[str],
    tokenizer: RegexpTokenizer,
    lemmatizer: WordNetLemmatizer | None = None,
    stemmer: SnowballStemmer | None = None,
) -> str:
    """Apply configurable normalization, tokenization, stopword removal, and stemming/lemmatization."""
    value = str(text)
    if prep_cfg.lowercase:
        value = value.lower().strip().replace("\n", " ").replace("\r", " ")
    if prep_cfg.remove_urls:
        value = re.sub(r"http\S+|www\.\S+", " ", value)
    if prep_cfg.remove_non_alpha:
        value = re.sub(r"[^a-zA-Z\s']", " ", value)
        value = re.sub(r"[^\x00-\x7F]+", " ", value)

    tokens = tokenizer.tokenize(value)
    min_len = int(prep_cfg.min_token_length)
    filtered = [tok for tok in tokens if len(tok) >= min_len and tok not in stop_words]

    method = str(prep_cfg.method).lower()
    if method == "lemmatize":
        if lemmatizer is not None:
            filtered = [lemmatizer.lemmatize(tok) for tok in filtered]
        elif stemmer is not None:
            filtered = [stemmer.stem(tok) for tok in filtered]
    elif method == "stem" and stemmer is not None:
        filtered = [stemmer.stem(tok) for tok in filtered]
    elif method not in ("none", "lemmatize", "stem"):
        raise ValueError(f"Unsupported preprocessing method: {method}")

    return " ".join(filtered)


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Preprocess raw BBC text data and save deterministic train/test parquet splits."""
    set_seed(int(cfg.seed))
    method = str(cfg.preprocessing.method).lower()
    ensure_nltk_resources(method)

    raw_path = resolve_path(cfg.data.raw_path)
    out_dir = resolve_path(cfg.paths.prepared_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, encoding="utf-8")
    df["text"] = df["text"].fillna("")

    categories = sorted(list(cfg.data.categories))
    label_to_id = {cat: idx for idx, cat in enumerate(categories)}
    df["label"] = df["category"].map(label_to_id)
    if df["label"].isna().any():
        unknown = sorted(df.loc[df["label"].isna(), "category"].unique().tolist())
        raise ValueError(f"Found unmapped categories: {unknown}")
    df["label"] = df["label"].astype(int)

    stop_words = build_stopword_set(
        keep_negations=bool(cfg.preprocessing.keep_negation_stopwords),
        extra_kept=list(cfg.preprocessing.extra_kept_stopwords),
    )
    tokenizer = RegexpTokenizer(r"\w+")
    lemmatizer = get_lemmatizer_if_available() if method == "lemmatize" else None
    stemmer = (
        SnowballStemmer("english")
        if (method == "stem" or (method == "lemmatize" and lemmatizer is None))
        else None
    )

    df["cleaned_text"] = df["text"].apply(
        lambda t: clean_document(
            t,
            prep_cfg=cfg.preprocessing,
            stop_words=stop_words,
            tokenizer=tokenizer,
            lemmatizer=lemmatizer,
            stemmer=stemmer,
        )
    )

    stratify_col = df["label"] if bool(cfg.data.stratify) else None
    train_df, test_df = train_test_split(
        df[["category", "label", "text", "cleaned_text"]],
        test_size=float(cfg.data.test_size),
        random_state=int(cfg.seed),
        stratify=stratify_col,
    )

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    metadata = {
        "seed": int(cfg.seed),
        "test_size": float(cfg.data.test_size),
        "preprocessing_method": method,
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "empty_after_cleaning": int((df["cleaned_text"].str.strip() == "").sum()),
        "label_to_id": label_to_id,
        "dvc_metadata": get_dvc_data_metadata(cfg.data.raw_path, include_lock=False),
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_resolved_config(cfg, out_dir / "resolved_config.yaml")

    print(
        f"[PREPARE] method={method} | train={len(train_df)} | test={len(test_df)} | "
        f"saved to {out_dir}"
    )


if __name__ == "__main__":
    main()
