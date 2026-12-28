"""Stage 3: TF-IDF feature engineering fit strictly on the training split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import joblib
import numpy as np
import pandas as pd
from omegaconf import DictConfig
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CONFIG_DIR, resolve_path, save_resolved_config
from src.utils.reproducibility import set_seed


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Build CountVectorizer + TfidfTransformer features from prepared splits."""
    set_seed(int(cfg.seed))

    prepared_dir = resolve_path(cfg.paths.prepared_dir)
    features_dir = resolve_path(cfg.paths.features_dir)
    features_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(prepared_dir / "train.parquet")
    test_df = pd.read_parquet(prepared_dir / "test.parquet")

    ngram_range = tuple(int(x) for x in cfg.features.ngram_range)
    max_features = None if cfg.features.max_features is None else int(cfg.features.max_features)

    vectorizer_pipeline = Pipeline(
        [
            (
                "count",
                CountVectorizer(
                    ngram_range=ngram_range,
                    min_df=int(cfg.features.min_df),
                    max_df=float(cfg.features.max_df),
                    max_features=max_features,
                ),
            ),
            (
                "tfidf",
                TfidfTransformer(
                    norm=str(cfg.features.norm),
                    sublinear_tf=bool(cfg.features.sublinear_tf),
                ),
            ),
        ]
    )

    x_train = vectorizer_pipeline.fit_transform(train_df["cleaned_text"].astype(str))
    x_test = vectorizer_pipeline.transform(test_df["cleaned_text"].astype(str))
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    sparse.save_npz(features_dir / "X_train.npz", x_train)
    sparse.save_npz(features_dir / "X_test.npz", x_test)
    np.save(features_dir / "y_train.npy", y_train)
    np.save(features_dir / "y_test.npy", y_test)
    # scikit-learn caches id(stop_words), a memory address that changes in every process.
    # It only serves to skip a consistency check, so drop it to keep the output hash stable.
    vars(vectorizer_pipeline.named_steps["count"]).pop("_stop_words_id", None)
    joblib.dump(vectorizer_pipeline, features_dir / "vectorizer.joblib")

    meta = {
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "n_features": int(x_train.shape[1]),
        "ngram_range": list(ngram_range),
        "min_df": int(cfg.features.min_df),
        "max_df": float(cfg.features.max_df),
        "norm": str(cfg.features.norm),
        "sublinear_tf": bool(cfg.features.sublinear_tf),
    }
    (features_dir / "features_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    save_resolved_config(cfg, features_dir / "resolved_config.yaml")

    print(
        f"[FEATURES] X_train={x_train.shape}, X_test={x_test.shape}, "
        f"vocab_features={x_train.shape[1]}"
    )


if __name__ == "__main__":
    main()
