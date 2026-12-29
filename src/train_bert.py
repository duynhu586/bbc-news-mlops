"""Optional standalone BERT fine-tuning script executed outside the main DVC pipeline.

Rationale:
- Pretrained BERT weights (~440 MB) are orders of magnitude larger than classical TF-IDF
  models or the 1-layer BiLSTM (~5-10 MB) and would bloat the DVC remote archive.
- Fine-tuning a transformer on CPU-only / 4 GB VRAM hardware is slow compared to
  iterative feature/hyperparameter experiments, so keeping BERT as a standalone
  MLflow-tracked benchmark avoids blocking `dvc repro` while recording comparable results.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CONFIG_DIR, resolve_path
from src.utils.tracking import configure_mlflow, get_dvc_data_metadata, get_git_metadata


def main() -> None:
    """Log or run optional BERT fine-tuning benchmark outside DVC."""
    bert_cfg = OmegaConf.load(CONFIG_DIR / "bert.yaml")
    parser = argparse.ArgumentParser(description="Optional BERT benchmark outside DVC pipeline.")
    parser.add_argument(
        "--log-reference",
        action="store_true",
        help="Log the reference BERT accuracy from conf/bert.yaml to MLflow with provenance tags.",
    )
    parser.add_argument(
        "--model-name",
        default=str(bert_cfg.model_name),
        help="HuggingFace transformer checkpoint when running live fine-tuning.",
    )
    parser.add_argument("--epochs", type=int, default=int(bert_cfg.epochs))
    args = parser.parse_args()

    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name="config")

    active_uri, used_fallback = configure_mlflow(cfg)
    tags = {
        **get_git_metadata(),
        **get_dvc_data_metadata(cfg.data.raw_path),
        "model_name": "bert_reference" if args.log_reference else args.model_name,
        "execution_mode": "standalone_outside_dvc",
        "mlflow_fallback_used": str(used_fallback).lower(),
    }

    if args.log_reference:
        with mlflow.start_run(run_name="bert-reference-benchmark"):
            mlflow.set_tags(tags)
            mlflow.log_params({"backbone": str(bert_cfg.reference_backbone), "outside_dvc": True})
            mlflow.log_metrics({"reference_test_accuracy": float(bert_cfg.reference_accuracy)})
        print(f"[BERT] Logged reference benchmark to MLflow ({active_uri}).")
        return

    try:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Optional dependencies `transformers` and `datasets` are required for live BERT "
            "fine-tuning. Install them or pass `--log-reference` to log the reference benchmark."
        ) from exc

    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    prepared_dir = resolve_path(cfg.paths.prepared_dir)
    train_df = pd.read_parquet(prepared_dir / "train.parquet")
    test_df = pd.read_parquet(prepared_dir / "test.parquet")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    class TextDataset(torch.utils.data.Dataset):
        def __init__(self, texts: list[str], labels: list[int]) -> None:
            self.enc = tokenizer(texts, truncation=True, padding=True, max_length=int(bert_cfg.max_length))
            self.labels = labels

        def __len__(self) -> int:
            return len(self.labels)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

    train_ds = TextDataset(train_df["text"].tolist(), train_df["label"].tolist())
    test_ds = TextDataset(test_df["text"].tolist(), test_df["label"].tolist())

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(cfg.data.categories)
    )
    train_args = TrainingArguments(
        output_dir=str(resolve_path(str(bert_cfg.output_dir))),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=int(bert_cfg.train_batch_size),
        per_device_eval_batch_size=int(bert_cfg.eval_batch_size),
        eval_strategy="epoch",
        save_strategy="no",
        seed=int(cfg.seed),
    )

    def compute_eval(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": float(accuracy_score(labels, preds)),
            "macro_f1": float(f1_score(labels, preds, average="macro")),
        }

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_eval,
    )
    with mlflow.start_run(run_name=f"bert-{args.model_name}"):
        mlflow.set_tags(tags)
        mlflow.log_params({"backbone": args.model_name, "epochs": args.epochs, "outside_dvc": True})
        trainer.train()
        res = trainer.evaluate()
        mlflow.log_metrics(
            {
                "test_accuracy": float(res["eval_accuracy"]),
                "test_macro_f1": float(res["eval_macro_f1"]),
            }
        )


if __name__ == "__main__":
    main()
