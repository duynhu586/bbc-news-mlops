"""Stage 4: Train a configured classifier (LogReg, Naive Bayes, or BiLSTM) with Hydra and MLflow."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import hydra
import joblib
import matplotlib
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.lstm_net import BiLSTMClassifier, build_vocabulary, encode_texts
from src.utils.config import CONFIG_DIR, resolve_path, save_resolved_config
from src.utils.reproducibility import set_seed
from src.utils.tracking import (
    configure_mlflow,
    flatten_config,
    get_dvc_data_metadata,
    get_git_metadata,
)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    out_path: Path,
) -> None:
    """Render and save a labeled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_learning_curves(history: dict[str, list[float]], out_path: Path) -> None:
    """Render and save LSTM training/validation accuracy and loss curves."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(epochs, history["train_acc"], marker="o", label="Train Acc")
    axes[0].plot(epochs, history["val_acc"], marker="s", label="Val Acc")
    axes[0].set_title("BiLSTM Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    axes[1].set_title("BiLSTM Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, float], dict[str, Any], np.ndarray]:
    """Compute scalar evaluation metrics, classification report, and confusion matrix."""
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "test_weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "test_macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "test_macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)
    return metrics, report, cm


def train_sklearn_model(
    cfg: DictConfig,
    model_dir: Path,
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Train LogisticRegression or MultinomialNB on TF-IDF features."""
    features_dir = resolve_path(cfg.paths.features_dir)
    x_train = sparse.load_npz(features_dir / "X_train.npz")
    x_test = sparse.load_npz(features_dir / "X_test.npz")
    y_train = np.load(features_dir / "y_train.npy")
    y_test = np.load(features_dir / "y_test.npy")

    model_type = str(cfg.model.type)
    if model_type == "sklearn_logreg":
        estimator = LogisticRegression(
            C=float(cfg.model.C),
            max_iter=int(cfg.model.max_iter),
            solver=str(cfg.model.solver),
            class_weight=cfg.model.class_weight,
            random_state=int(cfg.seed),
        )
    elif model_type == "sklearn_mnb":
        estimator = MultinomialNB(
            alpha=float(cfg.model.alpha),
            fit_prior=bool(cfg.model.fit_prior),
        )
    else:
        raise ValueError(f"Unsupported sklearn model type: {model_type}")

    cv_folds = int(cfg.model.cv_folds)
    cv_scores = cross_val_score(estimator, x_train, y_train, cv=cv_folds, scoring="accuracy")
    estimator.fit(x_train, y_train)

    y_pred = estimator.predict(x_test)
    y_prob = estimator.predict_proba(x_test)
    joblib.dump(estimator, model_dir / "model.joblib")

    extra_metrics = {
        "cv_accuracy_mean": float(np.mean(cv_scores)),
        "cv_accuracy_std": float(np.std(cv_scores)),
    }
    return estimator, y_test, y_pred, y_prob, extra_metrics


def _evaluate_lstm_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return loss, accuracy, probs, and predictions."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            total_loss += float(loss.item()) * len(batch_y)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            correct += int((preds == batch_y).sum().item())
            total += int(len(batch_y))
            all_probs.append(probs.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    return (
        total_loss / max(1, total),
        correct / max(1, total),
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_preds, axis=0),
    )


def train_lstm_model(
    cfg: DictConfig,
    model_dir: Path,
    num_classes: int,
) -> tuple[BiLSTMClassifier, np.ndarray, np.ndarray, np.ndarray, dict[str, float], dict[str, list[float]]]:
    """Train the PyTorch BiLSTM classifier on prepared text sequences."""
    prepared_dir = resolve_path(cfg.paths.prepared_dir)
    train_df = pd.read_parquet(prepared_dir / "train.parquet")
    test_df = pd.read_parquet(prepared_dir / "test.parquet")

    tr_texts, val_texts, tr_labels, val_labels = train_test_split(
        train_df["cleaned_text"].astype(str).tolist(),
        train_df["label"].to_numpy(dtype=np.int64),
        test_size=float(cfg.model.val_split),
        random_state=int(cfg.seed),
        stratify=train_df["label"].to_numpy(dtype=np.int64),
    )
    te_texts = test_df["cleaned_text"].astype(str).tolist()
    y_test = test_df["label"].to_numpy(dtype=np.int64)

    vocab = build_vocabulary(tr_texts, max_vocab_size=int(cfg.model.vocab_size))
    max_len = int(cfg.model.max_len)
    x_tr = encode_texts(tr_texts, vocab, max_len=max_len)
    x_val = encode_texts(val_texts, vocab, max_len=max_len)
    x_te = encode_texts(te_texts, vocab, max_len=max_len)

    batch_size = int(cfg.model.batch_size)
    g = torch.Generator().manual_seed(int(cfg.seed))
    tr_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.array(x_tr, copy=True)),
            torch.from_numpy(np.array(tr_labels, copy=True)),
        ),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.array(x_val, copy=True)),
            torch.from_numpy(np.array(val_labels, copy=True)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )
    te_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(np.array(x_te, copy=True)),
            torch.from_numpy(np.array(y_test, copy=True)),
        ),
        batch_size=batch_size,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        emb_dim=int(cfg.model.emb_dim),
        hidden_dim=int(cfg.model.hidden_dim),
        num_classes=num_classes,
        num_layers=int(cfg.model.num_layers),
        bidirectional=bool(cfg.model.bidirectional),
        dropout=float(cfg.model.dropout),
        fc_dim=int(cfg.model.fc_dim),
        inner_dropout_ratio=float(cfg.model.inner_dropout_ratio),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.model.lr),
        weight_decay=float(cfg.model.weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(cfg.model.lr_factor),
        patience=int(cfg.model.lr_patience),
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epochs = int(cfg.model.epochs)
    patience = int(cfg.model.patience)
    grad_clip = float(cfg.model.grad_clip)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for batch_x, batch_y in tr_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running_loss += float(loss.item()) * len(batch_y)
            correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            total += int(len(batch_y))

        tr_loss = running_loss / max(1, total)
        tr_acc = correct / max(1, total)
        val_loss, val_acc, _, _ = _evaluate_lstm_loader(model, val_loader, criterion, device)
        scheduler.step(val_acc)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        mlflow.log_metrics(
            {
                "train_loss": tr_loss,
                "train_acc": tr_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            },
            step=epoch,
        )

        print(
            f"[LSTM] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[LSTM] Early stopping triggered at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    _, _, y_prob, y_pred = _evaluate_lstm_loader(model, te_loader, criterion, device)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab_size": len(vocab),
            "num_classes": num_classes,
            "max_len": max_len,
            "emb_dim": int(cfg.model.emb_dim),
            "hidden_dim": int(cfg.model.hidden_dim),
            "num_layers": int(cfg.model.num_layers),
            "bidirectional": bool(cfg.model.bidirectional),
            "dropout": float(cfg.model.dropout),
            "fc_dim": int(cfg.model.fc_dim),
        },
        model_dir / "model.pt",
    )
    (model_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (model_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    extra_metrics = {
        "best_val_accuracy": float(best_val_acc),
        "epochs_trained": float(len(history["train_loss"])),
        "vocab_actual_size": float(len(vocab)),
    }
    return model, y_test, y_pred, y_prob, extra_metrics, history


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Train a model variant and log parameters, metrics, artifacts, and lineage tags."""
    set_seed(int(cfg.seed))

    model_name = str(cfg.model.name)
    model_type = str(cfg.model.type)
    class_names = sorted(list(cfg.data.categories))

    model_dir = resolve_path(cfg.paths.models_dir) / model_name
    metrics_dir = resolve_path(cfg.paths.metrics_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved Hydra config both in model output folder and Hydra runtime folder
    resolved_cfg_path = save_resolved_config(cfg, model_dir / "resolved_config.yaml")
    try:
        hydra_out_dir = Path(HydraConfig.get().runtime.output_dir)
        save_resolved_config(cfg, hydra_out_dir / "resolved_config.yaml")
    except Exception:
        pass

    active_uri, used_fallback = configure_mlflow(cfg)
    git_meta = get_git_metadata()
    dvc_meta = get_dvc_data_metadata(cfg.data.raw_path)

    prep_meta_path = resolve_path(cfg.paths.prepared_dir) / "metadata.json"
    prep_method = str(cfg.preprocessing.method)
    if prep_meta_path.exists():
        prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))
        prep_method = str(prep_meta.get("preprocessing_method", prep_method))

    tags = {
        **git_meta,
        **dvc_meta,
        "model_name": model_name,
        "model_type": model_type,
        "preprocessing_method": prep_method,
        "mlflow_fallback_used": str(used_fallback).lower(),
        "mlflow_tracking_uri": active_uri,
    }

    with mlflow.start_run(run_name=f"train-{model_name}"):
        mlflow.set_tags(tags)

        # Log flattened Hydra parameters (skip path noise if desired, keep all core params)
        flat_params = flatten_config(cfg)
        clean_params = {
            k: v
            for k, v in flat_params.items()
            if not k.startswith("hydra.") and not k.startswith("mlflow.")
        }
        mlflow.log_params(clean_params)

        history: dict[str, list[float]] | None = None
        if model_type in ("sklearn_logreg", "sklearn_mnb"):
            trained_model, y_test, y_pred, y_prob, extra_metrics = train_sklearn_model(
                cfg, model_dir
            )
            mlflow.sklearn.log_model(
                trained_model,
                name="model",
                pip_requirements=["scikit-learn==1.9.1"],
            )
        elif model_type == "pytorch_lstm":
            trained_model, y_test, y_pred, y_prob, extra_metrics, history = train_lstm_model(
                cfg, model_dir, num_classes=len(class_names)
            )
            mlflow.pytorch.log_model(
                trained_model,
                name="model",
                serialization_format="pickle",
                pip_requirements=["torch==2.15.0"],
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        metrics, report, cm = compute_metrics(y_test, y_pred, class_names)
        all_metrics = {**metrics, **extra_metrics}

        # Persist scalar metrics for DVC (`cache: false`) and predictions for evaluate stage
        metrics_file = metrics_dir / f"{model_name}_metrics.json"
        metrics_file.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

        report_file = model_dir / "classification_report.json"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

        np.savez(
            model_dir / "predictions.npz",
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
        )

        cm_path = model_dir / "confusion_matrix.png"
        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            title=f"{model_name} (acc={all_metrics['test_accuracy']:.4f})",
            out_path=cm_path,
        )

        mlflow.log_metrics(all_metrics)
        mlflow.log_artifact(str(resolved_cfg_path), artifact_path="config")
        mlflow.log_artifact(str(report_file), artifact_path="evaluation")
        mlflow.log_artifact(str(cm_path), artifact_path="plots")

        if history is not None:
            curves_path = model_dir / "learning_curves.png"
            plot_learning_curves(history, curves_path)
            mlflow.log_artifact(str(curves_path), artifact_path="plots")
            mlflow.log_artifact(str(model_dir / "vocab.json"), artifact_path="model_extras")

    print(
        f"[TRAIN] {model_name} | accuracy={all_metrics['test_accuracy']:.4f} | "
        f"macro_f1={all_metrics['test_macro_f1']:.4f} | mlflow_uri={active_uri}"
    )


if __name__ == "__main__":
    main()
