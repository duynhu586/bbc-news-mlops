"""Unit tests for Git/DVC lineage extraction and MLflow fallback handling."""

from __future__ import annotations

from omegaconf import OmegaConf

from src.utils.tracking import configure_mlflow, flatten_config, get_dvc_data_metadata, get_git_metadata


def test_git_and_dvc_metadata_present() -> None:
    git_meta = get_git_metadata()
    assert len(git_meta["git_commit"]) >= 7
    assert git_meta["git_branch"] != "unknown"

    dvc_meta = get_dvc_data_metadata("data/raw/bbc-text.csv")
    assert dvc_meta["dvc_raw_data_md5"] != "missing_dvc_file"


def test_mlflow_fallback_when_server_unreachable(tmp_path) -> None:
    fallback_db = (tmp_path / "fallback.db").as_posix()
    cfg = OmegaConf.create(
        {
            "mlflow": {
                "tracking_uri": "http://127.0.0.1:59999",
                "fallback_uri": f"sqlite:///{fallback_db}",
                "experiment_name": "test-fallback",
                "request_timeout_sec": 0.3,
            }
        }
    )
    active_uri, used_fallback = configure_mlflow(cfg)
    assert used_fallback is True
    assert active_uri == f"sqlite:///{fallback_db}"


def test_flatten_config() -> None:
    cfg = OmegaConf.create({"seed": 42, "model": {"name": "logreg", "C": 2.0}})
    flat = flatten_config(cfg)
    assert flat["seed"] == 42
    assert flat["model.name"] == "logreg"
    assert flat["model.C"] == 2.0


def test_metadata_without_lock_is_independent_of_dvc_lock() -> None:
    meta = get_dvc_data_metadata("data/raw/bbc-text.csv", include_lock=False)
    assert set(meta) == {"dvc_raw_data_md5", "dvc_raw_data_size"}
