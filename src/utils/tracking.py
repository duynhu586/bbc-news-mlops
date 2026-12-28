"""Git, DVC, and MLflow lineage tracking utilities with automatic fallback."""

from __future__ import annotations

import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import mlflow
import yaml
from omegaconf import DictConfig, OmegaConf

from src.utils.config import PROJECT_ROOT, resolve_path


def _run_git_cmd(args: list[str]) -> str:
    """Run a git command in the repository root and return stripped stdout."""
    try:
        res = subprocess.run(
            ["git", *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_git_metadata() -> dict[str, str]:
    """Collect current Git commit SHA, branch, tag, and dirty status."""
    commit = _run_git_cmd(["rev-parse", "HEAD"])
    short_commit = _run_git_cmd(["rev-parse", "--short", "HEAD"])
    branch = _run_git_cmd(["rev-parse", "--abbrev-ref", "HEAD"])
    tag = _run_git_cmd(["describe", "--tags", "--exact-match"])
    try:
        status_out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = "true" if status_out else "false"
    except Exception:
        dirty = "unknown"

    return {
        "git_commit": commit,
        "git_short_commit": short_commit,
        "git_branch": branch,
        "git_tag": tag if tag != "unknown" else "none",
        "git_dirty": dirty,
    }


def get_dvc_data_metadata(
    raw_csv_path: str | Path = "data/raw/bbc-text.csv",
    dvc_lock_path: str | Path = "dvc.lock",
    include_lock: bool = True,
) -> dict[str, str]:
    """Extract input data MD5 hashes from the .dvc pointer file and dvc.lock.

    Pass include_lock=False when the result is written to a DVC output: dvc.lock still holds
    the previous run at that point, which would make the output hash differ on every rebuild.
    """
    meta: dict[str, str] = {}
    dvc_file = resolve_path(f"{raw_csv_path}.dvc")
    if dvc_file.exists():
        with dvc_file.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        outs = data.get("outs", [])
        if outs and isinstance(outs, list):
            meta["dvc_raw_data_md5"] = str(outs[0].get("md5", "unknown"))
            meta["dvc_raw_data_size"] = str(outs[0].get("size", "unknown"))
    else:
        meta["dvc_raw_data_md5"] = "missing_dvc_file"

    if not include_lock:
        return meta

    lock_file = resolve_path(dvc_lock_path)
    if lock_file.exists():
        with lock_file.open("r", encoding="utf-8") as fh:
            lock_data = yaml.safe_load(fh) or {}
        stages = lock_data.get("stages", {})
        meta["dvc_lock_exists"] = "true"
        for stage_name in ("prepare", "features"):
            if stage_name in stages:
                deps = stages[stage_name].get("deps", [])
                if deps:
                    meta[f"dvc_lock_{stage_name}_first_dep_md5"] = str(
                        deps[0].get("md5", "unknown")
                    )
    else:
        meta["dvc_lock_exists"] = "false"

    return meta


def is_mlflow_server_reachable(tracking_uri: str, timeout_sec: float = 1.5) -> bool:
    """Check whether an HTTP(S) MLflow tracking server responds."""
    if not tracking_uri.startswith(("http://", "https://")):
        return True
    health_url = tracking_uri.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=timeout_sec) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, TimeoutError, OSError):
        # Fallback check on root URL in case /health is unavailable on older servers
        try:
            with urllib.request.urlopen(tracking_uri, timeout=timeout_sec) as resp:
                return 200 <= resp.status < 500
        except Exception:
            return False


def configure_mlflow(cfg: DictConfig) -> tuple[str, bool]:
    """Configure MLflow tracking URI with automatic local fallback if server is offline."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    # MLflow prints an emoji when a run ends on a server; a redirected Windows console
    # (cp1252) cannot encode it and the run would crash after training.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    primary_uri = str(cfg.mlflow.tracking_uri)
    fallback_uri = str(cfg.mlflow.fallback_uri)
    timeout_sec = float(cfg.mlflow.get("request_timeout_sec", 1.5))

    if fallback_uri.startswith("sqlite:///"):
        db_rel = fallback_uri.replace("sqlite:///", "", 1)
        db_abs = resolve_path(db_rel).as_posix()
        fallback_uri = f"sqlite:///{db_abs}"

    if is_mlflow_server_reachable(primary_uri, timeout_sec=timeout_sec):
        active_uri = primary_uri
        used_fallback = False
    else:
        active_uri = fallback_uri
        used_fallback = True
        print(
            f"[MLflow] Primary server '{primary_uri}' unreachable; "
            f"falling back to local URI '{active_uri}'."
        )

    mlflow.set_tracking_uri(active_uri)
    mlflow.set_experiment(str(cfg.mlflow.experiment_name))
    return active_uri, used_fallback


def flatten_config(cfg: DictConfig | dict[str, Any], parent_key: str = "") -> dict[str, Any]:
    """Flatten nested Hydra/OmegaConf parameters into dot-separated key-value pairs."""
    raw = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg
    items: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return items
    for key, val in raw.items():
        new_key = f"{parent_key}.{key}" if parent_key else str(key)
        if isinstance(val, dict):
            items.update(flatten_config(val, new_key))
        elif isinstance(val, list):
            items[new_key] = str(val)
        else:
            items[new_key] = val
    return items
