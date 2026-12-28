"""Stage 1: Data validation gate using Pandera and Hydra configuration."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
import pandera.pandas as pa
from omegaconf import DictConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import CONFIG_DIR, resolve_path, save_resolved_config
from src.utils.tracking import get_dvc_data_metadata


def build_raw_schema(
    allowed_categories: list[str],
    allow_empty_text: bool = False,
    allow_nulls: bool = False,
) -> pa.DataFrameSchema:
    """Build the Pandera schema enforcing raw BBC dataset invariants."""
    text_checks = []
    if not allow_empty_text:
        text_checks.append(
            pa.Check(
                lambda s: s.astype(str).str.strip().str.len() > 0,
                error="text column must not contain empty or whitespace-only entries",
            )
        )

    return pa.DataFrameSchema(
        columns={
            "category": pa.Column(
                dtype=str,
                nullable=allow_nulls,
                checks=[pa.Check.isin(list(allowed_categories))],
                coerce=False,
            ),
            "text": pa.Column(
                dtype=str,
                nullable=allow_nulls,
                checks=text_checks,
                coerce=False,
            ),
        },
        strict=True,
    )


def validate_dataframe(
    df: pd.DataFrame,
    allowed_categories: list[str],
    min_rows: int = 100,
    allow_empty_text: bool = False,
    allow_nulls: bool = False,
) -> dict[str, Any]:
    """Validate a raw dataframe and return a summary dictionary or raise SchemaErrors."""
    if len(df) < min_rows:
        raise ValueError(f"Dataset has {len(df)} rows, below minimum required {min_rows}.")

    schema = build_raw_schema(
        allowed_categories=allowed_categories,
        allow_empty_text=allow_empty_text,
        allow_nulls=allow_nulls,
    )
    validated_df = schema.validate(df, lazy=True)

    return {
        "status": "PASSED",
        "row_count": int(len(validated_df)),
        "unique_texts": int(validated_df["text"].nunique()),
        "duplicate_rows": int(validated_df.duplicated().sum()),
        "category_counts": {
            str(k): int(v) for k, v in validated_df["category"].value_counts().sort_index().items()
        },
    }


@hydra.main(version_base=None, config_path=str(CONFIG_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    """Run Pandera validation against the raw dataset and emit a JSON report."""
    raw_path = resolve_path(cfg.data.raw_path)
    report_path = resolve_path(cfg.validation.report_path)
    failure_report_path = resolve_path(cfg.validation.failure_report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    failure_report_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        failure = {
            "status": "FAILED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "raw_path": str(raw_path),
            "error_type": "FileNotFoundError",
            "message": f"Raw dataset not found at {raw_path}",
        }
        failure_report_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(f"[VALIDATE] FAILED: {failure['message']}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(raw_path, encoding="utf-8", keep_default_na=False)
    # Treat literal empty strings resulting from missing CSV cells when nulls are disallowed
    raw_df_null_check = pd.read_csv(raw_path, encoding="utf-8")
    if not bool(cfg.validation.allow_nulls) and raw_df_null_check.isna().any().any():
        null_counts = {col: int(cnt) for col, cnt in raw_df_null_check.isna().sum().items() if cnt > 0}
        failure = {
            "status": "FAILED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "raw_path": str(raw_path),
            "error_type": "NullValuesError",
            "null_counts": null_counts,
        }
        failure_report_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(f"[VALIDATE] FAILED: Missing values detected: {null_counts}", file=sys.stderr)
        sys.exit(1)

    try:
        summary = validate_dataframe(
            df=raw_df_null_check,
            allowed_categories=list(cfg.validation.allowed_categories),
            min_rows=int(cfg.validation.min_rows),
            allow_empty_text=bool(cfg.validation.allow_empty_text),
            allow_nulls=bool(cfg.validation.allow_nulls),
        )
    except pa.errors.SchemaErrors as exc:
        failure = {
            "status": "FAILED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "raw_path": str(raw_path),
            "error_type": "PanderaSchemaErrors",
            "failure_cases": exc.failure_cases.head(50).to_dict(orient="records"),
            "schema_errors": str(exc.message),
        }
        failure_report_path.write_text(json.dumps(failure, indent=2, default=str), encoding="utf-8")
        print(f"[VALIDATE] FAILED Pandera schema check. Report saved to {failure_report_path}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        failure = {
            "status": "FAILED",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "raw_path": str(raw_path),
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        failure_report_path.write_text(json.dumps(failure, indent=2), encoding="utf-8")
        print(f"[VALIDATE] FAILED: {exc}. Report saved to {failure_report_path}", file=sys.stderr)
        sys.exit(1)

    summary["raw_path"] = str(cfg.data.raw_path)
    summary["dvc_metadata"] = get_dvc_data_metadata(cfg.data.raw_path, include_lock=False)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_resolved_config(cfg, report_path.parent / "validation_resolved_config.yaml")

    if failure_report_path.exists():
        failure_report_path.unlink()

    print(
        f"[VALIDATE] PASSED ({summary['row_count']} rows, "
        f"{summary['unique_texts']} unique texts, "
        f"{summary['duplicate_rows']} duplicates)."
    )


if __name__ == "__main__":
    main()
