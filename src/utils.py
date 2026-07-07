from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def validate_predictions(frame: pd.DataFrame) -> None:
    expected = ["ids", "HR"]
    if frame.columns.tolist() != expected:
        raise ValueError(f"Prediction columns must be {expected}, got {frame.columns.tolist()}")
    if frame["ids"].duplicated().any():
        duplicates = frame.loc[frame["ids"].duplicated(), "ids"].head().tolist()
        raise ValueError(f"Prediction file contains duplicate ids, for example {duplicates}")
    if not np.isfinite(frame["HR"].to_numpy(dtype=np.float64)).all():
        raise ValueError("Prediction file contains NaN or infinite HR values")


def write_predictions(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validate_predictions(frame)
    frame.to_csv(output_path, index=False, float_format="%.4f")
