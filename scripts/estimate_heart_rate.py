from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from data_io import load_test_segment  # noqa: E402
from feature_engineering import MAX_BPM, MIN_BPM, extract_radar_features  # noqa: E402
from utils import write_predictions  # noqa: E402


def estimate_from_radar_paths(input_frame: pd.DataFrame) -> pd.DataFrame:
    required = {"ids", "radar_path"}
    if not required.issubset(input_frame.columns):
        raise ValueError(f"Input CSV must contain columns {sorted(required)}")

    predictions: list[float] = []
    for row in input_frame.itertuples(index=False):
        radar_path = Path(getattr(row, "radar_path"))
        segment = load_test_segment(radar_path)
        features = extract_radar_features(segment.radar, None, fs=segment.radar_fs)
        predictions.append(float(np.clip(features.direct_hr, MIN_BPM, MAX_BPM)))

    return pd.DataFrame({"ids": input_frame["ids"].astype(str), "HR": predictions})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Estimate heart rate from radar segment files listed in a CSV."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="CSV with columns ids and radar_path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output prediction CSV path.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    input_frame = pd.read_csv(args.input)
    output = estimate_from_radar_paths(input_frame)
    write_predictions(output, args.output)
    print(f"Saved {len(output)} rows to {args.output}")


if __name__ == "__main__":
    main()
