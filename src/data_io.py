from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat


@dataclass(frozen=True)
class TestSegment:
    sample_id: str
    radar: np.ndarray
    radar_fs: float
    folder_name: str
    segment_index: int
    source_path: Path


def _mat_struct(path: Path, key: str) -> Any:
    loaded = loadmat(path, squeeze_me=True, struct_as_record=False)
    if key not in loaded:
        visible = sorted(k for k in loaded if not k.startswith("__"))
        raise KeyError(f"{path} does not contain {key!r}; found {visible}")
    return loaded[key]


def load_train_trial(trial_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mat_path = trial_dir / "tx1_rx1_complex_range_matrix.mat"
    ppg_path = trial_dir / "vital_dict.npy"
    save_data = _mat_struct(mat_path, "save_data")
    radar = np.asarray(save_data.complex_range_matrix)
    range_grid = np.asarray(save_data.range_grid, dtype=np.float64).reshape(-1)
    ppg = load_ppg(ppg_path)
    if radar.ndim != 2 or radar.shape[0] != range_grid.size:
        raise ValueError(
            f"Unexpected train radar shape {radar.shape} and range grid {range_grid.shape}"
        )
    return radar, range_grid, ppg


def load_ppg(path: Path) -> np.ndarray:
    raw = np.load(path, allow_pickle=True)
    value: Any = raw
    if isinstance(raw, np.ndarray) and raw.shape == () and raw.dtype == object:
        value = raw.item()

    if isinstance(value, dict):
        for key in ("ppg", "PPG", "rgbd", "signal", "waveform"):
            if key in value:
                value = value[key]
                break
        else:
            if "hr" in value:
                raise ValueError(f"{path} contains HR but no PPG waveform")
            raise KeyError(f"Cannot find a PPG key in {path}; keys={sorted(value)}")

    ppg = np.asarray(value, dtype=np.float64).squeeze()
    if ppg.ndim != 1:
        raise ValueError(f"Expected one-dimensional PPG in {path}, got {ppg.shape}")
    return ppg


def load_test_segment(path: Path) -> TestSegment:
    segment = _mat_struct(path, "segment_data")
    radar = np.asarray(segment.radar_data)
    folder_name = str(segment.folder_name).strip()
    segment_index = int(segment.segment_index)
    radar_fs = float(segment.radar_fs)
    sample_id = f"{folder_name}/{segment_index}"
    if radar.ndim != 2:
        raise ValueError(f"Unexpected test radar shape {radar.shape} in {path}")
    return TestSegment(
        sample_id=sample_id,
        radar=radar,
        radar_fs=radar_fs,
        folder_name=folder_name,
        segment_index=segment_index,
        source_path=path,
    )


def discover_train_trials(train_root: Path) -> list[Path]:
    trials = [
        path
        for path in train_root.iterdir()
        if path.is_dir()
        and (path / "tx1_rx1_complex_range_matrix.mat").is_file()
        and (path / "vital_dict.npy").is_file()
    ]
    return sorted(trials, key=lambda p: _natural_trial_key(p.name))


def discover_test_segments(test_root: Path) -> list[Path]:
    return sorted(
        test_root.rglob("radar_segment.mat"),
        key=lambda p: (
            _natural_trial_key(p.parent.parent.name),
            int(p.parent.name),
        ),
    )


def load_folds(fold_dir: Path) -> list[dict[str, list[str]]]:
    fold_paths = sorted(fold_dir.glob("RHB_demo_fold*.pkl"))
    if len(fold_paths) != 4:
        raise FileNotFoundError(f"Expected four fold files in {fold_dir}, found {len(fold_paths)}")
    folds = []
    for path in fold_paths:
        with path.open("rb") as handle:
            fold = pickle.load(handle)
        required = {"train_files", "val_files", "test_files"}
        if not required.issubset(fold):
            raise KeyError(f"{path} misses fold keys {sorted(required - set(fold))}")
        folds.append(fold)
    return folds


def load_prediction_template(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if list(frame.columns) != ["ids", "HR"]:
        raise ValueError(f"Prediction columns must be ['ids', 'HR'], got {list(frame.columns)}")
    if frame["ids"].duplicated().any():
        raise ValueError("Prediction template contains duplicate ids")
    return frame


def split_train_radar(radar: np.ndarray, windows: int = 3) -> list[np.ndarray]:
    boundaries = np.rint(np.linspace(0, radar.shape[1], windows + 1)).astype(int)
    return [radar[:, boundaries[i] : boundaries[i + 1]] for i in range(windows)]


def _natural_trial_key(name: str) -> tuple[int, int, str]:
    try:
        subject, trial = name.split("_", maxsplit=1)
        return int(subject), int(trial), name
    except (ValueError, TypeError):
        return 10**9, 10**9, name
