from __future__ import annotations

from pathlib import Path

import numpy as np

from data_io import discover_test_segments, load_test_segment


def segment_trial_id(sample_id: str) -> str:
    return str(sample_id).split("/", maxsplit=1)[0]


def segment_index(sample_id: str) -> int:
    try:
        return int(str(sample_id).split("/", maxsplit=1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Cannot parse segment index from id {sample_id!r}") from exc


def discover_segments_as_table(test_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for path in discover_test_segments(test_root):
        segment = load_test_segment(path)
        rows.append(
            {
                "ids": segment.sample_id,
                "radar_path": str(path),
                "trial_id": segment.folder_name,
                "segment_index": segment.segment_index,
                "radar_fs": segment.radar_fs,
            }
        )
    return rows


def ensure_complex_matrix(radar: np.ndarray) -> np.ndarray:
    radar = np.asarray(radar)
    if radar.ndim != 2:
        raise ValueError(f"Expected a 2D radar matrix, got shape {radar.shape}")
    if np.iscomplexobj(radar):
        return radar
    return radar.astype(np.complex128)

