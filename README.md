# radar-heart-rate-estimation

This is a personal signal-processing and machine-learning project for estimating heart rate from FMCW radar recordings. The code focuses on extracting cardiac-frequency information from complex range-bin radar matrices and producing per-segment heart-rate estimates in BPM.

No raw recordings, private datasets, or concrete prediction outputs are included in this public repository.

## Problem Description

Given a radar segment represented as a complex matrix with shape similar to:

```text
range_bins x slow_time_frames
```

the goal is to estimate one heart-rate value for the segment:

```text
ids,HR
sample_001,78.4
```

The exact ID format is flexible. In the local experiments, IDs were used only to keep predictions aligned with input rows.

## Method Overview

The project includes:

- radar matrix loading utilities for MATLAB `.mat` files;
- detrending and cardiac-band filtering along slow time;
- phase, differential phase, integrated differential phase, acceleration, amplitude, and complex-signal spectral features;
- range-bin scoring based on spectral quality and motion energy;
- respiration-frequency estimation and soft suppression of respiration harmonics;
- tree-based regression utilities for experiments with extracted features;
- lightweight direct inference based on the strongest cardiac spectral peak.

The public code is intended as a readable project skeleton and method record. It is not packaged with private training data or generated prediction files.

## Repository Structure

```text
radar-heart-rate-estimation/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── excluded_files.md
├── src/
│   ├── data_io.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── inference.py
│   └── utils.py
├── scripts/
│   └── estimate_heart_rate.py
├── docs/
│   └── method_notes.md
└── examples/
    └── example_run.md
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Create an input CSV with one radar file per row:

```text
ids,radar_path
sample_001,path/to/radar_segment.mat
sample_002,path/to/another_segment.mat
```

Run:

```bash
python scripts/estimate_heart_rate.py --input path/to/input.csv --output outputs/predictions.csv
```

The generated CSV contains:

```text
ids,HR
sample_001,78.4
sample_002,82.1
```

## Expected Radar Segment Format

The current loader expects a MATLAB file with a `segment_data` struct containing:

- `radar_data`: complex radar matrix;
- `folder_name` or equivalent recording identifier;
- `segment_index`: segment number;
- `radar_fs`: slow-time sampling rate.

If your radar files use a different schema, adapt `src/data_io.py`.

## Reproducibility Notes

This public repository does not include raw radar recordings, labels, caches, or generated predictions. The direct inference script can run on compatible local radar files, while full supervised experiments require your own dataset and labels.

## Limitations

- No private or raw dataset is included.
- No concrete output CSV is included.
- The direct estimator is a lightweight spectral baseline, not a production medical device.
- Performance depends strongly on radar placement, range-bin quality, motion artifacts, and recording format.

## Future Work

- Add a small synthetic or fully shareable demo dataset.
- Add unit tests around radar loading and spectral peak estimation.
- Improve validation with open, reproducible data.
- Explore more robust domain adaptation for range and SNR shifts.

## Author

Junhao Tuo
