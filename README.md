# radar-heart-rate-estimation

A personal radar signal-processing project for estimating heart rate from FMCW radar recordings. The project explores how to recover cardiac-frequency information from complex range-bin radar matrices and convert each radar segment into a heart-rate estimate in BPM.

This public repository contains code, method notes, and a runnable inference script. It does not include raw recordings, private labels, cached features, or concrete prediction outputs.

## Problem

Each input sample is a short radar segment represented as a complex matrix:

```text
range_bins x slow_time_frames
```

The goal is to estimate one heart-rate value per segment:

```text
ids,HR
sample_001,78.4
```

The `ids` column is only used to keep output rows aligned with input rows.

## Algorithm Overview

The current pipeline is a signal-processing baseline with optional supervised modeling utilities:

1. **Load radar segment**
   - Read a MATLAB `.mat` file containing a complex radar matrix and slow-time sampling rate.

2. **Select candidate range bins**
   - Focus on near-body range bins.
   - Score bins using cardiac-band spectral quality and motion energy.
   - Aggregate the strongest bins instead of trusting a single range bin.

3. **Extract phase-based signals**
   - Raw unwrapped phase.
   - Differential phase.
   - Integrated differential phase.
   - Phase acceleration.
   - Amplitude variation.
   - Complex-signal motion descriptors.

4. **Build cardiac-band spectra**
   - Detrend each slow-time signal.
   - Apply band-pass filtering around the plausible heart-rate band.
   - Compute high-resolution periodograms and normalize spectra.

5. **Suppress respiration artifacts**
   - Estimate respiration frequency from low-frequency phase motion.
   - Softly attenuate likely respiration harmonics before selecting the cardiac peak.

6. **Estimate heart rate**
   - Build a consensus spectrum across modalities.
   - Select the dominant cleaned cardiac peak.
   - Refine the peak location with local quadratic interpolation.

7. **Optional supervised modeling**
   - `src/inference.py` contains ExtraTrees/RandomForest utilities for experiments with labeled data.
   - These utilities are kept for reproducibility of the project structure, but no private labels or training cache are included.

## What This Project Demonstrates

- A complete radar-to-heart-rate signal-processing workflow.
- Multi-modal phase feature extraction from complex FMCW radar matrices.
- Range-bin selection based on signal quality rather than fixed bin choice.
- Respiration harmonic handling, which is important because respiration and motion can dominate radar phase.
- A clean Python project layout suitable for further experimentation.

## Repository Structure

```text
radar-heart-rate-estimation/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- excluded_files.md
|-- src/
|   |-- data_io.py
|   |-- preprocessing.py
|   |-- feature_engineering.py
|   |-- inference.py
|   `-- utils.py
|-- scripts/
|   `-- estimate_heart_rate.py
|-- docs/
|   `-- method_notes.md
`-- examples/
    `-- example_run.md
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

The output file contains:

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

## Results and Outcomes

This repository does not publish private datasets, labels, or benchmark prediction files. The main outcome is the implementation of a reusable radar heart-rate estimation pipeline:

- direct spectral heart-rate estimation from complex radar segments;
- reusable feature extraction functions for supervised experiments;
- documented design decisions and limitations;
- a privacy-conscious public version of the project.

Quantitative evaluation should be performed on a shareable dataset or on the user's own local recordings.

## Limitations

- No raw or private dataset is included.
- No concrete prediction CSV is included.
- The direct estimator is a research baseline, not a medical device.
- Performance depends on radar placement, range-bin quality, motion artifacts, SNR, and recording format.
- The supervised modeling utilities require labeled data supplied by the user.

## Future Work

- Add a small synthetic or fully shareable demo dataset.
- Add unit tests around radar loading and spectral peak estimation.
- Add notebooks that visualize spectra and range-bin selection using non-private sample data.
- Improve validation with open, reproducible data.
- Explore more robust handling of subject motion and range/SNR shifts.

## Author

Junhao Tuo
