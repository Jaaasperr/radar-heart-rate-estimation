# Example Run

Prepare an input CSV:

```text
ids,radar_path
sample_001,path/to/radar_segment.mat
sample_002,path/to/another_segment.mat
```

Run:

```bash
python scripts/estimate_heart_rate.py --input path/to/input.csv --output outputs/predictions.csv
```

The output will contain one estimated heart-rate value per input row.

No example data is included in this public repository.

