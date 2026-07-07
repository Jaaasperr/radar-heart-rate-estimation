# Method Notes

These notes summarize the main engineering ideas behind this personal radar heart-rate estimation project.

## Core Signal Processing

The main signal-processing path extracts cardiac-band spectra from complex radar range-bin matrices. Useful representations include:

- raw unwrapped phase;
- differential phase;
- integrated differential phase;
- phase acceleration;
- amplitude variation;
- simple complex-signal motion descriptors.

Candidate range bins are scored using spectral quality and motion energy. A small set of high-quality bins is aggregated into a consensus spectrum.

## Respiration Handling

Respiration can dominate the low-frequency radar signal and create harmonics inside the cardiac band. The code estimates a respiration frequency and applies soft suppression around likely respiration harmonics before selecting the heart-rate peak.

## Modeling Experiments

The repository keeps tree-based modeling utilities for supervised experiments. These functions are useful when labeled radar segments are available, but the public repository intentionally does not include private labels or cached features.

## What Worked Best Conceptually

- Combining several phase-derived spectra was more stable than relying on one phase trace.
- Range-bin selection matters as much as the final regressor.
- Simple spectral peak estimates are useful as a baseline and diagnostic.
- Temporal smoothing can help when consecutive segments come from the same recording.

## Ideas Treated With Caution

- Strong post-hoc calibration can overfit a small validation setup.
- Peak-only candidate selection may fail when motion or respiration artifacts resemble heart-rate peaks.
- Methods that depend on private validation feedback are not appropriate for a clean public project.

## Public Repository Scope

This repository is limited to code and documentation. Raw data, private outputs, derived caches, and result CSVs are excluded.

