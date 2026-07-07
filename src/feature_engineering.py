from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


RADAR_FS = 120.0
PPG_FS = 30.0
MIN_BPM = 45.0
MAX_BPM = 150.0
SPECTRUM_BPM = np.arange(MIN_BPM, MAX_BPM + 0.5, 0.5)


@dataclass(frozen=True)
class RadarFeatures:
    values: np.ndarray
    direct_hr: float
    quality: float
    selected_range_m: float
    respiration_bpm: float


def official_ppg_hr(ppg_window: np.ndarray) -> float:
    """Replicate the RHB reference PSD estimator on one 10-second PPG window."""
    x = np.asarray(ppg_window, dtype=np.float64).reshape(-1)
    if x.size != 300:
        raise ValueError(f"Expected 300 PPG samples, got {x.size}")
    b, a = signal.butter(
        6,
        [MIN_BPM / 60.0, MAX_BPM / 60.0],
        btype="bandpass",
        fs=PPG_FS,
    )
    filtered = signal.filtfilt(b, a, x)
    nfft = int((60.0 * PPG_FS) / 0.1)
    frequencies, power = signal.periodogram(filtered, fs=PPG_FS, nfft=nfft)
    mask = (frequencies >= MIN_BPM / 60.0) & (frequencies <= MAX_BPM / 60.0)
    return float(frequencies[mask][np.argmax(power[mask])] * 60.0)


def extract_radar_features(
    radar: np.ndarray,
    range_grid: np.ndarray | None,
    fs: float = RADAR_FS,
    min_range_m: float = 0.20,
    max_range_m: float = 1.50,
    fixed_target_bin: int | None = None,
    target_mode: str = "magnitude",
) -> RadarFeatures:
    radar = np.asarray(radar)
    if radar.ndim != 2 or radar.shape[1] < 300:
        raise ValueError(f"Unexpected radar matrix shape {radar.shape}")
    if not np.iscomplexobj(radar):
        radar = radar.astype(np.complex128)

    if range_grid is None:
        # Train and test use the same 0.048818 m range-bin spacing.
        range_grid = np.arange(radar.shape[0], dtype=np.float64) * 0.04881836
    else:
        range_grid = np.asarray(range_grid, dtype=np.float64).reshape(-1)

    candidate_mask = (range_grid >= min_range_m) & (range_grid <= max_range_m)
    candidate_bins = np.flatnonzero(candidate_mask)
    if candidate_bins.size < 5:
        raise ValueError("Too few range bins in the requested target interval")

    z = np.asarray(radar[candidate_bins], dtype=np.complex128)
    dynamic_z = z - np.mean(z, axis=1, keepdims=True)

    # Differential phase is stable in the presence of phase wraps. Cumulative
    # differential phase and raw unwrapped phase retain complementary behavior.
    phase_unfiltered = np.unwrap(np.angle(z), axis=1)
    phase_diff = np.angle(z[:, 1:] * np.conj(z[:, :-1]))
    phase_diff = np.pad(phase_diff, ((0, 0), (1, 0)), mode="edge")
    phase_integrated = np.cumsum(phase_diff, axis=1)
    amplitude = np.abs(radar[candidate_bins])

    phase_raw = _bandpass_rows(_detrend_rows(phase_unfiltered), fs, 0.65, 3.0)
    phase_integrated = _bandpass_rows(_detrend_rows(phase_integrated), fs, 0.65, 3.0)
    phase_diff = _bandpass_rows(_detrend_rows(phase_diff), fs, 0.65, 3.0)
    amplitude = _bandpass_rows(_detrend_rows(amplitude), fs, 0.65, 3.0)
    acceleration = np.gradient(np.gradient(phase_integrated, axis=1), axis=1)

    spectra = {
        "phase": _row_spectra(phase_raw, fs),
        "integrated": _row_spectra(phase_integrated, fs),
        "difference": _row_spectra(phase_diff, fs),
        "acceleration": _row_spectra(acceleration, fs),
        "amplitude": _row_spectra(amplitude, fs),
    }
    normalized_complex = z / (
        np.mean(np.abs(z), axis=1, keepdims=True) + 1e-9
    )
    complex_second = np.abs(np.diff(normalized_complex, n=2, axis=1))
    complex_second = np.pad(complex_second, ((0, 0), (1, 1)), mode="edge")
    complex_second = _bandpass_rows(
        _detrend_rows(complex_second), fs, 0.65, 3.0
    )
    complex_spectra = _row_spectra(complex_second, fs)

    phase_snr = _spectral_snr(spectra["integrated"])
    motion_energy = np.sqrt(np.mean(np.abs(dynamic_z) ** 2, axis=1))
    motion_energy /= np.median(motion_energy) + 1e-12
    selection_score = phase_snr * np.clip(motion_energy, 0.25, 4.0) ** 0.25
    top_count = min(5, candidate_bins.size)
    top_local = np.argpartition(selection_score, -top_count)[-top_count:]

    if fixed_target_bin is None and target_mode == "magnitude":
        magnitude_target = int(
            np.argmax(np.mean(np.abs(radar[candidate_bins]), axis=1))
        )
    elif fixed_target_bin is not None:
        matches = np.flatnonzero(candidate_bins == int(fixed_target_bin))
        if matches.size != 1:
            raise ValueError(
                f"Fixed target bin {fixed_target_bin} is outside the "
                f"candidate range [{candidate_bins[0]}, {candidate_bins[-1]}]"
            )
        magnitude_target = int(matches[0])
    elif target_mode == "phase_score":
        magnitude_target = int(np.argmax(selection_score))
    elif target_mode == "complex_score":
        magnitude_target = int(np.argmax(_spectral_snr(complex_spectra)))
    elif target_mode == "hybrid_score":
        complex_score = _spectral_snr(complex_spectra)
        phase_rank = selection_score / (np.median(selection_score) + 1e-9)
        complex_rank = complex_score / (np.median(complex_score) + 1e-9)
        magnitude_target = int(np.argmax(np.sqrt(phase_rank * complex_rank)))
    else:
        raise ValueError(f"Unknown target mode {target_mode!r}")
    neighborhood = np.arange(
        max(0, magnitude_target - 2),
        min(candidate_bins.size, magnitude_target + 3),
    )

    aggregated: dict[str, np.ndarray] = {}
    for name, matrix in spectra.items():
        weights = np.maximum(selection_score[top_local], 1e-6)
        aggregated[name] = np.average(matrix[top_local], axis=0, weights=weights)
        aggregated[name] = _normalize_spectrum(aggregated[name])

    target_spectrum = _normalize_spectrum(np.median(spectra["integrated"][neighborhood], axis=0))
    complex_target = _normalize_spectrum(complex_spectra[magnitude_target])
    complex_neighborhood = _normalize_spectrum(
        np.median(complex_spectra[neighborhood], axis=0)
    )
    complex_snr = _spectral_snr(complex_spectra)
    complex_top = np.argpartition(complex_snr, -top_count)[-top_count:]
    complex_aggregate = _normalize_spectrum(
        np.average(
            complex_spectra[complex_top],
            axis=0,
            weights=np.maximum(complex_snr[complex_top], 1e-6),
        )
    )
    complex_support = _normalize_spectrum(
        np.max(
            signal.convolve2d(
                complex_spectra,
                np.ones((5, 1), dtype=np.float64) / 5.0,
                mode="same",
                boundary="symm",
            ),
            axis=0,
        )
    )
    modality_stack = np.vstack(
        [
            aggregated["integrated"],
            aggregated["difference"],
            aggregated["acceleration"],
            target_spectrum,
        ]
    )
    consensus = _normalize_spectrum(np.exp(np.mean(np.log(modality_stack + 1e-4), axis=0)))

    respiration_bpm = _estimate_respiration(phase_unfiltered[magnitude_target], fs)
    cleaned_consensus = _suppress_respiration_harmonics(consensus, respiration_bpm)
    direct_hr = _quadratic_peak_hr(cleaned_consensus, SPECTRUM_BPM)
    quality = float(np.max(cleaned_consensus) / (np.median(cleaned_consensus) + 1e-9))
    selected_local = int(top_local[np.argmax(selection_score[top_local])])
    selected_range_m = float(range_grid[candidate_bins[selected_local]])

    peak_features: list[float] = []
    feature_spectra = [
        aggregated["phase"],
        aggregated["integrated"],
        aggregated["difference"],
        aggregated["acceleration"],
        aggregated["amplitude"],
        target_spectrum,
        consensus,
        cleaned_consensus,
        complex_target,
        complex_neighborhood,
        complex_aggregate,
        complex_support,
    ]
    for current in feature_spectra:
        peak_features.extend(_top_peak_features(current, SPECTRUM_BPM, count=3))

    scalar_features = np.asarray(
        [
            direct_hr,
            quality,
            respiration_bpm,
            float(np.max(selection_score)),
            float(np.median(selection_score)),
            float(np.std(motion_energy)),
        ]
        + peak_features,
        dtype=np.float64,
    )
    spectrum_features = np.concatenate([np.log1p(20.0 * item) for item in feature_spectra])
    centered_spectra = _target_centered_spectra(
        spectra,
        target_index=magnitude_target,
        half_width=6,
    )
    values = np.concatenate(
        [spectrum_features, centered_spectra, scalar_features]
    ).astype(np.float32)
    return RadarFeatures(
        values=values,
        direct_hr=float(direct_hr),
        quality=quality,
        selected_range_m=selected_range_m,
        respiration_bpm=float(respiration_bpm),
    )


def _detrend_rows(x: np.ndarray) -> np.ndarray:
    return signal.detrend(np.asarray(x, dtype=np.float64), axis=1, type="linear")


def _bandpass_rows(x: np.ndarray, fs: float, low_hz: float, high_hz: float) -> np.ndarray:
    sos = signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=1)


def _row_spectra(x: np.ndarray, fs: float) -> np.ndarray:
    nfft = max(16384, 1 << int(np.ceil(np.log2(x.shape[1] * 8))))
    frequencies, power = signal.periodogram(
        x,
        fs=fs,
        window="hann",
        detrend=False,
        axis=1,
        nfft=nfft,
        scaling="spectrum",
    )
    target_hz = SPECTRUM_BPM / 60.0
    output = np.empty((x.shape[0], target_hz.size), dtype=np.float64)
    for row in range(x.shape[0]):
        output[row] = np.interp(target_hz, frequencies, power[row])
        output[row] = _normalize_spectrum(output[row])
    return output


def _normalize_spectrum(power: np.ndarray) -> np.ndarray:
    power = np.maximum(np.asarray(power, dtype=np.float64), 0.0)
    scale = np.percentile(power, 95)
    if not np.isfinite(scale) or scale <= 1e-15:
        return np.zeros_like(power)
    return np.clip(power / scale, 0.0, 5.0)


def _spectral_snr(spectra: np.ndarray) -> np.ndarray:
    peak = np.max(spectra, axis=1)
    floor = np.median(spectra, axis=1)
    return peak / (floor + 1e-8)


def _estimate_respiration(phase: np.ndarray, fs: float) -> float:
    x = signal.detrend(np.asarray(phase, dtype=np.float64))
    nfft = max(16384, 1 << int(np.ceil(np.log2(x.size * 8))))
    frequencies, power = signal.periodogram(x, fs=fs, window="hann", nfft=nfft)
    mask = (frequencies >= 0.10) & (frequencies <= 0.65)
    if not np.any(mask):
        return 0.0
    return float(frequencies[mask][np.argmax(power[mask])] * 60.0)


def _suppress_respiration_harmonics(spectrum: np.ndarray, respiration_bpm: float) -> np.ndarray:
    cleaned = np.asarray(spectrum, dtype=np.float64).copy()
    if not 6.0 <= respiration_bpm <= 39.0:
        return _normalize_spectrum(cleaned)
    for harmonic in range(2, 7):
        center = respiration_bpm * harmonic
        if center > MAX_BPM + 5:
            break
        width = 2.0 + 0.35 * harmonic
        notch = np.exp(-0.5 * ((SPECTRUM_BPM - center) / width) ** 2)
        cleaned *= 1.0 - 0.55 * notch
    return _normalize_spectrum(cleaned)


def _quadratic_peak_hr(spectrum: np.ndarray, bpm_axis: np.ndarray) -> float:
    index = int(np.argmax(spectrum))
    if index == 0 or index == spectrum.size - 1:
        return float(bpm_axis[index])
    left, center, right = np.log(np.maximum(spectrum[index - 1 : index + 2], 1e-12))
    denominator = left - 2.0 * center + right
    offset = 0.0 if abs(denominator) < 1e-12 else 0.5 * (left - right) / denominator
    offset = float(np.clip(offset, -1.0, 1.0))
    return float(bpm_axis[index] + offset * (bpm_axis[1] - bpm_axis[0]))


def _top_peak_features(
    spectrum: np.ndarray, bpm_axis: np.ndarray, count: int
) -> list[float]:
    peaks, properties = signal.find_peaks(spectrum, prominence=0.01)
    if peaks.size == 0:
        peaks = np.asarray([int(np.argmax(spectrum))])
        prominences = spectrum[peaks]
    else:
        prominences = properties["prominences"]
    order = np.argsort(spectrum[peaks])[::-1]
    result: list[float] = []
    for rank in range(count):
        if rank < order.size:
            idx = int(peaks[order[rank]])
            result.extend(
                [
                    float(bpm_axis[idx]),
                    float(spectrum[idx]),
                    float(prominences[order[rank]]),
                ]
            )
        else:
            result.extend([0.0, 0.0, 0.0])
    return result


def _target_centered_spectra(
    spectra: dict[str, np.ndarray],
    target_index: int,
    half_width: int,
) -> np.ndarray:
    """Flatten spectra in range bins relative to the strongest reflector.

    Absolute target range differs substantially between train and test. Aligning
    each sample around its own target makes the feature invariant to that shift.
    """
    blocks: list[np.ndarray] = []
    names = ("integrated", "difference", "acceleration", "amplitude")
    for name in names:
        matrix = spectra[name]
        for offset in range(-half_width, half_width + 1):
            index = target_index + offset
            if 0 <= index < matrix.shape[0]:
                blocks.append(np.log1p(20.0 * matrix[index]))
            else:
                blocks.append(np.zeros(matrix.shape[1], dtype=np.float64))
    return np.concatenate(blocks)
