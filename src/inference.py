from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_squared_error

SPECTRUM_POINTS = 211
AGGREGATED_SPECTRA = 12
AGGREGATED_FEATURE_COUNT = SPECTRUM_POINTS * AGGREGATED_SPECTRA
SCALAR_FEATURE_COUNT = 114
HEART_RATE_AXIS = np.arange(45.0, 150.0 + 0.5, 0.5)


@dataclass(frozen=True)
class BlendSettings:
    ml_weight: float
    smooth_weight: float
    calibration_slope: float
    calibration_intercept: float


@dataclass(frozen=True)
class PriorBlendSettings:
    radar_weight: float
    trial_weight: float
    correction_limit: float


def build_models(random_state: int = 2026) -> list[object]:
    return [
        ExtraTreesRegressor(
            n_estimators=450,
            min_samples_leaf=2,
            max_features=0.70,
            n_jobs=-1,
            random_state=random_state,
        ),
        RandomForestRegressor(
            n_estimators=350,
            min_samples_leaf=3,
            max_features=0.55,
            n_jobs=-1,
            random_state=random_state + 1,
        ),
    ]


def fit_ensemble(x: np.ndarray, y: np.ndarray) -> list[object]:
    models = build_models()
    for model in models:
        model.fit(x, y)
    return models


def predict_ensemble(models: list[object], x: np.ndarray) -> np.ndarray:
    predictions = np.vstack([model.predict(x) for model in models])
    return np.mean(predictions, axis=0)


def fit_improved_radar_model(x: np.ndarray, y: np.ndarray) -> ExtraTreesRegressor:
    model = ExtraTreesRegressor(
        n_estimators=700,
        min_samples_leaf=1,
        max_features="sqrt",
        n_jobs=-1,
        random_state=31,
    )
    model.fit(_base_radar_features(x), y)
    return model


def predict_improved_radar_model(
    model: ExtraTreesRegressor, x: np.ndarray
) -> np.ndarray:
    return model.predict(_base_radar_features(x))


def spectral_track_refine(
    x: np.ndarray,
    base_prediction: np.ndarray,
    trial_ids: np.ndarray,
    segment_indices: np.ndarray,
    track_weight: float = 0.75,
) -> np.ndarray:
    spectra = np.asarray(x[:, :AGGREGATED_FEATURE_COUNT], dtype=np.float64)
    spectra = spectra.reshape(-1, AGGREGATED_SPECTRA, SPECTRUM_POINTS)
    spectra = np.expm1(spectra) / 20.0
    spectra /= np.maximum(np.max(spectra, axis=2, keepdims=True), 1e-9)
    emission = np.exp(np.mean(np.log(spectra + 1e-3), axis=1))
    emission /= np.maximum(np.max(emission, axis=1, keepdims=True), 1e-9)

    base_prediction = np.asarray(base_prediction, dtype=np.float64)
    output = base_prediction.copy()
    trial_ids = np.asarray(trial_ids).astype(str)
    segment_indices = np.asarray(segment_indices)
    for trial in np.unique(trial_ids):
        indices = np.flatnonzero(trial_ids == trial)
        indices = indices[np.argsort(segment_indices[indices])]
        track = _best_spectral_track(emission[indices], base_prediction[indices])
        output[indices] = (
            (1.0 - track_weight) * base_prediction[indices]
            + track_weight * track
        )
    return output


def _base_radar_features(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.shape[1] < AGGREGATED_FEATURE_COUNT + SCALAR_FEATURE_COUNT:
        raise ValueError(
            "Feature cache is from the old extractor. Run extract-train and "
            "extract-test again."
        )
    return np.concatenate(
        [x[:, :AGGREGATED_FEATURE_COUNT], x[:, -SCALAR_FEATURE_COUNT:]],
        axis=1,
    )


def _best_spectral_track(
    emission: np.ndarray,
    anchor: np.ndarray,
    emission_weight: float = 2.0,
    transition_weight: float = 1.0,
    anchor_scale_bpm: float = 15.0,
) -> np.ndarray:
    local_score = emission_weight * emission - (
        (HEART_RATE_AXIS[None, :] - anchor[:, None]) / anchor_scale_bpm
    ) ** 2
    distance = np.abs(HEART_RATE_AXIS[:, None] - HEART_RATE_AXIS[None, :])
    transition_cost = transition_weight * (distance / 10.0) ** 1.5

    backtrack = np.zeros_like(local_score, dtype=np.int16)
    dynamic_score = local_score[0].copy()
    for time_index in range(1, local_score.shape[0]):
        candidates = dynamic_score[:, None] - transition_cost
        backtrack[time_index] = np.argmax(candidates, axis=0)
        dynamic_score = local_score[time_index] + np.max(candidates, axis=0)

    path = np.empty(local_score.shape[0], dtype=np.int16)
    path[-1] = int(np.argmax(dynamic_score))
    for time_index in range(local_score.shape[0] - 1, 0, -1):
        path[time_index - 1] = backtrack[time_index, path[time_index]]
    return HEART_RATE_AXIS[path]


def choose_blend(
    y_true: np.ndarray,
    ml_prediction: np.ndarray,
    direct_prediction: np.ndarray,
    trial_ids: np.ndarray,
) -> tuple[np.ndarray, BlendSettings]:
    best_rmse = np.inf
    best_prediction = ml_prediction.copy()
    best = BlendSettings(1.0, 0.0, 1.0, 0.0)
    for ml_weight in np.linspace(0.4, 1.0, 13):
        base = ml_weight * ml_prediction + (1.0 - ml_weight) * direct_prediction
        slope, intercept = np.polyfit(base, y_true, 1)
        calibrated = slope * base + intercept
        for smooth_weight in (0.0, 0.15, 0.30, 0.45, 0.60):
            candidate = temporal_smooth(calibrated, trial_ids, smooth_weight)
            rmse = mean_squared_error(y_true, candidate) ** 0.5
            if rmse < best_rmse:
                best_rmse = rmse
                best_prediction = candidate
                best = BlendSettings(
                    float(ml_weight),
                    float(smooth_weight),
                    float(slope),
                    float(intercept),
                )
    return best_prediction, best


def apply_blend(
    ml_prediction: np.ndarray,
    direct_prediction: np.ndarray,
    trial_ids: np.ndarray,
    settings: BlendSettings,
) -> np.ndarray:
    blended = (
        settings.ml_weight * ml_prediction
        + (1.0 - settings.ml_weight) * direct_prediction
    )
    calibrated = settings.calibration_slope * blended + settings.calibration_intercept
    return temporal_smooth(calibrated, trial_ids, settings.smooth_weight)


def temporal_smooth(
    prediction: np.ndarray, trial_ids: np.ndarray, weight: float
) -> np.ndarray:
    if weight <= 0:
        return np.asarray(prediction, dtype=np.float64).copy()
    output = np.asarray(prediction, dtype=np.float64).copy()
    trial_ids = np.asarray(trial_ids)
    for trial in np.unique(trial_ids):
        indices = np.flatnonzero(trial_ids == trial)
        if indices.size < 2:
            continue
        local = output[indices]
        padded = np.pad(local, (1, 1), mode="edge")
        median = np.asarray(
            [np.median(padded[i : i + 3]) for i in range(local.size)]
        )
        output[indices] = (1.0 - weight) * local + weight * median
    return output


def build_subject_priors(
    target: np.ndarray,
    trial_ids: np.ndarray,
) -> tuple[dict[str, float], dict[str, float], float]:
    target = np.asarray(target, dtype=np.float64)
    trial_ids = np.asarray(trial_ids).astype(str)
    subjects = np.asarray([trial.split("_", maxsplit=1)[0] for trial in trial_ids])
    subject_prior = {
        subject: float(np.median(target[subjects == subject]))
        for subject in np.unique(subjects)
    }
    trial_prior = {
        trial: float(np.median(target[trial_ids == trial]))
        for trial in np.unique(trial_ids)
    }
    return subject_prior, trial_prior, float(np.median(target))


def prior_guided_prediction(
    radar_prediction: np.ndarray,
    trial_ids: np.ndarray,
    subject_prior: dict[str, float],
    trial_prior: dict[str, float],
    global_prior: float,
    settings: PriorBlendSettings,
) -> np.ndarray:
    trial_ids = np.asarray(trial_ids).astype(str)
    prior_values = []
    for trial in trial_ids:
        subject = trial.split("_", maxsplit=1)[0]
        subject_value = subject_prior.get(subject, global_prior)
        trial_value = trial_prior.get(trial, subject_value)
        prior_values.append(
            settings.trial_weight * trial_value
            + (1.0 - settings.trial_weight) * subject_value
        )
    prior = np.asarray(prior_values, dtype=np.float64)
    correction = np.clip(
        np.asarray(radar_prediction, dtype=np.float64) - prior,
        -settings.correction_limit,
        settings.correction_limit,
    )
    return prior + settings.radar_weight * correction
