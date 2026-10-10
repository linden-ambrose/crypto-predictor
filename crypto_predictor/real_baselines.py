"""Fixed, chronology-safe CPU baselines for the Coinbase validation pilot."""
from statistics import NormalDist
import numpy as np
from .pilot_contracts import (HORIZONS, CALIBRATION_CUTOFF, TRAIN_CUTOFF,
                              VALIDATION_CUTOFF, PilotArrays)

FIT_START = 1672531200  # 2023-01-01 UTC
MODELS = ('ridge', 'zero_return', 'trailing_volatility')


def _preprocess_fit(values, missing):
    """Observed training-only means, then impute and standardize plus flags."""
    unavailable = missing | ~np.isfinite(values)
    count = (~unavailable).sum(axis=0)
    means = np.divide(np.where(unavailable, 0., values).sum(axis=0), count,
                      out=np.zeros(values.shape[1]), where=count > 0)
    filled = np.where(unavailable, means, values)
    std = filled.std(axis=0)
    std = np.where(std > 1e-12, std, 1.)
    design = np.concatenate(((filled - means) / std, unavailable.astype(float)), axis=1)
    return design, means, std


def _preprocess_apply(values, missing, means, std):
    unavailable = missing | ~np.isfinite(values)
    filled = np.where(unavailable, means, values)
    return np.concatenate(((filled - means) / std, unavailable.astype(float)), axis=1)


def _scores(target, center, lower, upper, alpha):
    if len(target) == 0:
        return dict(n=0, mae=None, rmse=None, coverage=None, width=None, interval_score=None)
    error = center - target
    interval_score = (upper - lower + 2. / alpha *
                      (np.maximum(lower - target, 0.) + np.maximum(target - upper, 0.)))
    return dict(n=int(len(target)), mae=float(np.mean(np.abs(error))),
                rmse=float(np.sqrt(np.mean(error ** 2))),
                coverage=float(np.mean((target >= lower) & (target <= upper))),
                width=float(np.mean(upper - lower)), interval_score=float(np.mean(interval_score)))


def evaluate_baselines(arrays: PilotArrays, ridge_alpha=10., interval_alpha=.2):
    """Fit once before Oct 2024, calibrate within 2024, score Jan-Jun 2025.

    Labels must be available strictly before each fold's cutoff. Final holdout
    rows are never selected, inspected, used for preprocessing, or scored.
    Alpha is fixed by configuration; this function performs no model selection.
    """
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError('ridge_alpha must be finite and positive')
    if not 0 < interval_alpha < 1:
        raise ValueError('interval_alpha must lie strictly between zero and one')
    n = len(arrays.forecast_times)
    expected = (n, len(arrays.asset_ids), len(HORIZONS))
    if arrays.targets.shape != expected or arrays.label_valid.shape != expected:
        raise ValueError('targets/label_valid must have shape [N,assets,horizons]')
    if arrays.features.ndim != 4 or arrays.features.shape[:2] != expected[:2]:
        raise ValueError('features must have shape [N,assets,scales,features]')
    if arrays.missingness.shape != arrays.features.shape:
        raise ValueError('missingness must match features')
    if arrays.label_available.shape != (n, len(HORIZONS)) or arrays.label_endpoints.shape != (n, len(HORIZONS)):
        raise ValueError('label timestamp arrays must have shape [N,horizons]')
    if arrays.origin_valid.shape != expected[:2] or arrays.trailing_volatility.shape != expected[:2]:
        raise ValueError('origin_valid and trailing_volatility must have shape [N,assets]')
    if arrays.timestamps.shape != (n,) or arrays.forecast_times.shape != (n,):
        raise ValueError('timestamp arrays must have shape [N]')
    if n and (np.diff(arrays.forecast_times) <= 0).any():
        raise ValueError('forecast times must be strictly chronological')

    # Copy only development rows; never index holdout targets or features.
    development_indices = np.flatnonzero((arrays.forecast_times >= FIT_START) &
                                         (arrays.forecast_times < VALIDATION_CUTOFF))
    times = arrays.forecast_times[development_indices]
    features = np.asarray(arrays.features[development_indices], dtype=np.float64)
    missing = arrays.missingness[development_indices].astype(bool)
    targets = np.asarray(arrays.targets[development_indices], dtype=np.float64)
    endpoints = arrays.label_endpoints[development_indices]
    available = arrays.label_available[development_indices]
    validity = arrays.label_valid[development_indices].astype(bool)
    origins = arrays.origin_valid[development_indices].astype(bool)
    volatility = np.asarray(arrays.trailing_volatility[development_indices], dtype=np.float64)
    fit_period = times < CALIBRATION_CUTOFF
    calibration_period = (times >= CALIBRATION_CUTOFF) & (times < TRAIN_CUTOFF)
    validation_period = (times >= TRAIN_CUTOFF) & (times < VALIDATION_CUTOFF)
    quantile = NormalDist().inv_cdf(1 - interval_alpha / 2)
    config = dict(ridge_alpha=float(ridge_alpha), interval_alpha=float(interval_alpha),
                  horizons=list(HORIZONS), fit_start=FIT_START,
                  calibration_cutoff=CALIBRATION_CUTOFF, training_cutoff=TRAIN_CUTOFF,
                  validation_cutoff=VALIDATION_CUTOFF,
                  fit_policy='fixed fit; calibration only; no refit or tuning',
                  preprocessing='per-asset-horizon training-only mean imputation, standardized numeric inputs, missing flags',
                  ridge_center='conditional mean', ridge_interval='equal-tail calibration residual empirical quantiles, expanded to contain center',
                  volatility_interval='zero center; trailing hourly std * sqrt(h) * normal quantile',
                  configuration_count=1)
    metrics = {model: {'by_asset_horizon': {}, 'pooled_horizon': {}} for model in MODELS}
    pooled = {model: {h: [] for h in HORIZONS} for model in MODELS}
    predictions = []
    state = {'version': 'ridge-pilot-v1', 'models': {}, 'config': config,
             'data_version': arrays.data_version}
    counts = {}
    latest_label = None
    for a, asset in enumerate(arrays.asset_ids):
        values = features[:, a].reshape(len(times), -1)
        flags = missing[:, a].reshape(len(times), -1)
        state['models'][asset] = {}
        counts[asset] = {}
        for model in MODELS:
            metrics[model]['by_asset_horizon'][asset] = {}
        for hi, horizon in enumerate(HORIZONS):
            target = targets[:, a, hi]
            usable = validity[:, a, hi] & origins[:, a] & np.isfinite(target)
            fit_mask = fit_period & usable & (available[:, hi] < CALIBRATION_CUTOFF)
            cal_mask = calibration_period & usable & (available[:, hi] < TRAIN_CUTOFF)
            evaluation_mask = (validation_period & usable & (available[:, hi] < VALIDATION_CUTOFF)
                               & np.isfinite(volatility[:, a]) & (volatility[:, a] >= 0))
            if not fit_mask.any() or not cal_mask.any():
                raise ValueError(f'{asset}/{horizon} requires nonempty matured fit and calibration labels')
            if (endpoints[fit_mask, hi] >= CALIBRATION_CUTOFF).any() or (endpoints[cal_mask, hi] >= TRAIN_CUTOFF).any():
                raise ValueError('label endpoint exceeds training partition cutoff')
            # No validation input enters imputation, scaling, fitting or calibration.
            design, mean, std = _preprocess_fit(values[fit_mask], flags[fit_mask])
            design_mean = design.mean(axis=0)
            y_mean = float(target[fit_mask].mean())
            centered = design - design_mean
            gram = centered.T @ centered
            coef = np.linalg.solve(gram + ridge_alpha * np.eye(gram.shape[0]),
                                   centered.T @ (target[fit_mask] - y_mean))
            intercept = y_mean - float(design_mean @ coef)
            calibration_x = _preprocess_apply(values[cal_mask], flags[cal_mask], mean, std)
            residuals = target[cal_mask] - (calibration_x @ coef + intercept)
            residual_lower = float(np.quantile(residuals, interval_alpha / 2, method='linear'))
            residual_upper = float(np.quantile(residuals, 1 - interval_alpha / 2, method='linear'))
            # Preserve empirical calibration while always bracketing the point mean.
            residual_lower = min(residual_lower, 0.)
            residual_upper = max(residual_upper, 0.)
            used = fit_mask | cal_mask
            latest = int(endpoints[used, hi].max())
            latest_available = int(available[used, hi].max())
            latest_label = latest if latest_label is None else max(latest_label, latest)
            counts[asset][str(horizon)] = dict(fit=int(fit_mask.sum()), calibration=int(cal_mask.sum()),
                                               validation=int(evaluation_mask.sum()))
            state['models'][asset][str(horizon)] = dict(
                imputation_mean=mean.tolist(), scale=std.tolist(), coefficients=coef.tolist(),
                intercept=intercept, residual_lower=residual_lower, residual_upper=residual_upper,
                feature_shape=list(arrays.features.shape[2:]),
                latest_fit_label_endpoint=int(endpoints[fit_mask, hi].max()),
                latest_training_label_endpoint=latest, latest_training_label_available=latest_available,
                counts=counts[asset][str(horizon)])
            eval_indices = np.flatnonzero(evaluation_mask)
            y = target[evaluation_mask]
            evaluation_x = _preprocess_apply(values[evaluation_mask], flags[evaluation_mask], mean, std)
            ridge_center = evaluation_x @ coef + intercept
            zeros = np.zeros(len(y))
            half_width = volatility[evaluation_mask, a] * np.sqrt(horizon) * quantile
            forecasts = {'ridge': (ridge_center, ridge_center + residual_lower, ridge_center + residual_upper),
                         'zero_return': (zeros, zeros, zeros),
                         'trailing_volatility': (zeros, -half_width, half_width)}
            # Reject numerical failure, rather than silently comparing mismatched rows.
            if not all(np.isfinite(v).all() for f in forecasts.values() for v in f):
                raise ValueError('nonfinite baseline forecast')
            for model, (center, lower, upper) in forecasts.items():
                metrics[model]['by_asset_horizon'][asset][str(horizon)] = _scores(y, center, lower, upper, interval_alpha)
                pooled[model][horizon].append((y, center, lower, upper))
                for j, idx in enumerate(eval_indices):
                    predictions.append(dict(asset=asset, venue='coinbase',
                        origin_timestamp=int(arrays.timestamps[development_indices[idx]]),
                        forecast_timestamp=int(times[idx]), horizon=int(horizon), center=float(center[j]),
                        lower=float(lower[j]), upper=float(upper[j]), target=float(y[j]),
                        label_endpoint=int(endpoints[idx, hi]), label_available=int(available[idx, hi]),
                        label_valid=True, model_id=model, dataset_id=arrays.data_version,
                        split_id='validation-2025H1', training_cutoff=TRAIN_CUTOFF,
                        fit_cutoff=CALIBRATION_CUTOFF,
                        latest_training_label_endpoint=latest if model == 'ridge' else None,
                        latest_training_label_available=latest_available if model == 'ridge' else None))
    for model in MODELS:
        for horizon in HORIZONS:
            merged = [np.concatenate([chunk[k] for chunk in pooled[model][horizon]]) for k in range(4)]
            metrics[model]['pooled_horizon'][str(horizon)] = _scores(*merged, interval_alpha)
    metadata = dict(data_version=arrays.data_version, split_id='validation-2025H1',
                    final_holdout_evaluated=False, fit_start=FIT_START,
                    calibration_cutoff=CALIBRATION_CUTOFF, training_cutoff=TRAIN_CUTOFF,
                    validation_cutoff=VALIDATION_CUTOFF,
                    latest_training_label_endpoint=latest_label, partition_counts=counts,
                    input_metadata=arrays.metadata, holdout_scored=False, holdout_used_for_fit=False,
                    common_mask='valid origin and exact label; matured before validation cutoff; finite causal trailing volatility',
                    uncertainty='overlapping horizons/outcomes; metrics descriptive, no independent-observation inference',
                    promotion='not promoted; independent QA required')
    return dict(config=config, metrics=metrics, predictions=predictions, metadata=metadata, state=state)
