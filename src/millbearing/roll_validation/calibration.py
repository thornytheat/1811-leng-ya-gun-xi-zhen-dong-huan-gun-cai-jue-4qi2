import math
import numpy as np
from .contracts import rolling_Calibration, rolling_ZoneCalibration


def rolling_stable_probability(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=float)))


def rolling_observed_pairs(pairs):
    return [(forecast, row.target) for forecast, row in pairs if row.target is not None and not row.censored]


def rolling_residual_radius(residuals):
    residuals = sorted(float(abs(rolling_error)) for rolling_error in residuals)
    if not residuals:
        return 0.0
    rolling_rank = min(len(residuals), math.ceil((len(residuals) + 1) * .80))
    return residuals[rolling_rank - 1]


def rolling_calibrate(pairs, classification):
    rolling_known = rolling_observed_pairs(pairs)
    if not rolling_known:
        return rolling_Calibration(0., 1., 1. if classification else 0., 0, 'NO_LABELS', classification)
    rolling_estimated, rolling_measured = np.asarray(rolling_known, dtype=float).T
    if classification and len(set(rolling_measured)) < 2:
        return rolling_Calibration(0., 1., rolling_residual_radius(rolling_estimated-rolling_measured), len(rolling_known), 'SINGLE_CLASS', classification)
    if len(rolling_known) < 8:
        return rolling_Calibration(0., 1., rolling_residual_radius(rolling_estimated-rolling_measured), len(rolling_known), 'LOW_SUPPORT', classification)
    if classification:
        rolling_limited = np.clip(rolling_estimated, 1e-6, 1.-1e-6)
        logits = np.log(rolling_limited / (1-rolling_limited))
        rolling_alternatives = []
        for rolling_temp in (.70, .85, 1., 1.15, 1.4, 1.8):
            rolling_probabilities = rolling_stable_probability(logits / rolling_temp)
            rolling_alternatives.append((float(np.mean((rolling_probabilities-rolling_measured)**2)), abs(rolling_temp-1.), rolling_temp))
        rolling_temperature = min(rolling_alternatives)[2]
        rolling_shaped = rolling_stable_probability(logits / rolling_temperature)
        rolling_spread = float(np.var(rolling_shaped))
        rolling_slope = float(np.clip(np.mean((rolling_shaped-rolling_shaped.mean()) * (rolling_measured-rolling_measured.mean())) / (rolling_spread+.022), .50, 1.35))
        rolling_bias = float((rolling_measured.mean() - rolling_slope * rolling_shaped.mean())*.65)
        # Keep the exported calibrator affine in raw probability and compare on the calibrator window.
        rolling_candidate = np.clip(rolling_bias+rolling_slope*rolling_estimated, 0., 1.)
        if np.mean((rolling_candidate-rolling_measured)**2) >= np.mean((rolling_estimated-rolling_measured)**2):
            rolling_bias, rolling_slope, rolling_candidate = 0., 1., rolling_estimated
        return rolling_Calibration(rolling_bias, rolling_slope, rolling_residual_radius(rolling_candidate-rolling_measured), len(rolling_known), 'AFFINE_VALIDATED', True)
    rolling_bias = float(np.median(rolling_measured-rolling_estimated))
    return rolling_Calibration(rolling_bias, 1., rolling_residual_radius(rolling_measured-rolling_estimated-rolling_bias), len(rolling_known), 'RESIDUAL_VALIDATED', False)


# 分区单独拟合的最小样本与最少类别，不足则该分区沿用全局旧版。
rolling_ZONE_MIN_SAMPLES = 12
# 经验贝叶斯先验方差取分区差异正部的保守份额，避免被少数样本带偏，且只看校准窗。
rolling_PRIOR_SHRINK_SHARE = .25


def rolling_zone_observed(pairs):
    rolling_groups = {}
    for forecast, row in pairs:
        if row.target is None or row.censored:
            continue
        rolling_groups.setdefault(row.area, []).append((float(forecast), float(row.target)))
    return rolling_groups


def rolling_zone_calibrate(pairs, classification):
    """分区拟合 + 向全局收缩的复合校准器；验收门控在留出窗另行裁决。"""
    rolling_global = rolling_calibrate(pairs, classification)
    rolling_groups = rolling_zone_observed(pairs)
    if not classification:
        return rolling_global, {'eligible': [], 'weights': {}, 'reason': 'REGRESSION_TASK'}
    rolling_grand_bias = rolling_global.bias
    rolling_estimates, rolling_variance, rolling_support = {}, {}, {}
    for area, points in rolling_groups.items():
        forecasts = np.asarray([point[0] for point in points], dtype=float)
        measured = np.asarray([point[1] for point in points], dtype=float)
        rolling_support[area] = {'n': len(points), 'classes': len(set(measured.tolist()))}
        if len(points) < rolling_ZONE_MIN_SAMPLES or len(set(measured.tolist())) < 2:
            continue
        rolling_estimates[area] = float(measured.mean() - forecasts.mean())
        rolling_variance[area] = float(np.mean(forecasts * (1. - forecasts)) / len(points))
    if len(rolling_estimates) < 2:
        return rolling_global, {'eligible': sorted(rolling_estimates), 'weights': {}, 'reason': 'NOT_ENOUGH_ZONES'}
    rolling_between = max(0.0, float(np.average(
        [(rolling_estimates[area] - rolling_grand_bias) ** 2 for area in rolling_estimates],
        weights=[rolling_support[area]['n'] for area in rolling_estimates]))
        - float(np.average([rolling_variance[area] for area in rolling_estimates],
                           weights=[rolling_support[area]['n'] for area in rolling_estimates])))
    rolling_prior = rolling_between * rolling_PRIOR_SHRINK_SHARE
    rolling_zones, rolling_shrink_weights = {}, {}
    for area in sorted(rolling_groups):
        points = rolling_groups[area]
        if area not in rolling_estimates:
            continue
        weight = rolling_prior / (rolling_prior + rolling_variance[area]) if rolling_prior > 0 else 0.
        bias = rolling_grand_bias + weight * (rolling_estimates[area] - rolling_grand_bias)
        forecasts = np.asarray([point[0] for point in points], dtype=float)
        measured = np.asarray([point[1] for point in points], dtype=float)
        radius = rolling_residual_radius(np.clip(bias + forecasts, 0., 1.) - measured)
        rolling_zones[area] = rolling_Calibration(float(bias), 1., float(radius), len(points), 'ZONE_SHRUNK', True)
        rolling_shrink_weights[area] = float(weight)
    gate = {'eligible': sorted(rolling_zones), 'weights': rolling_shrink_weights,
            'support': rolling_support, 'prior_variance': float(rolling_prior),
            'between_variance': float(rolling_between), 'reason': 'TRIAL_PENDING'}
    return rolling_ZoneCalibration(rolling_zones, rolling_global, 'ZONE_TRIAL', True, gate), gate
