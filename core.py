# -*- coding: utf-8 -*-
"""
Chronos-BSD core calculations (no Streamlit dependency).

All functions work on the block axis a = V^(1/3) [m] unless stated otherwise.
They are used by the Streamlit app (chronos-bsd.py), the paper figure scripts
and the unit tests in tests/.
"""

import numpy as np
from scipy import stats

# Candidate models (order = fitting/plotting order used by the app)

# A loc within 1% of the smallest block axis is treated as a boundary fit (rule ii): the
# three-parameter likelihood is unbounded as loc -> min(a), which yields degenerate tails.
BOUNDARY_TOL = 0.99

MODELS = {
    'genexpon': stats.genexpon,
    'lognorm': stats.lognorm,
    'weibull_min': stats.weibull_min,
}

# Number of shape parameters per model (scale is always free; loc is free unless fixed via floc)
N_SHAPE_PARAMS = {'genexpon': 3, 'weibull_min': 1, 'lognorm': 1}

# Exceedance probabilities at or below this value are treated as "anchor outside the model support"
MIN_EXCEEDANCE = 1e-9


# --------------------------------------------------------------------------
# Input data
# --------------------------------------------------------------------------

def parse_values(text):
    """
    Parse one number per line (',' is accepted as decimal separator).

    Returns (values, n_non_finite, n_non_positive), where `values` is the sorted
    list of finite, positive values. Raises ValueError for non-numeric lines.
    """
    values_list = [float(line.strip().replace(',', '.')) for line in text.splitlines() if line.strip()]
    n_non_finite = sum(1 for value in values_list if not np.isfinite(value))
    n_non_positive = sum(1 for value in values_list if np.isfinite(value) and value <= 0.0)
    values = sorted(value for value in values_list if np.isfinite(value) and value > 0.0)
    return values, n_non_finite, n_non_positive


def volumes_to_axes(volumes_m3):
    """Equivalent cube edge length a = V^(1/3) [m] for each volume [m³]."""
    return [v ** (1 / 3) for v in volumes_m3]


# --------------------------------------------------------------------------
# Distribution fitting and model selection
# --------------------------------------------------------------------------

def fit_all(m_axes):
    """
    Maximum likelihood fits of all candidate models to the block axes.

    Rules for the location parameter:
      * all models: loc < 0                     -> refit with floc = 0
      * weibull_min, lognorm: loc >= min(a)     -> refit with floc = 0.95 * min(a)

    Returns {name: {'params': tuple | None, 'loc_fixed': bool, 'loc_rule': str, 'error': str | None}}.
    loc_rule is 'free' (unconstrained MLE), 'zero' (loc fixed a priori at the physical origin) or
    'boundary' (loc >= 0.99 * min(a), refitted with loc = 0.95 * min(a)). Only 'zero' sets loc_fixed = True: a loc derived from the
    sample minimum is data-dependent and therefore counted as an estimated parameter in AIC/BIC.
    A failed fit is reported via 'error' and does not affect the other models.
    """
    data = np.asarray(m_axes, dtype=float)
    a_min = np.min(data)
    fits = {}
    for name, dist in MODELS.items():
        try:
            params = dist.fit(data)
            loc = params[-2]
            loc_rule = 'free'
            if loc < 0:
                params = dist.fit(data, floc=0)
                loc_rule = 'zero'
            elif name in ('weibull_min', 'lognorm') and loc >= BOUNDARY_TOL * a_min:
                params = dist.fit(data, floc=a_min * 0.95)
                loc_rule = 'boundary'
            fits[name] = {'params': tuple(float(p) for p in params), 'loc_fixed': loc_rule == 'zero',
                          'loc_rule': loc_rule, 'error': None}
        except Exception as e:
            fits[name] = {'params': None, 'loc_fixed': False, 'loc_rule': None, 'error': str(e)}
    return fits


def n_free_params(dist_name, loc_fixed):
    """
    Number of parameters estimated from the data: shapes + scale + loc.
    loc is not counted only if it was fixed a priori at zero (loc_fixed = True); a loc set to
    0.95 * min(a) depends on the sample and is counted.
    """
    return N_SHAPE_PARAMS[dist_name] + 1 + (0 if loc_fixed else 1)


def aic_bic(dist, params, data, n_free):
    """AIC and BIC of a fitted model. Densities are clipped at 1e-12 to avoid log(0)."""
    pdf = np.clip(dist.pdf(data, *params), 1e-12, None)
    log_lik = np.sum(np.log(pdf))
    n = len(data)
    return 2 * n_free - 2 * log_lik, n_free * np.log(n) - 2 * log_lik


# --------------------------------------------------------------------------
# Return period calibration
# --------------------------------------------------------------------------

def garwood_rates(k, t_ref, confidence=0.95):
    """
    Exact Poisson (Garwood, 1936) confidence limits of the anchor event rate.

    k events observed in the effective observation period dt = k * t_ref.
    Returns (rate_low, rate_high) in events/year; the return period interval
    of the anchor event is [1/rate_high, 1/rate_low].
    """
    alpha = 1.0 - confidence
    dt_obs = k * t_ref
    rate_low = stats.chi2.ppf(alpha / 2, 2 * k) / (2 * dt_obs) if k > 0 else 0.0
    rate_high = stats.chi2.ppf(1 - alpha / 2, 2 * (k + 1)) / (2 * dt_obs)
    return rate_low, rate_high


def anchor_exceedance(dist, params, v_anchor):
    """Probability that a block exceeds the anchor volume, 1 - F(V_anchor^(1/3))."""
    return 1 - dist.cdf(v_anchor ** (1 / 3), *params)


def calibrate_lambda0(dist, params, v_anchor, t_anchor):
    """
    Total event rate lambda_0 [events/year] such that blocks >= v_anchor recur every t_anchor years:
    lambda_0 = (1 / t_anchor) / P(V > v_anchor). Raises ValueError if the anchor lies (numerically)
    beyond the fitted support.
    """
    p_exceed = anchor_exceedance(dist, params, v_anchor)
    if p_exceed <= MIN_EXCEEDANCE:
        raise ValueError("anchor volume lies outside the fitted distribution's support")
    return (1 / t_anchor) / p_exceed


def exceedance_rate(dist, params, lambda0, volumes_m3):
    """Annual rate of blocks larger than V, lambda(V) = lambda0 * P(a > V^(1/3)) (frequency-magnitude curve)."""
    return lambda0 * dist.sf(np.asarray(volumes_m3, dtype=float) ** (1 / 3), *params)


def design_volume(dist, params, lambda0, return_period):
    """
    Block volume [m³] with the given return period for total event rate lambda0.
    Returns None if lambda0 * T < 1 (return period shorter than the mean recurrence of any event).
    """
    if lambda0 * return_period < 1.0:
        return None
    q = 1.0 - (1.0 / return_period) / lambda0
    return float(dist.ppf(q, *params) ** 3)


# --------------------------------------------------------------------------
# Synthetic blocklists
# --------------------------------------------------------------------------

def sample_blocks(dist, params, v_min, v_max, n, seed):
    """
    Inverse-transform sampling of n block volumes [m³] from the fitted distribution truncated to
    [v_min, v_max]. Same seed and inputs give the same sorted list. Raises ValueError if the window
    carries (numerically) no probability mass under the fitted model.
    """
    rng = np.random.default_rng(int(seed))
    u_min = dist.cdf(v_min ** (1 / 3), *params)
    u_max = dist.cdf(v_max ** (1 / 3), *params)
    if u_max - u_min <= 1e-12:
        raise ValueError("The selected volume window lies outside the fitted distribution's support.")
    u = rng.uniform(u_min, u_max, size=n)
    axes = sorted(dist.ppf(u, *params))
    return [x ** 3 for x in axes]
