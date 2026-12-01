"""Unit tests for core.py (run with: python -m pytest tests/)."""
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..")


def load_axes(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        values, _, _ = core.parse_values(f.read())
    return np.array(core.volumes_to_axes(values))


def test_parse_values_filters_invalid_entries():
    values, n_nonfinite, n_nonpos = core.parse_values("0,5\n1.0\n\n-2\n0\nnan\ninf\n")
    assert values == [0.5, 1.0]
    assert (n_nonfinite, n_nonpos) == (2, 2)


def test_garwood_k1_matches_paper():
    # k = 1 event in 29 a: 95% interval of the anchor return period [5.2 a; 1,145 a] (Section 5.5.2)
    lo, hi = core.garwood_rates(1, 29.0, 0.95)
    assert 1 / hi == pytest.approx(5.2, abs=0.05)
    assert 1 / lo == pytest.approx(1145.4, abs=1.0)


def test_garwood_interval_contains_point_estimate():
    for k in (1, 2, 5, 20):
        lo, hi = core.garwood_rates(k, 10.0)
        assert lo < 1 / 10.0 < hi


def test_anchor_is_reproduced():
    # Calibrating to (V_ref, T_ref) and evaluating V_T at T = T_ref must return V_ref (Eq. 13/14)
    dist, params = stats.lognorm, (0.6, 0.0, 0.3)
    lam0 = core.calibrate_lambda0(dist, params, 0.5, 30.0)
    assert core.design_volume(dist, params, lam0, 30.0) == pytest.approx(0.5, rel=1e-9)


def test_design_volume_undefined_below_one_over_lambda0():
    assert core.design_volume(stats.lognorm, (0.6, 0.0, 0.3), 0.2, 1.0) is None


def test_exceedance_rate_inverse_of_design_volume():
    dist, params, lam0 = stats.weibull_min, (1.4, 0.05, 0.2), 50.0
    v150 = core.design_volume(dist, params, lam0, 150.0)
    assert core.exceedance_rate(dist, params, lam0, [v150])[0] == pytest.approx(1 / 150.0, rel=1e-9)


def test_parameter_counting_rules():
    assert core.n_free_params("genexpon", False) == 5
    assert core.n_free_params("lognorm", True) == 2      # loc fixed a priori at 0
    assert core.n_free_params("weibull_min", False) == 3  # free or 0.95*min(a): counted


def test_fit_rules_patergassen():
    fits = core.fit_all(load_axes("blocklist_patergassen_metasandstone_m3.txt"))
    assert fits["weibull_min"]["loc_rule"] == "boundary"
    assert fits["weibull_min"]["loc_fixed"] is False      # data-dependent loc is counted


def test_fit_rules_obersee_lognorm_loc_zero():
    fits = core.fit_all(load_axes("blocklist_obersee_barriers_1988-2017_491_m3.txt"))
    assert fits["lognorm"]["loc_rule"] == "zero"
    assert fits["lognorm"]["params"][1] == 0.0


def test_obersee_lognorm_regression():
    # Paper, Table 14: lognorm, V_ref = 1.0 m3, T_ref = 25 a -> lambda0 = 61.3, V150 = 2.19 m3
    a = load_axes("blocklist_obersee_barriers_1988-2017_491_m3.txt")
    params = core.fit_all(a)["lognorm"]["params"]
    lam0 = core.calibrate_lambda0(stats.lognorm, params, 1.0, 25.0)
    assert lam0 == pytest.approx(61.3, abs=0.1)
    assert core.design_volume(stats.lognorm, params, lam0, 150.0) == pytest.approx(2.19, abs=0.01)


def test_sampling_reproducible_and_bounded():
    dist, params = stats.lognorm, (0.6, 0.0, 0.3)
    s1 = core.sample_blocks(dist, params, 0.01, 2.0, 500, seed=42)
    s2 = core.sample_blocks(dist, params, 0.01, 2.0, 500, seed=42)
    assert s1 == s2
    assert min(s1) >= 0.01 * (1 - 1e-9) and max(s1) <= 2.0 * (1 + 1e-9)


def test_no_near_boundary_fits_remain():
    # Rule (ii) with tolerance: no weibull_min/lognorm fit may keep a free loc within 1% below min(a),
    # where the three-parameter likelihood degenerates (bootstrap resamples of the Patergassen sample).
    a = load_axes("blocklist_patergassen_metasandstone_m3.txt")
    rng = np.random.default_rng(1)
    for _ in range(30):
        b = rng.choice(a, len(a), replace=True)
        for name, fit in core.fit_all(b).items():
            if name in ("weibull_min", "lognorm") and fit["loc_rule"] == "free":
                assert fit["params"][-2] < core.BOUNDARY_TOL * b.min()
