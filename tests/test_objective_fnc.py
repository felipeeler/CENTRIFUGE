"""
Tests for centrifuge001/objective_fnc.py

Covers:
  - PCCMatchObjective_BC
  - PCCMatchObjective_CHEN2
  - PCCMatchObjective_VG
  - PCCMatchObjective_VG2

Each objective class is tested for:
  - log_prior: valid params → finite value; out-of-bounds params → -inf
  - log_prior: with Gaussian priors applied
  - log_probability: valid params → finite; invalid params → -inf
  - residual: raises ValueError when pc_data is None
  - residual: returns array with correct shape for valid pc_data
  - counter increments on each residual call
"""

import math

import numpy as np
import pandas as pd
import pytest

from centrifuge001.correlations import BC_DR, CHEN2_DR, VG_DR, VG2_DR
from centrifuge001.objective_fnc import (
    PCCMatchObjective_BC,
    PCCMatchObjective_CHEN2,
    PCCMatchObjective_VG,
    PCCMatchObjective_VG2,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_pc_data(n=10, pc_max=1.0):
    """Return a small DataFrame with columns ['Pc', 'swav'] mimicking real data."""
    pc = np.linspace(0.01, pc_max, n)
    # Synthetic decreasing saturation
    swav = np.linspace(0.95, 0.3, n)
    return pd.DataFrame({"Pc": pc, "swav": swav})


B = 0.5  # centrifuge geometry factor


# ===========================================================================
# PCCMatchObjective_BC
# ===========================================================================

class TestPCCMatchObjective_BC:

    def _make_obj(self, pc_data=None, pc_error=0.05):
        cpr_model = BC_DR(swi=0.1, lbd=2.0, Pd=0.1)
        return PCCMatchObjective_BC(
            cpr_model=cpr_model, b=B, pc_data=pc_data, pc_error=pc_error, limits=np.array([(0.0, 1.0), (0.0, 10.0), (0.0, 1.0)])  # swi, lbd, Pd
        )

    # --- log_prior ---

    def test_log_prior_valid_params_is_finite(self):
        obj = self._make_obj()
        result = obj.log_prior((0.1, 2.0, 0.1))   # swi, lbd, Pd
        assert math.isfinite(result)

    def test_log_prior_swi_out_of_bounds(self):
        obj = self._make_obj()
        assert obj.log_prior((-0.1, 2.0, 0.1)) == -np.inf
        assert obj.log_prior((1.5, 2.0, 0.1)) == -np.inf

    def test_log_prior_lbd_out_of_bounds(self):
        obj = self._make_obj()
        assert obj.log_prior((0.1, -1.0, 0.1)) == -np.inf
        assert obj.log_prior((0.1, 15.0, 0.1)) == -np.inf

    def test_log_prior_pd_out_of_bounds(self):
        obj = self._make_obj()
        assert obj.log_prior((0.1, 2.0, -0.1)) == -np.inf
        assert obj.log_prior((0.1, 2.0, 1.5)) == -np.inf

    def test_log_prior_with_gaussian_prior(self):
        cpr_model = BC_DR(swi=0.1, lbd=2.0, Pd=0.1)
        prior = [(0.1, 0.05), (2.0, 0.5), (0.1, 0.05)]  # (mu, sigma) per param
        obj = PCCMatchObjective_BC(
            cpr_model=cpr_model, b=B, priors=prior, limits=np.array([(0.0, 1.0), (0.0, 10.0), (0.0, 1.0)])
        )
        result = obj.log_prior((0.1, 2.0, 0.1))
        assert math.isfinite(result)
        # At the mode the Gaussian contribution should be 0 → priori stays 0
        assert pytest.approx(result, abs=1e-9) == 0.0

    # --- log_probability ---

    def test_log_probability_valid_params_not_inf(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        result = obj.log_probability((0.1, 2.0, 0.1))
        assert math.isfinite(result)

    def test_log_probability_invalid_params_is_neg_inf(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        result = obj.log_probability((1.5, 2.0, 0.1))  # swi out of bounds
        assert result == -np.inf

    # --- residual ---

    def test_residual_raises_when_pc_data_is_none(self):
        obj = self._make_obj(pc_data=None)
        with pytest.raises(ValueError, match="pc_data must be provided"):
            obj.residual((0.1, 2.0, 0.1))

    def test_residual_returns_correct_shape(self):
        pc_data = _make_pc_data(n=8)
        obj = self._make_obj(pc_data=pc_data)
        result = obj.residual((0.1, 2.0, 0.1))
        assert result.shape == (8,)

    def test_residual_increments_counter(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        assert obj.counter == 0
        obj.residual((0.1, 2.0, 0.1))
        assert obj.counter == 1
        obj.residual((0.1, 2.0, 0.1))
        assert obj.counter == 2

    def test_callable_matches_log_probability(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        params = (0.1, 2.0, 0.1)
        assert obj(params) == obj.log_probability(params)


# ===========================================================================
# PCCMatchObjective_CHEN2
# ===========================================================================

class TestPCCMatchObjective_CHEN2:

    def _make_obj(self, pc_data=None, pc_error=0.05):
        cpr_model = CHEN2_DR(swi=0.1, alpha=1.0, beta=2.0, Pd=0.1)
        return PCCMatchObjective_CHEN2(
            cpr_model=cpr_model, b=B, pc_data=pc_data, pc_error=pc_error, limits=np.array([(0.0, 1.0), (0.0, 10.0), (0.0, 10.0), (0.0, 1.0)])  # swi, alpha, beta, Pd
        )

    def test_log_prior_valid_params_is_finite(self):
        obj = self._make_obj()
        assert math.isfinite(obj.log_prior((0.1, 1.0, 2.0, 0.1)))  # swi, alpha, beta, Pd

    def test_log_prior_out_of_bounds_is_neg_inf(self):
        obj = self._make_obj()
        assert obj.log_prior((2.0, 1.0, 2.0, 0.1)) == -np.inf   # swi > 1
        assert obj.log_prior((0.1, 15.0, 2.0, 0.1)) == -np.inf  # alpha > 10

    def test_log_probability_valid_params_not_inf(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        assert math.isfinite(obj.log_probability((0.1, 1.0, 2.0, 0.1)))

    def test_residual_raises_when_pc_data_is_none(self):
        obj = self._make_obj()
        with pytest.raises(ValueError):
            obj.residual((0.1, 1.0, 2.0, 0.1))

    def test_residual_returns_correct_shape(self):
        pc_data = _make_pc_data(n=6)
        obj = self._make_obj(pc_data=pc_data)
        result = obj.residual((0.1, 1.0, 2.0, 0.1))
        assert result.shape == (6,)

    def test_callable_matches_log_probability(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        params = (0.1, 1.0, 2.0, 0.1)
        assert obj(params) == obj.log_probability(params)


# ===========================================================================
# PCCMatchObjective_VG
# ===========================================================================

class TestPCCMatchObjective_VG:

    def _make_obj(self, pc_data=None, pc_error=0.05):
        cpr_model = VG_DR(alpha=1.0, m=0.5, n=2.0, Pd=0.1, swi=0.1)
        return PCCMatchObjective_VG(
            cpr_model=cpr_model, b=B, pc_data=pc_data, pc_error=pc_error, limits=np.array([(0.0, 10.0), (0.0, 10.0), (0.0, 10.0), (0.0, 1.0), (0.0, 1.0)])  # alpha, m, n, Pd, swi
        )

    def test_log_prior_valid_params_is_finite(self):
        obj = self._make_obj()
        # params order: alpha, m, n, Pd, swi
        assert math.isfinite(obj.log_prior((1.0, 0.5, 2.0, 0.1, 0.1)))

    def test_log_prior_out_of_bounds_is_neg_inf(self):
        obj = self._make_obj()
        assert obj.log_prior((15.0, 0.5, 2.0, 0.1, 0.1)) == -np.inf  # alpha > 10
        assert obj.log_prior((1.0, 0.5, 2.0, 0.1, 1.5)) == -np.inf   # swi > 1

    def test_log_probability_valid_params_not_inf(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        assert math.isfinite(obj.log_probability((1.0, 0.5, 2.0, 0.1, 0.1)))

    def test_residual_raises_when_pc_data_is_none(self):
        obj = self._make_obj()
        with pytest.raises(ValueError):
            obj.residual((1.0, 0.5, 2.0, 0.1, 0.1))

    def test_residual_returns_correct_shape(self):
        pc_data = _make_pc_data(n=7)
        obj = self._make_obj(pc_data=pc_data)
        result = obj.residual((1.0, 0.5, 2.0, 0.1, 0.1))
        assert result.shape == (7,)

    def test_callable_matches_log_probability(self):
        obj = self._make_obj(pc_data=_make_pc_data())
        params = (1.0, 0.5, 2.0, 0.1, 0.1)
        assert obj(params) == obj.log_probability(params)


# ===========================================================================
# PCCMatchObjective_VG2
# ===========================================================================

class TestPCCMatchObjective_VG2:

    # VG2 params: alpha1, m1, n1, alpha2, m2, n2, w1, swi
    _VALID_PARAMS = (0.5, 2.0, 1.3, 1.5, 2.0, 1.1, 0.5, 0.1)

    def _make_obj(self, pc_data=None, pc_error=0.05):
        alpha1, m1, n1, alpha2, m2, n2, w1, swi = self._VALID_PARAMS
        cpr_model = VG2_DR(alpha1=alpha1, m1=m1, n1=n1, alpha2=alpha2, m2=m2, n2=n2, w1=w1, swi=swi)
        return PCCMatchObjective_VG2(
            cpr_model=cpr_model, b=B, pc_data=pc_data, pc_error=pc_error, limits=np.array([(1e-6, 10.0), (1e-6, 10.0), (1.0, 10.0), (1e-6, 10.0), (1e-6, 10.0), (1.0, 10.0), (0.0, 1.0), (0.0, 1.0)])  # alpha1, m1, n1, alpha2, m2, n2, w1, swi
        )

    def test_log_prior_valid_params_is_finite(self):
        obj = self._make_obj()
        assert math.isfinite(obj.log_prior(self._VALID_PARAMS))

    def test_log_prior_m1_out_of_bounds(self):
        obj = self._make_obj()
        bad = (0.5, 15.0, 1.3, 1.5, 0.05, 1.0, 0.5, 0.1)  # m1 > 10
        assert obj.log_prior(bad) == -np.inf

    def test_log_probability_valid_params_not_inf(self):
        obj = self._make_obj(pc_data=_make_pc_data(pc_max=2.0))
        assert math.isfinite(obj.log_probability(self._VALID_PARAMS))

    def test_residual_raises_when_pc_data_is_none(self):
        obj = self._make_obj()
        with pytest.raises(ValueError):
            obj.residual(self._VALID_PARAMS)

    def test_residual_returns_correct_shape(self):
        pc_data = _make_pc_data(n=5, pc_max=2.0)
        obj = self._make_obj(pc_data=pc_data)
        result = obj.residual(self._VALID_PARAMS)
        assert result.shape == (5,)

    def test_callable_matches_log_probability(self):
        obj = self._make_obj(pc_data=_make_pc_data(pc_max=2.0))
        assert obj(self._VALID_PARAMS) == obj.log_probability(self._VALID_PARAMS)
