"""
Tests for centrifuge001/propagation.py
"""

import math
import numpy as np
import pytest

from centrifuge001.propagation import sigma_pvg, sigma_sat


# ---------------------------------------------------------------------------
# sigma_pvg
# ---------------------------------------------------------------------------

class TestSigmaPvg:
    """Tests for the sigma_pvg (pore-volume uncertainty) function."""

    def test_returns_positive_float(self):
        result = sigma_pvg(w_dry=50.0, w_wet=55.0, rho_w=1.0)
        assert isinstance(float(result), float)
        assert result > 0

    def test_known_value(self):
        # Pre-defined constants: sigma_w = 0.005, sigma_rho = 0.001
        sigma_w = 0.005
        sigma_rho = 0.001
        w_dry, w_wet, rho_w = 50.0, 55.0, 1.0

        term1 = (1 / rho_w) * sigma_w
        term2 = (1 / rho_w) * sigma_w
        term3 = ((w_wet - w_dry) / rho_w ** 2) * sigma_rho
        expected = math.sqrt(term1 ** 2 + term2 ** 2 + term3 ** 2)

        assert pytest.approx(sigma_pvg(w_dry, w_wet, rho_w), rel=1e-9) == expected

    def test_increases_with_larger_water_volume(self):
        # A larger (w_wet - w_dry) → larger term3 → larger sigma_pvg
        result_small = sigma_pvg(w_dry=50.0, w_wet=51.0, rho_w=1.0)
        result_large = sigma_pvg(w_dry=50.0, w_wet=60.0, rho_w=1.0)
        assert result_large > result_small

    def test_different_rho_w(self):
        # Higher density → smaller relative uncertainty per gram
        result_low = sigma_pvg(w_dry=50.0, w_wet=55.0, rho_w=1.0)
        result_high = sigma_pvg(w_dry=50.0, w_wet=55.0, rho_w=2.0)
        assert result_low > result_high

    def test_numpy_array_inputs(self):
        # Function should work with numpy scalar inputs
        result = sigma_pvg(np.float64(50.0), np.float64(55.0), np.float64(1.0))
        assert result > 0


# ---------------------------------------------------------------------------
# sigma_sat
# ---------------------------------------------------------------------------

class TestSigmaSat:
    """Tests for the sigma_sat (saturation uncertainty) function."""

    def test_returns_positive_float(self):
        pv = 5.0
        sigma_pv = sigma_pvg(50.0, 55.0, 1.0)
        result = sigma_sat(v_read=3.0, v_dead=0.5, pv=pv, sigma_pv=sigma_pv)
        assert result > 0

    def test_known_value(self):
        sigma_vol = 0.25
        v_read, v_dead, pv = 3.0, 0.5, 5.0
        sigma_pv = 0.01

        term1 = -sigma_vol / pv
        term2 = sigma_vol / pv
        term3 = (v_read - v_dead) / pv ** 2 * sigma_pv
        expected = math.sqrt(term1 ** 2 + term2 ** 2 + term3 ** 2)

        result = sigma_sat(v_read=v_read, v_dead=v_dead, pv=pv, sigma_pv=sigma_pv)
        assert pytest.approx(result, rel=1e-9) == expected

    def test_custom_sigma_vol(self):
        v_read, v_dead, pv, sigma_pv = 3.0, 0.5, 5.0, 0.01
        result_default = sigma_sat(v_read, v_dead, pv, sigma_pv)
        result_custom = sigma_sat(v_read, v_dead, pv, sigma_pv, sigma_vol=0.5)
        assert result_custom > result_default

    def test_increases_with_larger_sigma_pv(self):
        v_read, v_dead, pv = 3.0, 0.5, 5.0
        result_small = sigma_sat(v_read, v_dead, pv, sigma_pv=0.001)
        result_large = sigma_sat(v_read, v_dead, pv, sigma_pv=0.1)
        assert result_large > result_small

    def test_decreases_with_larger_pv(self):
        v_read, v_dead, sigma_pv = 3.0, 0.5, 0.01
        result_small_pv = sigma_sat(v_read, v_dead, pv=5.0, sigma_pv=sigma_pv)
        result_large_pv = sigma_sat(v_read, v_dead, pv=50.0, sigma_pv=sigma_pv)
        assert result_small_pv > result_large_pv
