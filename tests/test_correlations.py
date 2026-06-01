"""
Tests for centrifuge001/correlations.py

Covers:
  - BC_DR   (Brooks & Corey)
  - CHEN2_DR (Chen Second Model)
  - VG_DR    (Unimodal van Genuchten)
  - VG2_DR   (Bimodal van Genuchten)

Each wrapper class is tested for:
  - calc()   : shape, saturation bounds, boundary behaviour
  - calc_av(): shape, saturation bounds
  - Invalid constructor parameters raise ValueError
"""

import numpy as np
import pytest

from centrifuge001.correlations import BC_DR, CHEN2_DR, VG_DR, VG2_DR


# ---------------------------------------------------------------------------
# Shared Pc arrays used across tests
# ---------------------------------------------------------------------------

PC_RANGE = np.linspace(0.0, 1.0, 50)          # includes Pc = 0
PC_ABOVE_PD = np.linspace(0.2, 1.0, 40)       # entirely above a typical Pd = 0.1


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _b_factor():
    """Return a typical b factor (centrifuge geometry factor in [0, 1))."""
    return 0.5


# ===========================================================================
# Brooks & Corey (BC_DR)
# ===========================================================================

class TestBCDR:

    def _make(self, swi=0.1, lbd=2.0, Pd=0.1):
        return BC_DR(swi=swi, lbd=lbd, Pd=Pd)

    # --- calc ---

    def test_calc_returns_array_correct_shape(self):
        model = self._make()
        sw = model.calc(PC_RANGE)
        assert sw.shape == PC_RANGE.shape

    def test_calc_sw_at_zero_pressure_is_one(self):
        model = self._make()
        pc = np.array([0.0])
        sw = model.calc(pc)
        assert pytest.approx(sw[0], abs=1e-9) == 1.0

    def test_calc_sw_below_pd_is_one(self):
        model = self._make(Pd=0.5)
        pc = np.array([0.1, 0.2, 0.3, 0.49])
        sw = model.calc(pc)
        np.testing.assert_allclose(sw, 1.0)

    def test_calc_sw_decreases_above_pd(self):
        model = self._make(Pd=0.1)
        pc = np.array([0.1, 0.3, 0.6, 1.0])
        sw = model.calc(pc)
        # values above Pd should be ≤ 1 and non-increasing
        assert np.all(sw <= 1.0 + 1e-10)
        assert np.all(np.diff(sw) <= 1e-10)

    def test_calc_sw_bounded_by_swi_and_one(self):
        swi = 0.15
        model = self._make(swi=swi)
        sw = model.calc(PC_RANGE)
        assert np.all(sw >= swi - 1e-10)
        assert np.all(sw <= 1.0 + 1e-10)

    # --- calc_av ---

    def test_calc_av_returns_array_correct_shape(self):
        model = self._make()
        swf = model.calc(PC_RANGE)
        swav = model.calc_av(swf, b=_b_factor(), Pc=PC_RANGE)
        assert swav.shape == PC_RANGE.shape

    def test_calc_av_values_bounded(self):
        swi = 0.1
        model = self._make(swi=swi)
        pc = np.linspace(0.0, 1.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert np.all(swav >= swi - 1e-6)
        assert np.all(swav <= 1.0 + 1e-6)

    # --- invalid parameters ---

    def test_invalid_swi_raises(self):
        with pytest.raises(ValueError):
            BC_DR(swi=1.5, lbd=2.0, Pd=0.1)

    def test_invalid_lbd_raises(self):
        with pytest.raises(ValueError):
            BC_DR(swi=0.1, lbd=15.0, Pd=0.1)

    def test_invalid_pd_raises(self):
        with pytest.raises(ValueError):
            BC_DR(swi=0.1, lbd=2.0, Pd=1.5)


# ===========================================================================
# Chen Second Model (CHEN2_DR)
# ===========================================================================

class TestCHEN2DR:

    def _make(self, swi=0.1, alpha=1.0, beta=2.0, Pd=0.1):
        return CHEN2_DR(swi=swi, alpha=alpha, beta=beta, Pd=Pd)

    # --- calc ---

    def test_calc_returns_array_correct_shape(self):
        model = self._make()
        sw = model.calc(PC_RANGE)
        assert sw.shape == PC_RANGE.shape

    def test_calc_sw_below_pd_is_one(self):
        model = self._make(Pd=0.5)
        pc = np.array([0.0, 0.1, 0.3, 0.49])
        sw = model.calc(pc)
        np.testing.assert_allclose(sw, 1.0)

    def test_calc_sw_decreases_above_pd(self):
        model = self._make(Pd=0.1)
        pc = np.array([0.1, 0.3, 0.6, 1.0])
        sw = model.calc(pc)
        assert np.all(sw <= 1.0 + 1e-10)
        assert np.all(np.diff(sw) <= 1e-10)

    def test_calc_sw_bounded_by_swi_and_one(self):
        swi = 0.2
        model = self._make(swi=swi)
        sw = model.calc(PC_RANGE)
        assert np.all(sw >= swi - 1e-10)
        assert np.all(sw <= 1.0 + 1e-10)

    # --- calc_av ---

    def test_calc_av_returns_array_correct_shape(self):
        model = self._make()
        pc = np.linspace(0.0, 1.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert swav.shape == pc.shape

    def test_calc_av_values_bounded(self):
        swi = 0.1
        model = self._make(swi=swi)
        pc = np.linspace(0.0, 1.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert np.all(swav >= swi - 1e-6)
        assert np.all(swav <= 1.0 + 1e-6)

    # --- invalid parameters ---

    def test_invalid_swi_raises(self):
        with pytest.raises(ValueError):
            CHEN2_DR(swi=2.0, alpha=1.0, beta=2.0, Pd=0.1)

    def test_invalid_alpha_raises(self):
        with pytest.raises(ValueError):
            CHEN2_DR(swi=0.1, alpha=15.0, beta=2.0, Pd=0.1)

    def test_invalid_beta_raises(self):
        with pytest.raises(ValueError):
            CHEN2_DR(swi=0.1, alpha=1.0, beta=20.0, Pd=0.1)

    def test_invalid_pd_raises(self):
        with pytest.raises(ValueError):
            CHEN2_DR(swi=0.1, alpha=1.0, beta=2.0, Pd=2.0)


# ===========================================================================
# Unimodal van Genuchten (VG_DR)
# ===========================================================================

class TestVGDR:

    def _make(self, alpha=1.0, m=0.5, n=2.0, Pd=0.1, swi=0.1):
        return VG_DR(alpha=alpha, m=m, n=n, Pd=Pd, swi=swi)

    # --- calc ---

    def test_calc_returns_array_correct_shape(self):
        model = self._make()
        sw = model.calc(PC_RANGE)
        assert sw.shape == PC_RANGE.shape

    def test_calc_sw_below_pd_is_one(self):
        model = self._make(Pd=0.5)
        pc = np.array([0.0, 0.1, 0.3, 0.49])
        sw = model.calc(pc)
        np.testing.assert_allclose(sw, 1.0)

    def test_calc_sw_decreases_above_pd(self):
        model = self._make(Pd=0.1)
        pc = np.array([0.1, 0.3, 0.6, 1.0])
        sw = model.calc(pc)
        assert np.all(sw <= 1.0 + 1e-10)
        assert np.all(np.diff(sw) <= 1e-10)

    def test_calc_sw_bounded_by_swi_and_one(self):
        swi = 0.2
        model = self._make(swi=swi)
        sw = model.calc(PC_RANGE)
        assert np.all(sw >= swi - 1e-10)
        assert np.all(sw <= 1.0 + 1e-10)

    # --- calc_av ---

    def test_calc_av_returns_array_correct_shape(self):
        model = self._make()
        pc = np.linspace(0.0, 1.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert swav.shape == pc.shape

    def test_calc_av_values_bounded(self):
        swi = 0.1
        model = self._make(swi=swi)
        pc = np.linspace(0.0, 1.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert np.all(swav >= swi - 1e-6)
        assert np.all(swav <= 1.0 + 1e-6)

    # --- invalid parameters ---

    def test_invalid_alpha_raises(self):
        with pytest.raises(ValueError):
            VG_DR(alpha=15.0, m=0.5, n=2.0, Pd=0.1, swi=0.1)

    def test_invalid_m_raises(self):
        with pytest.raises(ValueError):
            VG_DR(alpha=1.0, m=20.0, n=2.0, Pd=0.1, swi=0.1)

    def test_invalid_n_raises(self):
        with pytest.raises(ValueError):
            VG_DR(alpha=1.0, m=0.5, n=20.0, Pd=0.1, swi=0.1)

    def test_invalid_pd_raises(self):
        with pytest.raises(ValueError):
            VG_DR(alpha=1.0, m=0.5, n=2.0, Pd=2.0, swi=0.1)

    def test_invalid_swi_raises(self):
        with pytest.raises(ValueError):
            VG_DR(alpha=1.0, m=0.5, n=2.0, Pd=0.1, swi=1.5)


# ===========================================================================
# Bimodal van Genuchten (VG2_DR)
# ===========================================================================

class TestVG2DR:

    def _make(self, alpha1=1.0, m1=0.5, n1=2.0, 
              alpha2=1.0, m2=0.3, n2=1.5,
              w1=0.5, swi=0.1):
        return VG2_DR(alpha1=alpha1, m1=m1, n1=n1, alpha2=alpha2, m2=m2, n2=n2, w1=w1, swi=swi)

    # --- calc ---

    def test_calc_returns_array_correct_shape(self):
        model = self._make()
        pc = np.linspace(0.0, 2.0, 60)
        sw = model.calc(pc)
        assert sw.shape == pc.shape


    def test_calc_sw_bounded_by_swi_and_one(self):
        swi = 0.1
        model = self._make(swi=swi)
        pc = np.linspace(0.0, 2.0, 60)
        sw = model.calc(pc)
        assert np.all(sw >= swi - 1e-10)
        assert np.all(sw <= 1.0 + 1e-10)

    def test_calc_sw_non_increasing(self):
        model = self._make()
        pc = np.linspace(0.0, 2.0, 60)
        sw = model.calc(pc)
        # saturation should be monotonically non-increasing with pressure
        assert np.all(np.diff(sw) <= 1e-10)

    # --- calc_av ---

    def test_calc_av_returns_array_correct_shape(self):
        model = self._make()
        pc = np.linspace(0.0, 2.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert swav.shape == pc.shape

    def test_calc_av_values_bounded(self):
        swi = 0.1
        model = self._make(swi=swi)
        pc = np.linspace(0.0, 2.0, 20)
        swf = model.calc(pc)
        swav = model.calc_av(swf, b=_b_factor(), Pc=pc)
        assert np.all(swav >= swi - 1e-6)
        assert np.all(swav <= 1.0 + 1e-6)

    # --- invalid parameters ---

    def test_invalid_m1_raises(self):
        with pytest.raises(ValueError):
            VG2_DR(alpha1=1.0, m1=15.0, n1=2.0, alpha2=1.0, m2=0.3, n2=1.5, w1=0.5, swi=0.1)

    def test_invalid_n1_raises(self):
        with pytest.raises(ValueError):
            VG2_DR(alpha1=1.0, m1=0.5, n1=0.5, alpha2=1.0, m2=0.3, n2=1.5, w1=0.5, swi=0.1)

    def test_invalid_swi_raises(self):
        with pytest.raises(ValueError):
            VG2_DR(alpha1=1.0, m1=0.5, n1=2.0, alpha2=1.0, m2=0.3, n2=1.5, w1=0.5, swi=1.5)

    def test_invalid_w1_raises(self):
        with pytest.raises(ValueError):
            VG2_DR(alpha1=1.0, m1=0.5, n1=2.0, alpha2=1.0, m2=0.3, n2=1.5, w1=1.5, swi=0.1)
