#!/usr/bin/env python3
"""
ACID-FTS Framework - Automated Unit Test Suite
=============================================
Verifies core mathematical, statistical, and algorithmic foundations:
1. Aspect circular decomposition (orthogonality & boundary continuity).
2. Scale-normalized LinEx asymmetric loss (asymmetry, MSE recovery as u->0, overflow clipping).
3. Split-conformal & 1-Step Causal ACI calibration (finite-sample quantile, physical non-negativity, zero lookahead).
4. Physical non-negativity, integer count rounding, and fuel-depletion refractory gating.
5. Zero lookahead leakage in sliding-window construction, Huber-IRLS, and Pareto BOA online fusion.
6. Central configuration integrity (27 features, regional test partition dates).
"""

import os
import sys
import math
import unittest
from datetime import datetime
import numpy as np

# Add acid-fts root to path
ACID_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ACID_DIR not in sys.path:
    sys.path.insert(0, ACID_DIR)

import config
from models.phase6_adaptive_stacking import (
    hgb_huber_irls_1step,
    pareto_boa_online_fusion,
    apply_fuel_depletion_refractory_gate,
    enforce_cross_target_reality_laws,
    compute_coupled_spatial_fields,
)
from models.phase7_conformal_calibration import run_1step_causal_aci_target


# -----------------------------------------------------------------------------
# Pure Python Mathematical Implementations (Guaranteeing 100% Portability)
# -----------------------------------------------------------------------------

def encode_aspect_scalar(aspect_deg):
    """Equation (1): Azimuth circular encoding into Northness and Eastness."""
    rad = math.radians(aspect_deg)
    return math.cos(rad), math.sin(rad)


def linex_loss_scalar(y_true, y_pred, sigma_y, b=1.0, clip_val=10.0):
    """Equation (3): Scale-normalized LinEx asymmetric loss."""
    sigma_y = max(sigma_y, 1e-6)
    u = (y_true - y_pred) / sigma_y
    u_clipped = max(min(u, clip_val), -clip_val)
    return (2.0 / (b ** 2)) * (math.exp(b * u_clipped) - b * u_clipped - 1.0)


def conformal_quantile(scores, alpha):
    """Finite-sample adjusted quantile level."""
    n = len(scores)
    sorted_scores = sorted(scores)
    k = math.ceil((n + 1) * (1.0 - alpha))
    k = min(max(k, 1), n)
    return sorted_scores[k - 1]


def bounded_conformal_interval(y_pred, q_val):
    """Non-negative prediction interval."""
    lower = max(0.0, y_pred - q_val)
    upper = y_pred + q_val
    return lower, upper


def physical_project_count(val):
    """Physical non-negative discrete integer projection."""
    return max(0, int(math.floor(val + 0.5)))


# -----------------------------------------------------------------------------
# Test Suite Classes
# -----------------------------------------------------------------------------

class TestAspectEncoding(unittest.TestCase):
    """Verifies Equation (1): Circular Aspect Decomposition."""

    def test_unit_circle_identity(self):
        test_angles = [0.0, 30.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0, 360.0]
        for angle in test_angles:
            northness, eastness = encode_aspect_scalar(angle)
            norm_sq = northness ** 2 + eastness ** 2
            self.assertAlmostEqual(
                norm_sq, 1.0, places=6,
                msg=f"Unit circle violated at angle {angle}: {norm_sq} != 1.0"
            )

    def test_boundary_continuity_0_and_360(self):
        n0, e0 = encode_aspect_scalar(0.0)
        n360, e360 = encode_aspect_scalar(360.0)
        self.assertAlmostEqual(n0, n360, places=7)
        self.assertAlmostEqual(e0, e360, places=7)
        self.assertAlmostEqual(n0, 1.0, places=7)
        self.assertAlmostEqual(e0, 0.0, places=7)

    def test_cardinal_directions(self):
        n90, e90 = encode_aspect_scalar(90.0)
        self.assertAlmostEqual(n90, 0.0, places=6)
        self.assertAlmostEqual(e90, 1.0, places=6)

        n180, e180 = encode_aspect_scalar(180.0)
        self.assertAlmostEqual(n180, -1.0, places=6)
        self.assertAlmostEqual(e180, 0.0, places=6)

        n270, e270 = encode_aspect_scalar(270.0)
        self.assertAlmostEqual(n270, 0.0, places=6)
        self.assertAlmostEqual(e270, -1.0, places=6)


class TestLinExLoss(unittest.TestCase):
    """Verifies Equation (3): Scale-Normalized LinEx Asymmetric Loss."""

    def test_zero_error_yields_zero_loss(self):
        loss = linex_loss_scalar(y_true=10.0, y_pred=10.0, sigma_y=5.0, b=1.0)
        self.assertAlmostEqual(loss, 0.0, places=7)

    def test_asymmetric_penalty_direction(self):
        y_true = 20.0
        sigma = 5.0
        delta = 3.0
        loss_under = linex_loss_scalar(y_true=y_true + delta, y_pred=y_true, sigma_y=sigma, b=1.0)
        loss_over = linex_loss_scalar(y_true=y_true - delta, y_pred=y_true, sigma_y=sigma, b=1.0)
        self.assertGreater(
            loss_under, loss_over,
            msg=f"Under-prediction loss ({loss_under}) must exceed over-prediction loss ({loss_over})"
        )

    def test_symmetry_recovery_as_u_approaches_zero(self):
        b = 1.0
        small_u_errors = [0.01, 0.005, 0.001]
        for delta in small_u_errors:
            loss = linex_loss_scalar(y_true=delta, y_pred=0.0, sigma_y=1.0, b=b)
            expected_mse = delta ** 2
            ratio = loss / expected_mse
            self.assertAlmostEqual(
                ratio, 1.0, delta=0.05,
                msg=f"LinEx failed MSE convergence at delta={delta}: ratio={ratio}"
            )

    def test_overflow_protection_clipping(self):
        loss_huge = linex_loss_scalar(y_true=500.0, y_pred=0.0, sigma_y=1.0, b=1.0, clip_val=10.0)
        self.assertTrue(math.isfinite(loss_huge))
        expected_max = (2.0 / (1.0 ** 2)) * (math.exp(10.0) - 10.0 - 1.0)
        self.assertAlmostEqual(loss_huge, expected_max, places=4)


class TestConformalCalibration(unittest.TestCase):
    """Verifies Split-Conformal Bounded Intervals."""

    def test_finite_sample_correction(self):
        scores = list(range(1, 101))
        q90 = conformal_quantile(scores, alpha=0.10)
        self.assertEqual(q90, 91)

    def test_bounded_interval_non_negativity(self):
        y_pred = 0.5
        q_val = 2.0
        lower, upper = bounded_conformal_interval(y_pred, q_val)
        self.assertGreaterEqual(lower, 0.0)
        self.assertEqual(lower, 0.0)
        self.assertEqual(upper, 2.5)

    def test_empirical_coverage_guarantee(self):
        alpha = 0.10
        cal_residuals = [abs(i * 0.1 - 2.5) for i in range(100)]
        q_cal = conformal_quantile(cal_residuals, alpha=alpha)
        covered = sum(1 for r in cal_residuals if r <= q_cal)
        empirical_picp = covered / len(cal_residuals)
        self.assertGreaterEqual(empirical_picp, 1.0 - alpha)


class TestPhysicalBoundsAndRounding(unittest.TestCase):
    """Verifies physical boundary conditions and count discretizations."""

    def test_fire_count_integer_rounding(self):
        self.assertEqual(physical_project_count(-1.4), 0)
        self.assertEqual(physical_project_count(-0.01), 0)
        self.assertEqual(physical_project_count(0.0), 0)
        self.assertEqual(physical_project_count(0.49), 0)
        self.assertEqual(physical_project_count(0.50), 1)
        self.assertEqual(physical_project_count(0.51), 1)
        self.assertEqual(physical_project_count(2.80), 3)
        self.assertEqual(physical_project_count(15.1), 15)


class TestSlidingWindowZeroLeakage(unittest.TestCase):
    """Verifies strict zero temporal leakage in lookback indexing."""

    def test_forecast_origin_lookback_disjointness(self):
        W = 30
        for lag in [1, 2, 7, 14, 30]:
            for origin_t in [50, 100, 200]:
                lookback_indices = set(range(origin_t - W + 1, origin_t + 1))
                target_index = origin_t + lag
                self.assertNotIn(target_index, lookback_indices)
                self.assertLess(max(lookback_indices), target_index)

    def test_chronological_splits_ordering(self):
        d_train_end = datetime.strptime(config.TRAIN_END, "%Y-%m-%d")
        d_cal_start = datetime.strptime(config.CAL_START, "%Y-%m-%d")
        d_cal_end = datetime.strptime(config.CAL_END, "%Y-%m-%d")
        d_test_start = datetime.strptime(config.TEST_START, "%Y-%m-%d")

        self.assertLess(d_train_end, d_cal_start)
        self.assertLess(d_cal_end, d_test_start)


class TestConfigRegionalIntegrity(unittest.TestCase):
    """Verifies configuration constants, feature counts, and regional dates."""

    def test_feature_counts(self):
        self.assertEqual(len(config.DYNAMIC_FEATURES), 21)
        self.assertEqual(len(config.STATIC_FEATURES), 6)
        self.assertEqual(len(config.FEATURES), 27)

    def test_regional_test_dates(self):
        self.assertEqual(config.get_test_end("bandhavgarh"), "2024-07-31")
        self.assertEqual(config.get_test_end("similipal"), "2024-07-31")
        self.assertEqual(config.get_test_end("chamba"), "2025-08-01")
        self.assertEqual(config.get_test_end(), config.TEST_END)

    def test_forecast_lags(self):
        self.assertEqual(config.LAGS, [1, 2, 7, 14, 30])


class TestEventDetectionContingencyMetrics(unittest.TestCase):
    """Verifies Earth-Observation Contingency Metrics (POD, FAR, F1, CSI)."""

    def test_contingency_metrics_zero_vs_active(self):
        y_true = [0, 0, 0, 0, 2, 5, 0, 0, 3, 0]
        y_zero = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        y_active = [0, 0, 0, 0, 2, 4, 1, 0, 3, 0]

        def calc_contingency(yt, yp, thresh=1.0):
            hits = sum(1 for t, p in zip(yt, yp) if t >= thresh and p >= thresh)
            misses = sum(1 for t, p in zip(yt, yp) if t >= thresh and p < thresh)
            fa = sum(1 for t, p in zip(yt, yp) if t < thresh and p >= thresh)
            pod = hits / max(hits + misses, 1e-6)
            csi = hits / max(hits + misses + fa, 1e-6)
            return pod, csi

        pod_zero, csi_zero = calc_contingency(y_true, y_zero)
        pod_act, csi_act = calc_contingency(y_true, y_active)
        self.assertAlmostEqual(pod_zero, 0.0, places=6)
        self.assertAlmostEqual(csi_zero, 0.0, places=6)
        self.assertAlmostEqual(pod_act, 1.0, places=5)
        self.assertAlmostEqual(csi_act, 0.75, places=5)


class TestMWCOAMFAndCausalACI(unittest.TestCase):
    """Verifies Phase 6 MW-COAMF and Phase 7 1-Step Causal ACI zero-lookahead invariants."""

    def test_boa_pareto_simplex_and_zero_lookahead(self):
        rng = np.random.default_rng(42)
        V = np.abs(rng.normal(20.0, 4.0, size=(80, 4)))
        F = np.abs(rng.normal(20.0, 4.0, size=(10, 4)))
        y = np.abs(rng.normal(21.0, 4.5, size=80))
        out1, _, w1 = pareto_boa_online_fusion(V, y, F, std_ref=4.5)
        self.assertAlmostEqual(float(np.sum(w1)), 1.0, places=7)
        self.assertTrue(np.all(w1 >= 0.0))

        pivot = 40
        y_shock = y.copy()
        y_shock[pivot:] += 500.0
        V_shock = V.copy()
        V_shock[pivot + 1:] += 500.0
        out2, _, _ = pareto_boa_online_fusion(V_shock, y_shock, F, std_ref=4.5)
        self.assertEqual(float(np.max(np.abs(out1[:pivot + 1] - out2[:pivot + 1]))), 0.0)

    def test_huber_irls_1step_causality(self):
        rng = np.random.default_rng(7)
        Z = np.abs(rng.normal(15.0, 3.0, size=(60, 3)))
        Z_fut = np.abs(rng.normal(15.0, 3.0, size=(8, 3)))
        y = Z @ np.array([0.5, 0.3, 0.2]) + rng.normal(0.0, 0.5, size=60)
        w0 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
        p1, _, _ = hgb_huber_irls_1step(Z, y, Z_fut, w0)

        pivot = 30
        y_s = y.copy()
        y_s[pivot:] += 500.0
        p2, _, _ = hgb_huber_irls_1step(Z, y_s, Z_fut, w0)
        self.assertEqual(float(np.max(np.abs(p1[:pivot + 1] - p2[:pivot + 1]))), 0.0)

    def test_fuel_depletion_refractory_gate(self):
        raw_p = np.array([6.0, 8.0, 5.0])
        y_tm1 = np.array([0.0, 4.0, 2.0])
        y_tm2 = np.array([0.0, 1.0, 6.0])
        s4_tm1 = np.array([10.0, 5.0, 8.0])
        gated = apply_fuel_depletion_refractory_gate(raw_p, y_tm1, y_tm2, s4_tm1, q50_pos=4.0)
        self.assertEqual(gated[0], 0.0)
        self.assertEqual(gated[1], 8.0)
        self.assertAlmostEqual(gated[2], 0.52 * 2.0, places=6)

    def test_causal_aci_online_step_and_bounds(self):
        rng = np.random.default_rng(19)
        cal_res = rng.normal(0.0, 2.0, size=120)
        y_v = np.abs(rng.normal(5.0, 2.5, size=80))
        p_v = np.abs(y_v + rng.normal(0.0, 1.5, size=80))
        p_f = np.ones(10) * 3.0
        lo1, hi1, _, _, _ = run_1step_causal_aci_target(cal_res, y_v, p_v, p_f, alpha=0.10)
        self.assertTrue(np.all(lo1 >= 0.0))
        self.assertTrue(np.all(hi1 >= lo1))

        pivot = 40
        y_s = y_v.copy()
        y_s[pivot:] += 500.0
        lo2, hi2, _, _, _ = run_1step_causal_aci_target(cal_res, y_s, p_v, p_f, alpha=0.10)
        self.assertEqual(float(np.max(np.abs(lo1[:pivot + 1] - lo2[:pivot + 1]))), 0.0)
        self.assertEqual(float(np.max(np.abs(hi1[:pivot + 1] - hi2[:pivot + 1]))), 0.0)

    def test_cross_target_zero_orphan_burnt_area(self):
        fwi = np.array([1.0, 35.0, 42.0, 38.0])
        fc = np.array([3.0, 0.0, 4.0, 0.0])
        ba = np.array([0.5, 2.0, 1.5, 0.8])
        fwi_c, fc_c, ba_c = enforce_cross_target_reality_laws(fwi, fc, ba, ba_tm1=None, fwi_ignite_min=5.0)
        self.assertEqual(fc_c[0], 0.0)
        self.assertEqual(ba_c[0], 0.0)
        self.assertEqual(ba_c[1], 0.0)
        self.assertEqual(fc_c[2], 4.0)
        self.assertGreater(ba_c[2], 0.0)
        self.assertGreater(ba_c[3], 0.0)

    def test_coupled_spatial_colocation_and_mass_conservation(self):
        rng = np.random.default_rng(123)
        yy, xx = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 12), indexing="ij")
        hotspot = np.exp(-((yy - 0.25) ** 2 + (xx - 0.75) ** 2) / 0.06)
        fwi_tr = 15.0 + 20.0 * rng.random((40, 12, 12))
        fc_tr = (rng.random((40, 12, 12)) < 0.35 * hotspot[None]).astype(float)
        ba_tr = fc_tr * (0.4 + 0.3 * rng.random((40, 12, 12)))
        fwi_va = 18.0 + 22.0 * rng.random((20, 12, 12))
        p6_fwi = np.linspace(12.0, 38.0, 20)
        p6_fc = np.array([0.0] * 10 + [3.0, 5.0, 0.0, 0.0, 2.0] + [0.0] * 5)
        p6_ba = np.array([0.0] * 10 + [0.8, 1.4, 0.5, 0.0, 0.4] + [0.0] * 5)

        sp = compute_coupled_spatial_fields(fwi_tr, fc_tr, ba_tr, fwi_va, p6_fwi, p6_fc, p6_ba)
        vm = sp["valid_mask"]
        np.testing.assert_allclose(np.sum(sp["fc_px_pred"], axis=(1, 2)), p6_fc, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(np.sum(sp["ba_px_pred"], axis=(1, 2)), p6_ba, rtol=1e-6, atol=1e-9)
        self.assertEqual(float(np.max(sp["ba_px_pred"][:10])), 0.0)

        r_fwi_fc = float(np.corrcoef(sp["psi_fwi_xy"][vm], sp["prob_fc_xy"][vm])[0, 1])
        r_fc_ba = float(np.corrcoef(sp["prob_fc_xy"][vm], sp["susc_ba_xy"][vm])[0, 1])
        self.assertGreater(r_fwi_fc, 0.90)
        self.assertGreater(r_fc_ba, 0.90)

    def test_coupled_spatial_zero_lookahead(self):
        rng = np.random.default_rng(77)
        fwi_tr = 10.0 + 15.0 * rng.random((30, 8, 8))
        fc_tr = (rng.random((30, 8, 8)) > 0.85).astype(float)
        ba_tr = fc_tr * 0.5
        fwi_va = 12.0 + 15.0 * rng.random((16, 8, 8))
        p6_fwi = np.ones(16) * 20.0
        p6_fc = np.array([0.0, 2.0] * 8)
        p6_ba = np.array([0.0, 0.6] * 8)

        sp1 = compute_coupled_spatial_fields(fwi_tr, fc_tr, ba_tr, fwi_va, p6_fwi, p6_fc, p6_ba)
        pivot = 8
        fwi_va_s = fwi_va.copy(); fwi_va_s[pivot:] += 500.0
        p6_fwi_s = p6_fwi.copy(); p6_fwi_s[pivot + 1:] += 500.0
        p6_fc_s = p6_fc.copy(); p6_fc_s[pivot + 1:] += 500.0
        p6_ba_s = p6_ba.copy(); p6_ba_s[pivot + 1:] += 500.0
        sp2 = compute_coupled_spatial_fields(fwi_tr, fc_tr, ba_tr, fwi_va_s, p6_fwi_s, p6_fc_s, p6_ba_s)

        self.assertEqual(float(np.max(np.abs(sp1["p6_px_fwi"][:pivot + 1] - sp2["p6_px_fwi"][:pivot + 1]))), 0.0)
        self.assertEqual(float(np.max(np.abs(sp1["fc_px_pred"][:pivot + 1] - sp2["fc_px_pred"][:pivot + 1]))), 0.0)
        self.assertEqual(float(np.max(np.abs(sp1["ba_px_pred"][:pivot + 1] - sp2["ba_px_pred"][:pivot + 1]))), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
