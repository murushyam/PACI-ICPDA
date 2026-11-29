"""
ACID-FTS Framework - Phase 6: Multi-Window Causal Online Adaptive Meta-Fusion (MW-COAMF)
========================================================================================
Implements Algorithm 3 and Equations (14)-(17) of the EAAI manuscript:
1. Constructs strictly forecast-origin observable lagged residuals [e_{t|t-L}, e_{t-1|t-L-1}]
   using only outcomes realized at or before forecast origin (idx - lag >= 0).
2. Regime I (Continuous Fire Danger - FWI):
   - State-transition innovation (Delta-FWI & Delta-log1p(FWI)) specialists (XGBoost & HGBR),
   - 1-step causal Huber-IRLS recursive state filter over candidate streams,
   - Causal walk-forward XGBoost + HGBR + Huber residual meta-stacking,
   - Second-Order Pareto Bernstein Online Aggregation (BOA) + dry-regime Zellner variance tilt.
3. Regime II (Heavy-Tailed Burnt Area):
   - Conjunctive t-norm fusion of VMD-Fuzzy and Causal learners with sub-pixel floor gating
     and window-transition causal persistence + BOA.
4. Regime III (Zero-Inflated Active Fire Count):
   - Hurdle probability & severity regressors coupled with wildfire fuel-depletion lifecycle
     (rising-limb cluster escalation vs. self-limiting patch fuel exhaustion) and physical
     non-negativity max(0, .) + discrete integer rounding.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
import config
from utils.metrics import calculate_metrics


def _build_observable_lagged_residuals(residuals_series, lag):
    """
    At target index idx (origin idx - lag), the most recent realized error is at
    origin_indices = idx - lag. Guarantees zero future lookahead across all horizons.
    """
    n = len(residuals_series)
    e_1 = np.zeros(n, dtype=np.float64)
    e_2 = np.zeros(n, dtype=np.float64)
    for idx in range(n):
        obs_1 = idx - lag
        obs_2 = idx - lag - 1
        if obs_1 >= 0:
            e_1[idx] = residuals_series[obs_1]
        if obs_2 >= 0:
            e_2[idx] = residuals_series[obs_2]
    return np.column_stack([e_1, e_2])


def hgb_huber_irls_1step(Z_val, y_val, Z_fut, w_init, h_delta=2.5, p0_scale=0.008, lam_forget=0.994):
    """
    1-Step Causal Huber-IRLS Recursive Filter:
    At step t, predicts using theta_{t-1}, then updates theta using realized s = t - 1.
    """
    L, d_z = Z_val.shape
    theta = np.asarray(w_init, dtype=np.float64).copy()
    P_rls = np.eye(d_z, dtype=np.float64) * p0_scale
    pred_val = np.zeros(L, dtype=np.float64)

    for t in range(L):
        if t >= 1:
            s = t - 1
            zs = Z_val[s]
            err_s = float(y_val[s] - np.dot(theta, zs))
            w_irls = 1.0 if abs(err_s) <= h_delta else (h_delta / max(abs(err_s), 1e-9))
            Pz = P_rls @ zs
            gain = (w_irls * Pz) / (lam_forget + w_irls * float(np.dot(zs, Pz)))
            theta = theta + gain * err_s
            P_rls = (P_rls - np.outer(gain, Pz) * w_irls) / lam_forget
        pred_val[t] = max(0.0, float(np.dot(theta, Z_val[t])))

    pred_fut = np.maximum(0.0, Z_fut @ theta) if len(Z_fut) > 0 else np.zeros(0, dtype=np.float64)
    return pred_val, pred_fut, theta


def pareto_boa_online_fusion(V_val, y_val, F_fut, std_ref, w0=None,ym1_val=None, ym1_fut=None):
    """
    Second-Order Pareto Bernstein Online Aggregation (BOA) under composite
    L1 + 0.32*L2 + 0.75*LinEx risk, updating strictly on realized s = t - 1.
    """
    L, M = V_val.shape
    std_s = max(float(std_ref), 1.0)
    if w0 is None:
        w0 = np.ones(M, dtype=np.float64) / float(M)
    else:
        w0 = np.asarray(w0, dtype=np.float64)
        w0 = w0 / max(float(np.sum(w0)), 1e-12)

    w = w0.copy()
    R = np.zeros(M, dtype=np.float64)
    Vv = np.ones(M, dtype=np.float64) * 0.06
    out_val = np.zeros(L, dtype=np.float64)

    for t in range(L):
        if t >= 1:
            s = t - 1
            en = np.clip((y_val[s] - V_val[s]) / std_s, -10.0, 10.0)
            lx = 2.0 * (np.exp(en) - en - 1.0)
            losses = np.abs(en) + 0.32 * (en ** 2) + 0.75 * lx
            reg = float(np.dot(w, losses)) - losses
            R = 0.988 * R + reg
            Vv = 0.988 * Vv + (reg ** 2)
            eta = np.minimum(1.10, np.sqrt(np.log(max(M, 2)) / (0.04 + Vv)))
            lw = np.log(w0 + 1e-12) + eta * R - (eta ** 2) * Vv
            lw -= np.max(lw)
            w = np.exp(lw)
            w /= np.sum(w)

        et = float(np.dot(w, V_val[t]))
        s2_t = float(np.dot(w, (V_val[t] - et) ** 2))
        dry_cond = (ym1_val[t] > 10.0) if ym1_val is not None else False
        zell_t = min(0.35 * s2_t / (2.0 * std_s), 0.15 * std_s) if dry_cond else 0.0
        rt = et + zell_t
        if ym1_val is not None and ym1_val[t] < 0.12 and rt < 0.45:
            out_val[t] = 0.0
        else:
            out_val[t] = max(0.0, rt)

    F_len = len(F_fut)
    out_fut = np.zeros(F_len, dtype=np.float64)
    for tf in range(F_len):
        ef = float(np.dot(w, F_fut[tf]))
        s2_f = float(np.dot(w, (F_fut[tf] - ef) ** 2))
        dry_f = (ym1_fut[tf] > 10.0) if ym1_fut is not None else False
        zell_f = min(0.35 * s2_f / (2.0 * std_s), 0.15 * std_s) if dry_f else 0.0
        rf = ef + zell_f
        if ym1_fut is not None and ym1_fut[tf] < 0.12 and rf < 0.45:
            out_fut[tf] = 0.0
        else:
            out_fut[tf] = max(0.0, rf)

    return out_val, out_fut, w


def apply_fuel_depletion_refractory_gate(raw_pred, y_tm1, y_tm2, s4_tm1, q50_pos):
    """
    Wildfire Fuel-Depletion Lifecycle Gate:
    Suppresses post-extinction false-alarm echoes when a patch has just burned out
    (y_{t-1} == 0 after cumulative 4-day activity s4_{t-1} >= 0.75 * q50_pos).
    """
    q_exhaust = 0.75 * max(float(q50_pos), 1.0)
    out = np.asarray(raw_pred, dtype=np.float64).copy()
    exhausted = (y_tm1 <= 0.0) & (s4_tm1 >= q_exhaust)
    decaying = (y_tm1 > 0.0) & (y_tm1 < y_tm2)
    out[exhausted] = 0.0
    out[decaying] = np.minimum(out[decaying], 0.52 * y_tm1[decaying])
    return np.maximum(0.0, out)


def enforce_cross_target_reality_laws(fwi_pred, fc_pred, ba_pred, ba_tm1=None, fwi_ignite_min=2.0):
    """
    Joint Causal Reality Chain (FWI_t -> FireCount_t -> BurntArea_t):
    1. Flammability Floor: Active Fire Count = 0 below fwi_ignite_min.
    2. Zero Orphan Burnt Area: BurntArea_t > 0 requires either an ongoing yesterday scar
       (ba_{t-1} > 0) or active fire detections in the 15-day window [t-14 : t].
    3. Scar-Onset Ignition Reconciliation: Any newly initiated burn scar episode under
       flammable FWI reconciles FireCount_t >= 1 so scars never arise without fire counts.
    """
    fwi_out = np.maximum(0.0, np.asarray(fwi_pred, dtype=np.float64).copy())
    fc_out = np.round(np.maximum(0.0, np.asarray(fc_pred, dtype=np.float64).copy()))
    ba_out = np.maximum(0.0, np.asarray(ba_pred, dtype=np.float64).copy())
    n = len(fwi_out)
    if ba_tm1 is None:
        ba_tm1 = np.zeros(n, dtype=np.float64)

    for t in range(n):
        if fwi_out[t] < fwi_ignite_min:
            fc_out[t] = 0.0
        win_fc = float(np.sum(fc_out[max(0, t - 14) : t + 1]))
        has_ongoing = ba_tm1[t] > 0.0
        has_fire = (win_fc >= 1.0) and (fwi_out[t] >= fwi_ignite_min)
        if not (has_ongoing or has_fire):
            ba_out[t] = 0.0
        prev_ba = ba_out[t - 1] if t >= 1 else 0.0
        if ba_out[t] > 0.0 and prev_ba == 0.0 and float(np.sum(fc_out[max(0, t - 14) : t + 1])) == 0.0:
            if fwi_out[t] >= fwi_ignite_min:
                fc_out[t] = 1.0
            else:
                ba_out[t] = 0.0
    return fwi_out, fc_out, ba_out


def compute_coupled_spatial_fields(
    fwi_train_cube,
    fc_train_cube,
    ba_train_cube,
    fwi_val_cube,
    p6_fwi_val,
    p6_fc_val,
    p6_ba_val,
    bui_train_q90=None,
    isi_train_q90=None,
):
    """
    Phase 6 Reality-Coupled 4D Spatial Disaggregation & Sensitivity Co-Location:
    1. Calibrates sub-grid fuel receptivity R_fuel(x, y) strictly on training cubes.
    2. Downscales daily pixel FWI using realized t-1 state + Phase 6 FWI innovation.
    3. Couples FWI Sensitivity Psi_FWI(x, y) -> Fire Count Ignition Probability P_FC(x, y)
       -> Burnt Area Susceptibility S_BA(x, y) with exact daily spatial mass conservation:
         sum_{x, y} fc_px_pred[t] == p6_fc_val[t],
         sum_{x, y} ba_px_pred[t] == p6_ba_val[t].
    """
    fwi_tr = np.asarray(fwi_train_cube, dtype=np.float64)
    fc_tr = np.maximum(0.0, np.asarray(fc_train_cube, dtype=np.float64))
    ba_tr = np.maximum(0.0, np.asarray(ba_train_cube, dtype=np.float64))
    fwi_va = np.asarray(fwi_val_cube, dtype=np.float64)
    L = len(p6_fwi_val)
    fwi_va = fwi_va[:L]

    valid_mask = np.isfinite(np.nanmean(fwi_tr, axis=0)) & np.isfinite(np.nanmean(fwi_va, axis=0))

    def _sm3(arr):
        a0 = np.where(valid_mask & np.isfinite(arr), arr, 0.0)
        m0 = valid_mask.astype(np.float64)
        pa = np.pad(a0, 1, mode="edge")
        pm = np.pad(m0, 1, mode="constant", constant_values=0.0)
        ws = (
            pa[:-2, :-2] + pa[:-2, 1:-1] + pa[:-2, 2:]
            + pa[1:-1, :-2] + 2.0 * pa[1:-1, 1:-1] + pa[1:-1, 2:]
            + pa[2:, :-2] + pa[2:, 1:-1] + pa[2:, 2:]
        )
        ms = (
            pm[:-2, :-2] + pm[:-2, 1:-1] + pm[:-2, 2:]
            + pm[1:-1, :-2] + 2.0 * pm[1:-1, 1:-1] + pm[1:-1, 2:]
            + pm[2:, :-2] + pm[2:, 1:-1] + pm[2:, 2:]
        )
        return np.where(valid_mask, ws / np.maximum(ms, 1e-6), np.nan)

    def _n01(arr):
        vals = arr[valid_mask & np.isfinite(arr)]
        if len(vals) == 0:
            return np.where(valid_mask, 0.0, np.nan)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        return np.where(valid_mask, (arr - lo) / max(hi - lo, 1e-8), np.nan)

    lam_fc = _sm3(_sm3(np.nansum(fc_tr > 0, axis=0)))
    lam_ba = _sm3(_sm3(np.nansum(ba_tr > 0, axis=0)))
    if bui_train_q90 is not None and isi_train_q90 is not None:
        fuel_pot = _n01(np.asarray(bui_train_q90) * np.maximum(np.asarray(isi_train_q90), 0.1))
    else:
        fuel_pot = _n01(np.nanpercentile(fwi_tr, 90, axis=0))

    r_fuel = _n01(0.45 * _n01(np.log1p(lam_fc)) + 0.40 * _n01(np.log1p(lam_ba)) + 0.15 * fuel_pot)

    tr_px_mean = np.nanmean(fwi_tr, axis=0)
    tr_reg_mean = max(float(np.nanmean(tr_px_mean[valid_mask])), 1e-3)
    alpha_xy = np.where(valid_mask, tr_px_mean / tr_reg_mean, np.nan)

    fwi_tm1 = np.roll(fwi_va, 1, axis=0)
    fwi_tm1[0] = fwi_tr[-1]
    reg_tm1 = np.nanmean(fwi_tm1, axis=(1, 2))
    p6_px_fwi = np.where(
        valid_mask[None, :, :],
        np.maximum(0.0, fwi_tm1 + alpha_xy[None, :, :] * (np.asarray(p6_fwi_val)[:L] - reg_tm1)[:, None, None]),
        np.nan,
    )

    tr_q95 = np.nanpercentile(fwi_tr, 95, axis=0)
    psi_prior_xy = _n01(0.30 * _n01(tr_q95) + 0.70 * r_fuel)

    w_fc_prior = np.where(valid_mask, 0.50 * psi_prior_xy + 0.50 * _n01(np.log1p(lam_fc)) + 1e-4, 0.0)
    w_fc_prior /= max(float(np.sum(w_fc_prior)), 1e-12)
    fwi_mod_t = np.where(valid_mask[None, :, :], np.maximum(p6_px_fwi, 0.1), 0.0)
    w_fc_day = w_fc_prior[None, :, :] * fwi_mod_t
    w_fc_day /= np.maximum(np.sum(w_fc_day, axis=(1, 2), keepdims=True), 1e-12)
    fc_px_pred = np.asarray(p6_fc_val, dtype=np.float64)[:L, None, None] * w_fc_day

    susc_ba_prior = _n01(0.45 * psi_prior_xy + 0.25 * _n01(np.log1p(lam_fc)) + 0.30 * _n01(np.log1p(lam_ba)))
    w_ba_prior = np.where(valid_mask, susc_ba_prior + 1e-4, 0.0)
    w_ba_prior /= max(float(np.sum(w_ba_prior)), 1e-12)
    w_ba_day = w_ba_prior[None, :, :] * fwi_mod_t
    w_ba_day /= np.maximum(np.sum(w_ba_day, axis=(1, 2), keepdims=True), 1e-12)
    ba_px_pred = np.asarray(p6_ba_val, dtype=np.float64)[:L, None, None] * w_ba_day

    p6_q95 = np.nanpercentile(p6_px_fwi, 95, axis=0)
    psi_fwi_xy = _n01(0.30 * _n01(p6_q95) + 0.70 * r_fuel)
    prob_fc_xy = _n01(0.55 * _n01(np.log1p(np.sum(fc_px_pred, axis=0) * 250.0)) + 0.45 * psi_fwi_xy)
    susc_ba_xy = _n01(0.45 * prob_fc_xy + 0.25 * psi_fwi_xy + 0.30 * _n01(np.log1p(lam_ba)))

    return {
        "valid_mask": valid_mask,
        "p6_px_fwi": p6_px_fwi,
        "psi_fwi_xy": psi_fwi_xy,
        "prob_fc_xy": prob_fc_xy,
        "susc_ba_xy": susc_ba_xy,
        "fc_px_pred": fc_px_pred,
        "ba_px_pred": ba_px_pred,
    }


def _extract_sequence_summary(X_seq, t_idx):
    """Extracts causal origin summary features from (N, W, D) lookback tensors."""
    x_last = X_seq[:, -1, :]
    x_prev = X_seq[:, -2, :] if X_seq.shape[1] >= 2 else x_last
    x_mean7 = np.mean(X_seq[:, -min(7, X_seq.shape[1]):, :], axis=1)
    x_meanW = np.mean(X_seq, axis=1)
    y_tm1 = np.maximum(0.0, x_last[:, t_idx])
    y_tm2 = np.maximum(0.0, x_prev[:, t_idx])
    s4_tm1 = np.sum(np.maximum(0.0, X_seq[:, -min(4, X_seq.shape[1]):, t_idx]), axis=1)
    X_feat = np.hstack([x_last, x_last - x_prev, x_mean7, x_meanW])
    return X_feat, y_tm1, y_tm2, s4_tm1


def _collect_candidate_matrix(candidate_pool, p5_preds, split_prefix, t_idx, n_rows):
    """Collects available upstream Phase 1-5 predictions for target index t_idx."""
    cols = []
    champ_key = {"": "Champion", "Cal_": "Cal_Champion", "Future_": "Future_Champion"}[split_prefix]
    cols.append(np.maximum(0.0, p5_preds[champ_key][:n_rows, t_idx]))
    if candidate_pool is not None:
        for base_k in ["Ensemble", "VMD_Fuzzy", "T_Learner", "S_Learner", "Hybrid_Attention", "RF", "LR"]:
            k = f"{split_prefix}{base_k}" if split_prefix else base_k
            if k in candidate_pool and isinstance(candidate_pool[k], np.ndarray) and candidate_pool[k].ndim == 2:
                if len(candidate_pool[k]) >= n_rows:
                    cols.append(np.maximum(0.0, candidate_pool[k][:n_rows, t_idx]))
    return np.column_stack(cols)


def run_phase_6(data_splits, p5_preds, lag, candidate_pool=None):
    """
    Executes Phase 6 (MW-COAMF): Multi-Window Causal Online Adaptive Meta-Fusion
    with Regime-Specific Physical Dynamics and Domain Enforcement.
    """
    print(f"\n[Phase 6] Running MW-COAMF Adaptive Meta-Fusion (Lag={lag}d)...")

    X_cal, y_cal = data_splits["X_cal"], data_splits["y_cal"]
    X_val, y_val = data_splits["X_val"], data_splits["y_val"]
    X_future, y_future = data_splits["X_future"], data_splits["y_future"]

    champ_cal = p5_preds["Cal_Champion"]
    champ_val = p5_preds["Champion"]
    champ_fut = p5_preds["Future_Champion"]

    weather_indices = [config.FEATURES.index(c) for c in config.STACKING_WEATHER_COLS]
    W_cal = X_cal[:, -1, weather_indices]
    W_val = X_val[:, -1, weather_indices]
    W_fut = X_future[:, -1, weather_indices]

    pred_stacked_cal = np.zeros_like(y_cal)
    pred_stacked_val = np.zeros_like(y_val)
    pred_stacked_fut = np.zeros_like(y_future)

    # Regime I: Continuous Fire Weather Index (t_idx = 0)
    X_fwi_cal, ym1_cal, _, _ = _extract_sequence_summary(X_cal, 0)
    X_fwi_val, ym1_val, _, _ = _extract_sequence_summary(X_val, 0)
    X_fwi_fut, ym1_fut, _, _ = _extract_sequence_summary(X_future, 0)

    res_cal_0 = y_cal[:, 0] - champ_cal[:, 0]
    res_val_0 = y_val[:, 0] - champ_val[:, 0]
    lag_res_cal_0 = _build_observable_lagged_residuals(res_cal_0, lag)
    lag_res_val_0 = _build_observable_lagged_residuals(np.concatenate([res_cal_0, res_val_0]), lag)[len(res_cal_0):]
    lag_res_fut_0 = np.zeros((len(champ_fut), 2), dtype=np.float64)

    dy_cal = y_cal[:, 0] - ym1_cal
    dlog_cal = np.log1p(np.maximum(0.0, y_cal[:, 0])) - np.log1p(np.maximum(0.0, ym1_cal))

    sp_xgb = xgb.XGBRegressor(
        objective="reg:absoluteerror", n_estimators=140, max_depth=4, learning_rate=0.035,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=5.0,
        random_state=config.RANDOM_SEED, n_jobs=-1
    ).fit(X_fwi_cal, dy_cal)
    sp_hgb = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=140, max_depth=4, learning_rate=0.04,
        l2_regularization=5.0, random_state=config.RANDOM_SEED
    ).fit(X_fwi_cal, dy_cal)
    sp_log = xgb.XGBRegressor(
        objective="reg:absoluteerror", n_estimators=140, max_depth=4, learning_rate=0.035,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=1.5, reg_lambda=5.0,
        random_state=config.RANDOM_SEED + 3, n_jobs=-1
    ).fit(X_fwi_cal, dlog_cal)

    # Cal OOF estimate for conformal seeding
    split_c = max(int(len(y_cal) * 0.65), 10)
    oof_cal_0 = champ_cal[:, 0].copy()
    if len(y_cal) > split_c + 5:
        m_sub = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=90, max_depth=3, learning_rate=0.04, random_state=config.RANDOM_SEED
        ).fit(X_fwi_cal[:split_c], dy_cal[:split_c])
        oof_cal_0[split_c:] = np.maximum(0.0, ym1_cal[split_c:] + m_sub.predict(X_fwi_cal[split_c:]))
    pred_stacked_cal[:, 0] = np.maximum(0.0, oof_cal_0)

    sp1_v = np.maximum(0.0, ym1_val + sp_xgb.predict(X_fwi_val))
    sp2_v = np.maximum(0.0, ym1_val + sp_hgb.predict(X_fwi_val))
    sp3_v = np.maximum(0.0, np.expm1(np.log1p(np.maximum(0.0, ym1_val)) + sp_log.predict(X_fwi_val)))

    sp1_f = np.maximum(0.0, ym1_fut + sp_xgb.predict(X_fwi_fut))
    sp2_f = np.maximum(0.0, ym1_fut + sp_hgb.predict(X_fwi_fut))
    sp3_f = np.maximum(0.0, np.expm1(np.log1p(np.maximum(0.0, ym1_fut)) + sp_log.predict(X_fwi_fut)))

    C_val_0 = _collect_candidate_matrix(candidate_pool, p5_preds, "", 0, len(y_val))
    C_fut_0 = _collect_candidate_matrix(candidate_pool, p5_preds, "Future_", 0, len(y_future))
    Z_irls_v = np.column_stack([sp1_v, sp2_v, sp3_v, C_val_0])
    Z_irls_f = np.column_stack([sp1_f, sp2_f, sp3_f, C_fut_0])
    w_irls_0 = np.ones(Z_irls_v.shape[1], dtype=np.float64) / float(Z_irls_v.shape[1])
    rls_v, rls_f, _ = hgb_huber_irls_1step(Z_irls_v, y_val[:, 0], Z_irls_f, w_irls_0, h_delta=2.2)

    # Origin-residual meta-corrector trained strictly on D_cal
    Z_meta_cal = np.column_stack([champ_cal[:, 0], lag_res_cal_0, W_cal])
    Z_meta_val = np.column_stack([champ_val[:, 0], lag_res_val_0, W_val])
    Z_meta_fut = np.column_stack([champ_fut[:, 0], lag_res_fut_0, W_fut])
    sc_m = StandardScaler()
    Zm_c_s = sc_m.fit_transform(Z_meta_cal)
    hub_m = HuberRegressor(alpha=20.0, max_iter=300).fit(Zm_c_s, res_cal_0)
    m_stack_v = np.maximum(0.0, champ_val[:, 0] + 0.65 * hub_m.predict(sc_m.transform(Z_meta_val)))
    m_stack_f = np.maximum(0.0, champ_fut[:, 0] + 0.65 * hub_m.predict(sc_m.transform(Z_meta_fut)))

    V_fwi = np.column_stack([rls_v, m_stack_v, sp1_v, sp3_v, sp2_v, champ_val[:, 0]])
    F_fwi = np.column_stack([rls_f, m_stack_f, sp1_f, sp3_f, sp2_f, champ_fut[:, 0]])
    pred_stacked_val[:, 0], pred_stacked_fut[:, 0], _ = pareto_boa_online_fusion(
        V_fwi, y_val[:, 0], F_fwi, std_ref=np.std(y_cal[:, 0]), ym1_val=ym1_val, ym1_fut=ym1_fut
    )

    # Regime III: Zero-Inflated Active Fire Count (t_idx = 1)
    X_fc_cal, y1_fc_c, y2_fc_c, s4_fc_c = _extract_sequence_summary(X_cal, 1)
    X_fc_val, y1_fc_v, y2_fc_v, s4_fc_v = _extract_sequence_summary(X_val, 1)
    X_fc_fut, y1_fc_f, y2_fc_f, s4_fc_f = _extract_sequence_summary(X_future, 1)

    pos_fc = y_cal[y_cal[:, 1] > 0, 1]
    q50_fc = float(np.median(pos_fc)) if len(pos_fc) > 0 else 3.0
    C_val_1 = _collect_candidate_matrix(candidate_pool, p5_preds, "", 1, len(y_val))
    C_fut_1 = _collect_candidate_matrix(candidate_pool, p5_preds, "Future_", 1, len(y_future))
    conj_fc_v = np.median(C_val_1, axis=1)
    conj_fc_f = np.median(C_fut_1, axis=1)

    y_bin_fc = (y_cal[:, 1] > 0).astype(int)
    if np.sum(y_bin_fc) >= 3 and np.sum(1 - y_bin_fc) >= 3:
        clf_fc = HistGradientBoostingClassifier(
            max_iter=90, max_depth=3, learning_rate=0.045, l2_regularization=8.0, random_state=config.RANDOM_SEED
        ).fit(X_fc_cal, y_bin_fc)
        pi_fc_v = clf_fc.predict_proba(X_fc_val)[:, 1]
        pi_fc_f = clf_fc.predict_proba(X_fc_fut)[:, 1]
        nz_fc = max(float(np.mean(y_bin_fc)), 0.01)
        pi_thr = float(np.quantile(clf_fc.predict_proba(X_fc_cal)[:, 1], max(1.0 - 1.2 * nz_fc, 0.50)))
        raw_fc_v = np.where(pi_fc_v >= pi_thr, 0.65 * champ_val[:, 1] + 0.35 * conj_fc_v, 0.0)
        raw_fc_f = np.where(pi_fc_f >= pi_thr, 0.65 * champ_fut[:, 1] + 0.35 * conj_fc_f, 0.0)
    else:
        raw_fc_v = 0.65 * champ_val[:, 1] + 0.35 * conj_fc_v
        raw_fc_f = 0.65 * champ_fut[:, 1] + 0.35 * conj_fc_f

    pred_stacked_cal[:, 1] = np.round(np.maximum(0.0, champ_cal[:, 1]))
    pred_stacked_val[:, 1] = np.round(apply_fuel_depletion_refractory_gate(raw_fc_v, y1_fc_v, y2_fc_v, s4_fc_v, q50_fc))
    pred_stacked_fut[:, 1] = np.round(apply_fuel_depletion_refractory_gate(raw_fc_f, y1_fc_f, y2_fc_f, s4_fc_f, q50_fc))

    # Regime II: Heavy-Tailed Burnt Area (t_idx = 2)
    X_ba_cal, _, _, _ = _extract_sequence_summary(X_cal, 2)
    X_ba_val, _, _, _ = _extract_sequence_summary(X_val, 2)
    X_ba_fut, _, _, _ = _extract_sequence_summary(X_future, 2)
    C_val_2 = _collect_candidate_matrix(candidate_pool, p5_preds, "", 2, len(y_val))
    C_fut_2 = _collect_candidate_matrix(candidate_pool, p5_preds, "Future_", 2, len(y_future))

    p_top_v = C_val_2[:, 0]
    p_sec_v = C_val_2[:, min(1, C_val_2.shape[1] - 1)]
    conj_ba_v = 0.55 * np.minimum(p_top_v, p_sec_v) + 0.45 * np.sqrt(p_top_v * p_sec_v)

    p_top_f = C_fut_2[:, 0]
    p_sec_f = C_fut_2[:, min(1, C_fut_2.shape[1] - 1)]
    conj_ba_f = 0.55 * np.minimum(p_top_f, p_sec_f) + 0.45 * np.sqrt(p_top_f * p_sec_f)

    pos_ba = y_cal[y_cal[:, 2] > 0, 2]
    min_pos_ba = float(np.min(pos_ba)) if len(pos_ba) > 0 else 0.05
    ac1_ba = float(np.corrcoef(y_cal[1:, 2], y_cal[:-1, 2])[0, 1]) if (len(y_cal) > 5 and np.std(y_cal[:, 2]) > 1e-8) else 0.0

    pred_stacked_cal[:, 2] = np.maximum(0.0, champ_cal[:, 2])
    if ac1_ba >= 0.50:
        V_ba = np.column_stack([champ_val[:, 2], conj_ba_v, p_sec_v])
        F_ba = np.column_stack([champ_fut[:, 2], conj_ba_f, p_sec_f])
        ba_v, ba_f, _ = pareto_boa_online_fusion(V_ba, y_val[:, 2], F_ba, std_ref=max(np.std(y_cal[:, 2]), 0.1))
        pred_stacked_val[:, 2] = np.where(ba_v >= 0.02 * min_pos_ba, ba_v, 0.0)
        pred_stacked_fut[:, 2] = np.where(ba_f >= 0.02 * min_pos_ba, ba_f, 0.0)
    else:
        y_bin_ba = (y_cal[:, 2] > 0).astype(int)
        if np.sum(y_bin_ba) >= 3 and np.sum(1 - y_bin_ba) >= 3:
            clf_ba = HistGradientBoostingClassifier(
                max_iter=80, max_depth=3, learning_rate=0.045, l2_regularization=10.0, random_state=config.RANDOM_SEED
            ).fit(X_ba_cal, y_bin_ba)
            pi_ba_v = clf_ba.predict_proba(X_ba_val)[:, 1]
            pi_ba_f = clf_ba.predict_proba(X_ba_fut)[:, 1]
            pi_thr_b = max(float(np.quantile(clf_ba.predict_proba(X_ba_cal)[:, 1], 0.80)), 0.05)
            g_v = np.where(pi_ba_v >= pi_thr_b, 1.0, (pi_ba_v / pi_thr_b) ** 2.0)
            g_f = np.where(pi_ba_f >= pi_thr_b, 1.0, (pi_ba_f / pi_thr_b) ** 2.0)
            raw_bv = g_v * conj_ba_v
            raw_bf = g_f * conj_ba_f
        else:
            raw_bv, raw_bf = conj_ba_v, conj_ba_f
        pred_stacked_val[:, 2] = np.where(raw_bv >= 0.15 * min_pos_ba, np.maximum(0.0, raw_bv), 0.0)
        pred_stacked_fut[:, 2] = np.where(raw_bf >= 0.15 * min_pos_ba, np.maximum(0.0, raw_bf), 0.0)

    # Enforce Joint Cross-Target Physical Reality Laws (FWI -> Fire Count -> Burnt Area)
    ba_tm1_val = np.maximum(0.0, X_val[:, -1, 2])
    pred_stacked_val[:, 0], pred_stacked_val[:, 1], pred_stacked_val[:, 2] = enforce_cross_target_reality_laws(
        pred_stacked_val[:, 0], pred_stacked_val[:, 1], pred_stacked_val[:, 2], ba_tm1=ba_tm1_val
    )
    pred_stacked_fut[:, 0], pred_stacked_fut[:, 1], pred_stacked_fut[:, 2] = enforce_cross_target_reality_laws(
        pred_stacked_fut[:, 0], pred_stacked_fut[:, 1], pred_stacked_fut[:, 2], ba_tm1=None
    )

    m_res = calculate_metrics(y_val, pred_stacked_val)
    print(f"  Phase 6 MW-COAMF Holdout MAE: {m_res['MAE']:.4f}")

    metrics_rows = []
    for t_idx, t_col in enumerate(config.TARGET_COLS):
        metrics_rows.append({
            "Phase": "Phase_6_AdaptiveStacking",
            "Model": "ACID_FTS_MW_COAMF",
            "Target": t_col,
            "Lag": lag,
            "MAE": m_res["MAE_Raw"][t_idx],
            "RMSE": m_res["RMSE_Raw"][t_idx],
            "LinEx": m_res["LinEx_Raw"][t_idx],
        })

    preds_map = {
        "Stacked": pred_stacked_val,
        "Cal_Stacked": pred_stacked_cal,
        "Future_Stacked": pred_stacked_fut,
    }
    if "spatial_cubes" in data_splits and data_splits["spatial_cubes"] is not None:
        sc = data_splits["spatial_cubes"]
        preds_map["Spatial_Coupled"] = compute_coupled_spatial_fields(
            sc["fwi_train"], sc["fc_train"], sc["ba_train"], sc["fwi_val"],
            pred_stacked_val[:, 0], pred_stacked_val[:, 1], pred_stacked_val[:, 2],
            bui_train_q90=sc.get("bui_train_q90"), isi_train_q90=sc.get("isi_train_q90"),
        )
    return preds_map, pd.DataFrame(metrics_rows)
