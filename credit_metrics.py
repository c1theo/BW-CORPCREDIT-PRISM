"""
BW-CORPCREDIT-PRISM: Institutional Credit Portfolio Metrics, 5-Crisis Attribution,
and CFO Debt-Refinancing Conformal Widening Corridor Metrics.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

CREDIT_CRISES: Dict[str, Tuple[str, str]] = {
    "gfc_2008": ("2008-01", "2009-02"),
    "euro_2011": ("2011-05", "2011-11"),
    "energy_hy_2015": ("2015-06", "2016-02"),
    "covid_2020": ("2020-02", "2020-03"),
    "rate_shock_2022": ("2022-01", "2022-10"),
}


def compute_credit_portfolio_series(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    tc_bps: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute monthly net excess returns and drifted-weight turnover at institutional
    credit bid-ask transaction costs (15 bps and 30 bps).
    Enforces strict gross leverage cap sum_i |w_{t,i}| <= 1.0 at every month t.
    """
    T, N = weights.shape
    tc = tc_bps / 10000.0
    net_ret = np.zeros(T, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)

    w_prev_drifted = np.zeros(N, dtype=np.float64)
    for t in range(T):
        w_t = weights[t]
        gross_lev = float(np.sum(np.abs(w_t)))
        if gross_lev > 1.0 + 1e-8:
            raise ValueError(f"Gross exposure cap violated at t={t}: {gross_lev:.6f} > 1.0")
        to_t = float(np.sum(np.abs(w_t - w_prev_drifted)))
        gross_r = float(np.dot(w_t, excess_ret[t]))
        net_ret[t] = gross_r - tc * to_t
        turnover[t] = to_t

        denom = max(1.0 + gross_r, 0.25)
        w_prev_drifted = (w_t * (1.0 + excess_ret[t])) / denom

    return net_ret, turnover


def max_drawdown(ret: np.ndarray) -> float:
    wealth = np.cumprod(1.0 + ret)
    peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    return float(np.min(wealth / peak - 1.0))


def jobson_korkie_memmel_pvalue(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[float, float]:
    T = len(r_a)
    mu_a, mu_b = float(np.mean(r_a)), float(np.mean(r_b))
    s_a, s_b = float(np.std(r_a, ddof=1)), float(np.std(r_b, ddof=1))
    if s_a < 1e-12 or s_b < 1e-12:
        return 0.0, 1.0
    sr_a, sr_b = mu_a / s_a, mu_b / s_b
    rho = float(np.clip(np.corrcoef(r_a, r_b)[0, 1], -0.9999, 0.9999))
    theta = (1.0 / T) * (
        2.0 * (1.0 - rho)
        + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2))
    )
    if theta <= 1e-15:
        return 0.0, 1.0
    z = (sr_a - sr_b) / np.sqrt(theta)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


def evaluate_credit_portfolio(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    dates: List[str],
    ref_net15: np.ndarray | None = None,
) -> Dict[str, object]:
    r0, _ = compute_credit_portfolio_series(weights, excess_ret, tc_bps=0.0)
    r15, to = compute_credit_portfolio_series(weights, excess_ret, tc_bps=15.0)
    r30, _ = compute_credit_portfolio_series(weights, excess_ret, tc_bps=30.0)

    def _sr(r: np.ndarray) -> float:
        s = float(np.std(r, ddof=1))
        return float((np.mean(r) / s) * np.sqrt(12.0)) if s > 1e-12 else 0.0

    def _sortino(r: np.ndarray) -> float:
        ds = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
        return float((np.mean(r) / ds) * np.sqrt(12.0)) if ds > 1e-12 else 0.0

    ann_ret15 = float(np.mean(r15) * 12.0)
    ann_vol15 = float(np.std(r15, ddof=1) * np.sqrt(12.0))
    cer15 = float((np.mean(r15) - 0.5 * 3.0 * np.var(r15, ddof=1)) * 12.0)
    mdd15 = max_drawdown(r15)
    wealth15 = float(np.prod(1.0 + r15))
    ann_to = float(np.mean(to) * 12.0)

    crises: Dict[str, Dict[str, float]] = {}
    for cname, (d0, d1) in CREDIT_CRISES.items():
        idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
        sub = r15[idx]
        crises[cname] = {
            "cum_ret_pct": round(100.0 * float(np.prod(1.0 + sub) - 1.0), 2),
            "max_dd_pct": round(100.0 * max_drawdown(sub), 2),
        }

    if ref_net15 is not None:
        jk_z, jk_p = jobson_korkie_memmel_pvalue(ref_net15, r15)
    else:
        jk_z, jk_p = 0.0, 1.0

    return {
        "gross_sharpe": float(_sr(r0)),
        "net_sharpe_15bp": float(_sr(r15)),
        "net_sharpe_30bp": float(_sr(r30)),
        "sortino_15bp": float(_sortino(r15)),
        "ann_ret_15bp_pct": float(100.0 * ann_ret15),
        "ann_vol_15bp_pct": float(100.0 * ann_vol15),
        "cer_15bp_pct": float(100.0 * cer15),
        "max_dd_15bp_pct": float(100.0 * mdd15),
        "calmar_15bp": float(ann_ret15 / abs(mdd15)) if abs(mdd15) > 1e-8 else 0.0,
        "final_wealth_15bp": float(wealth15),
        "ann_turnover_pct": float(100.0 * ann_to),
        "mean_gross_lev": float(np.mean(np.sum(np.abs(weights), axis=1))),
        "max_gross_lev": float(np.max(np.sum(np.abs(weights), axis=1))),
        "jk_z_vs_prism": float(jk_z),
        "jk_p_vs_prism": float(jk_p),
        "crises": crises,
    }


def evaluate_cfo_corridors(
    y_true_bps: np.ndarray,
    lo_bps: np.ndarray,
    hi_bps: np.ndarray,
    alpha: float,
    spread_names: List[str],
) -> Dict[str, object]:
    """
    Evaluate CFO Debt-Issuance & Credit-Widening Conformal Risk Corridors (bps)
    across all (T, M) spread-months and per official spread curve.
    """
    covered = (y_true_bps >= lo_bps) & (y_true_bps <= hi_bps)
    width = hi_bps - lo_bps
    under = np.maximum(lo_bps - y_true_bps, 0.0)
    over = np.maximum(y_true_bps - hi_bps, 0.0)
    winkler = width + (2.0 / alpha) * (under + over)

    cov_pct = float(100.0 * np.mean(covered))
    nom_pct = float(100.0 * (1.0 - alpha))

    per_series: Dict[str, Dict[str, float]] = {}
    for j, sname in enumerate(spread_names):
        per_series[sname] = {
            "coverage_pct": float(100.0 * np.mean(covered[:, j])),
            "winkler_bps": float(np.mean(winkler[:, j])),
            "mean_width_bps": float(np.mean(width[:, j])),
        }

    return {
        "nominal_pct": nom_pct,
        "coverage_pct": cov_pct,
        "coverage_err_pp": float(abs(cov_pct - nom_pct)),
        "winkler_bps": float(np.mean(winkler)),
        "mean_width_bps": float(np.mean(width)),
        "per_series": per_series,
        "monthly_mean_winkler": np.mean(winkler, axis=1),
    }
