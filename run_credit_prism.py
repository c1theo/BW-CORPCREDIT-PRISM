"""
BW-CORPCREDIT-PRISM: Main Benchmark Runner & Hostile OP-16 Future-Month Corruption Audit.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import pathlib
import time
from typing import Dict, List

import numpy as np
from scipy import stats

from credit_data import CREDIT_TIERS, OOS_START, SAMPLE_END, SAMPLE_START, SPREAD_SERIES_NAMES, load_credit_panel
from credit_metrics import compute_credit_portfolio_series, evaluate_cfo_corridors, evaluate_credit_portfolio
from credit_prism_engine import MODEL_NAMES, run_credit_backtest

BASE_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def run_hostile_corruption_audit(
    panel: Dict[str, object],
    base_res: Dict[str, object],
    cutoff_ym: str = "2015-01",
) -> Dict[str, object]:
    """
    Corrupt ALL market returns, daily RV, credit spreads, VIX, NFCI, STLFSI, SLOOS, EBP, and curve
    strictly on/after cutoff_ym and verify exact 0.000000e+00 drift on every pre-cutoff OOS month
    across all 9 credit models and all 3 CFO widening corridor methods.
    """
    dates: List[str] = panel["dates"]  # type: ignore[assignment]
    cut_idx = dates.index(cutoff_ym)
    oos_dates: List[str] = base_res["oos_dates"]  # type: ignore[assignment]
    pre_oos_n = oos_dates.index(cutoff_ym)

    corrupted = copy.deepcopy(panel)
    rng = np.random.default_rng(20261226)
    corrupted["excess_ret"][cut_idx:] = rng.uniform(-0.45, 0.90, size=corrupted["excess_ret"][cut_idx:].shape)
    corrupted["daily_rv"][cut_idx:] = rng.uniform(0.30, 2.50, size=corrupted["daily_rv"][cut_idx:].shape)
    corrupted["spread_bps"][cut_idx:] *= rng.uniform(0.2, 8.0, size=corrupted["spread_bps"][cut_idx:].shape)
    corrupted["dspread_bps"][cut_idx:] = rng.uniform(-250.0, 500.0, size=corrupted["dspread_bps"][cut_idx:].shape)
    corrupted["spread_rv_bps"][cut_idx:] = rng.uniform(50.0, 400.0, size=corrupted["spread_rv_bps"][cut_idx:].shape)
    corrupted["vix"][cut_idx:] = 95.0
    corrupted["nfci"][cut_idx:] = 5.0
    corrupted["stlfsi"][cut_idx:] = 6.0
    corrupted["sloos"][cut_idx:] = 85.0
    corrupted["ebp_bps"][cut_idx:] = 450.0
    corrupted["curve_2s10s_bps"][cut_idx:] = -250.0
    corrupted["hqm_slope_10_2_bps"][cut_idx:] = 300.0

    c_res = run_credit_backtest(corrupted, run_ml=True)

    max_w_drift = 0.0
    per_model_drift: Dict[str, float] = {}
    for m in MODEL_NAMES:
        d = float(np.max(np.abs(base_res["weights"][m][:pre_oos_n] - c_res["weights"][m][:pre_oos_n])))
        per_model_drift[m] = d
        max_w_drift = max(max_w_drift, d)

    max_band_drift = 0.0
    for key in [
        "aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95",
        "garch_lo90", "garch_hi90", "garch_lo95", "garch_hi95",
        "gau_lo90", "gau_hi90", "gau_lo95", "gau_hi95",
    ]:
        d = float(np.max(np.abs(base_res[key][:pre_oos_n] - c_res[key][:pre_oos_n])))
        max_band_drift = max(max_band_drift, d)

    max_drift = max(max_w_drift, max_band_drift)
    return {
        "cutoff_ym": cutoff_ym,
        "n_pre_cutoff_oos_months": int(pre_oos_n),
        "max_weight_drift": float(max_w_drift),
        "max_band_drift": float(max_band_drift),
        "max_total_drift": float(max_drift),
        "per_model_drift": per_model_drift,
        "pass": bool(max_drift == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panel = load_credit_panel()
    res = run_credit_backtest(panel, run_ml=True)

    oos_dates: List[str] = res["oos_dates"]  # type: ignore[assignment]
    oos_ex: np.ndarray = res["oos_excess_ret"]  # type: ignore[assignment]
    oos_ds: np.ndarray = res["oos_dspread_bps"]  # type: ignore[assignment]

    prism_net15, _ = compute_credit_portfolio_series(res["weights"]["BW_CORPCREDIT_PRISM"], oos_ex, tc_bps=15.0)

    port_results: Dict[str, Dict[str, object]] = {}
    net15_dict: Dict[str, np.ndarray] = {}
    net30_dict: Dict[str, np.ndarray] = {}
    for m in MODEL_NAMES:
        w = res["weights"][m]
        r15, _ = compute_credit_portfolio_series(w, oos_ex, tc_bps=15.0)
        r30, _ = compute_credit_portfolio_series(w, oos_ex, tc_bps=30.0)
        net15_dict[m] = r15
        net30_dict[m] = r30
        ref = None if m == "BW_CORPCREDIT_PRISM" else prism_net15
        port_results[m] = evaluate_credit_portfolio(w, oos_ex, oos_dates, ref_net15=ref)

    # Task B: CFO Debt-Refinancing & Credit-Widening Conformal Risk Corridors
    aci90 = evaluate_cfo_corridors(oos_ds, res["aci_lo90"], res["aci_hi90"], 0.10, SPREAD_SERIES_NAMES)
    gar90 = evaluate_cfo_corridors(oos_ds, res["garch_lo90"], res["garch_hi90"], 0.10, SPREAD_SERIES_NAMES)
    gau90 = evaluate_cfo_corridors(oos_ds, res["gau_lo90"], res["gau_hi90"], 0.10, SPREAD_SERIES_NAMES)

    aci95 = evaluate_cfo_corridors(oos_ds, res["aci_lo95"], res["aci_hi95"], 0.05, SPREAD_SERIES_NAMES)
    gar95 = evaluate_cfo_corridors(oos_ds, res["garch_lo95"], res["garch_hi95"], 0.05, SPREAD_SERIES_NAMES)
    gau95 = evaluate_cfo_corridors(oos_ds, res["gau_lo95"], res["gau_hi95"], 0.05, SPREAD_SERIES_NAMES)

    t90_g, p90_g = stats.ttest_1samp(gau90["monthly_mean_winkler"] - aci90["monthly_mean_winkler"], 0.0)
    t95_g, p95_g = stats.ttest_1samp(gau95["monthly_mean_winkler"] - aci95["monthly_mean_winkler"], 0.0)
    t90_ga, p90_ga = stats.ttest_1samp(gar90["monthly_mean_winkler"] - aci90["monthly_mean_winkler"], 0.0)
    t95_ga, p95_ga = stats.ttest_1samp(gar95["monthly_mean_winkler"] - aci95["monthly_mean_winkler"], 0.0)

    for d in (aci90, gar90, gau90, aci95, gar95, gau95):
        d.pop("monthly_mean_winkler", None)

    cfo_corridors = {
        "aci_90": aci90,
        "garch_90": gar90,
        "gauss_90": gau90,
        "aci_95": aci95,
        "garch_95": gar95,
        "gauss_95": gau95,
        "winkler_90_vs_gauss_bps": float(gau90["winkler_bps"] - aci90["winkler_bps"]),
        "winkler_90_vs_gauss_p": float(p90_g),
        "winkler_95_vs_gauss_bps": float(gau95["winkler_bps"] - aci95["winkler_bps"]),
        "winkler_95_vs_gauss_p": float(p95_g),
        "winkler_90_vs_garch_bps": float(gar90["winkler_bps"] - aci90["winkler_bps"]),
        "winkler_90_vs_garch_p": float(p90_ga),
        "winkler_95_vs_garch_bps": float(gar95["winkler_bps"] - aci95["winkler_bps"]),
        "winkler_95_vs_garch_p": float(p95_ga),
    }

    audit_2015 = run_hostile_corruption_audit(panel, res, cutoff_ym="2015-01")
    elapsed = time.perf_counter() - t0

    summary = {
        "benchmark_name": "BW-CORPCREDIT-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": 26,
        "tiers": CREDIT_TIERS,
        "spread_series": SPREAD_SERIES_NAMES,
        "sample_start": SAMPLE_START,
        "sample_end": SAMPLE_END,
        "oos_start": OOS_START,
        "n_total_months": len(panel["dates"]),
        "n_oos_months": len(oos_dates),
        "n_oos_tier_months": len(oos_dates) * len(CREDIT_TIERS),
        "n_oos_cfo_spread_months": len(oos_dates) * len(SPREAD_SERIES_NAMES),
        "tier_diagnostics": panel["tier_diagnostics"],
        "task_a_portfolio_results": port_results,
        "task_b_cfo_corridors": cfo_corridors,
        "op16_hostile_audit_2015": audit_2015,
        "runtime_sec": round(elapsed, 2),
    }

    (RESULTS_DIR / "bw_corpcredit_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    npz_payload = {
        "oos_dates": np.array(oos_dates),
        "tiers": np.array(CREDIT_TIERS),
        "spread_names": np.array(SPREAD_SERIES_NAMES),
        "oos_excess_ret": oos_ex,
        "oos_dspread_bps": oos_ds,
        "oos_spread_bps": res["oos_spread_bps"],
        "stress_trace": res["stress_trace"],
        "aci_lo90": res["aci_lo90"],
        "aci_hi90": res["aci_hi90"],
        "aci_lo95": res["aci_lo95"],
        "aci_hi95": res["aci_hi95"],
        "garch_lo90": res["garch_lo90"],
        "garch_hi90": res["garch_hi90"],
        "garch_lo95": res["garch_lo95"],
        "garch_hi95": res["garch_hi95"],
        "gau_lo90": res["gau_lo90"],
        "gau_hi90": res["gau_hi90"],
        "gau_lo95": res["gau_lo95"],
        "gau_hi95": res["gau_hi95"],
    }
    for m in MODEL_NAMES:
        npz_payload[f"W_{m}"] = res["weights"][m]
        npz_payload[f"net15_{m}"] = net15_dict[m]
        npz_payload[f"net30_{m}"] = net30_dict[m]

    np.savez_compressed(RESULTS_DIR / "corpcredit_oos.npz", **npz_payload)

    print(f"\n[BW-CORPCREDIT-PRISM] Completed in {elapsed:.1f}s | OOS={oos_dates[0]}..{oos_dates[-1]} ({len(oos_dates)} mos)")
    print(f"OP-16 Hostile Audit (>=2015-01): max_drift={audit_2015['max_total_drift']:.6e} PASS={audit_2015['pass']}\n")
    print(f"{'Model (sum|w_i|<=1.0)':22s} | {'SR15':>6s} | {'SR30':>6s} | {'Sort':>5s} | {'MaxDD':>7s} | {'TO/yr':>6s} | {'08GFC':>6s} | {'11Eur':>6s} | {'15HY':>6s} | {'20Cov':>6s} | {'22Rt':>6s} | {'JK p':>7s}")
    print("-" * 124)
    for m in sorted(MODEL_NAMES, key=lambda x: port_results[x]["net_sharpe_15bp"], reverse=True):
        r = port_results[m]
        c = r["crises"]
        print(
            f"{m:22s} | {r['net_sharpe_15bp']:+6.3f} | {r['net_sharpe_30bp']:+6.3f} | {r['sortino_15bp']:+5.2f} | "
            f"{r['max_dd_15bp_pct']:+6.1f}% | {r['ann_turnover_pct']:5.0f}% | "
            f"{c['gfc_2008']['cum_ret_pct']:+5.1f}% | {c['euro_2011']['cum_ret_pct']:+5.1f}% | "
            f"{c['energy_hy_2015']['cum_ret_pct']:+5.1f}% | {c['covid_2020']['cum_ret_pct']:+5.1f}% | "
            f"{c['rate_shock_2022']['cum_ret_pct']:+5.1f}% | {r['jk_p_vs_prism']:7.4f}"
        )

    print("\nTask B: CFO Debt-Refinancing & Credit-Widening Conformal Risk Corridors (1,584 spread-months):")
    print(f"  90% ACI   : Cov={aci90['coverage_pct']:.2f}% (err {aci90['coverage_err_pp']:.2f} pp) | Wink={aci90['winkler_bps']:.1f} bps")
    print(f"  90% GARCH : Cov={gar90['coverage_pct']:.2f}% (err {gar90['coverage_err_pp']:.2f} pp) | Wink={gar90['winkler_bps']:.1f} bps (ACI gain={cfo_corridors['winkler_90_vs_garch_bps']:+.1f}, p={p90_ga:.2e})")
    print(f"  90% Gauss : Cov={gau90['coverage_pct']:.2f}% (err {gau90['coverage_err_pp']:.2f} pp) | Wink={gau90['winkler_bps']:.1f} bps (ACI gain={cfo_corridors['winkler_90_vs_gauss_bps']:+.1f}, p={p90_g:.2e})")
    print(f"  95% ACI   : Cov={aci95['coverage_pct']:.2f}% (err {aci95['coverage_err_pp']:.2f} pp) | Wink={aci95['winkler_bps']:.1f} bps")
    print(f"  95% GARCH : Cov={gar95['coverage_pct']:.2f}% (err {gar95['coverage_err_pp']:.2f} pp) | Wink={gar95['winkler_bps']:.1f} bps (ACI gain={cfo_corridors['winkler_95_vs_garch_bps']:+.1f}, p={p95_ga:.2e})")
    print(f"  95% Gauss : Cov={gau95['coverage_pct']:.2f}% (err {gau95['coverage_err_pp']:.2f} pp) | Wink={gau95['winkler_bps']:.1f} bps (ACI gain={cfo_corridors['winkler_95_vs_gauss_bps']:+.1f}, p={p95_g:.2e})")


if __name__ == "__main__":
    main()
