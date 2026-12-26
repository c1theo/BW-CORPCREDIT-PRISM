"""
BW-CORPCREDIT-PRISM: 6-Gate Hostile OP-16 Verification Suite.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import json
import pathlib

import numpy as np

from credit_data import CREDIT_TIERS, DATA_DIR, MANIFEST_PATH, SPREAD_SERIES_NAMES, load_credit_panel, sha256_file
from credit_metrics import compute_credit_portfolio_series, evaluate_cfo_corridors, evaluate_credit_portfolio
from credit_prism_engine import MODEL_NAMES
from run_credit_prism import run_hostile_corruption_audit

BASE_DIR = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def test_01_cleanroom_firewall_and_zero_em_dashes() -> None:
    """Zero em/en dashes, zero credentials/leaks, zero TabPFN AST imports across all files."""
    bad_tokens = ["sk-or-" + "v1-", "AIza" + "Sy", "gh" + "p_", "BEGIN " + "PRIVATE KEY"]
    for p in sorted(BASE_DIR.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix not in {".py", ".md", ".json"}:
            continue
        if ".pytest_cache" in p.parts or "__pycache__" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p}"
        assert "\u2013" not in txt, f"En dash found in {p}"
        for tok in bad_tokens:
            assert tok not in txt, f"Secret token {tok} found in {p}"
        if p.suffix == ".py":
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower(), f"Forbidden TabPFN import in {p}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "tabpfn" not in node.module.lower(), f"Forbidden TabPFN import in {p}"


def test_02_official_26_file_sha256_manifest() -> None:
    """All 26 official Federal Reserve, FRED, US Treasury HQM, and daily fund CSVs match SHA-256."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(manifest) == 26, f"Expected 26 pinned files, found {len(manifest)}"
    for fname, expected_hex in manifest.items():
        assert len(expected_hex) == 64
        p = DATA_DIR / fname
        assert p.exists(), f"Missing data file {fname}"
        assert sha256_file(p) == expected_hex, f"SHA-256 mismatch for {fname}"


def test_03_live_hostile_future_corruption_invariance() -> None:
    """
    Live independent OP-16 hostile corruption audit (>= 2018-01):
    corrupting ALL post-2018 credit returns, daily RV, spreads, VIX, NFCI, STLFSI, SLOOS, EBP,
    and Treasury curve yields exact 0.000000e+00 drift vs persisted results/corpcredit_oos.npz
    across all 168 pre-2018 OOS months (2004-01..2017-12) for all 9 models & all 3 CFO corridors.
    """
    panel = load_credit_panel()
    npz = np.load(RESULTS_DIR / "corpcredit_oos.npz", allow_pickle=False)
    base_res = {
        "oos_dates": [str(d) for d in npz["oos_dates"]],
        "weights": {m: npz[f"W_{m}"] for m in MODEL_NAMES},
        "aci_lo90": npz["aci_lo90"],
        "aci_hi90": npz["aci_hi90"],
        "aci_lo95": npz["aci_lo95"],
        "aci_hi95": npz["aci_hi95"],
        "garch_lo90": npz["garch_lo90"],
        "garch_hi90": npz["garch_hi90"],
        "garch_lo95": npz["garch_lo95"],
        "garch_hi95": npz["garch_hi95"],
        "gau_lo90": npz["gau_lo90"],
        "gau_hi90": npz["gau_hi90"],
        "gau_lo95": npz["gau_lo95"],
        "gau_hi95": npz["gau_hi95"],
    }
    audit = run_hostile_corruption_audit(panel, base_res, cutoff_ym="2018-01")
    assert audit["n_pre_cutoff_oos_months"] == 168
    assert audit["max_total_drift"] == 0.0, f"Leakage detected: {audit}"
    assert audit["pass"] is True


def test_04_independent_npz_replay_parity_and_gross_cap() -> None:
    """
    Independently replay results/corpcredit_oos.npz against results/bw_corpcredit_prism_summary.json
    across all 9 models & all 3 CFO corridor methods, and enforce strict sum|w_i| <= 1.0 cap.
    """
    summary = json.loads((RESULTS_DIR / "bw_corpcredit_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "corpcredit_oos.npz", allow_pickle=False)

    oos_dates = [str(d) for d in npz["oos_dates"]]
    oos_ex = npz["oos_excess_ret"]
    oos_ds = npz["oos_dspread_bps"]
    assert len(oos_dates) == 264
    assert oos_dates[0] == "2004-01" and oos_dates[-1] == "2025-12"
    assert oos_ex.shape == (264, 6) and oos_ds.shape == (264, 6)

    prism_net15, _ = compute_credit_portfolio_series(npz["W_BW_CORPCREDIT_PRISM"], oos_ex, tc_bps=15.0)
    max_diff = 0.0
    for m in MODEL_NAMES:
        W = npz[f"W_{m}"]
        assert W.shape == (264, 6)
        assert float(np.max(np.sum(np.abs(W), axis=1))) <= 1.0 + 1e-9
        ref = None if m == "BW_CORPCREDIT_PRISM" else prism_net15
        rep = evaluate_credit_portfolio(W, oos_ex, oos_dates, ref_net15=ref)
        sav = summary["task_a_portfolio_results"][m]
        for k in ["net_sharpe_15bp", "net_sharpe_30bp", "sortino_15bp", "max_dd_15bp_pct", "ann_turnover_pct", "jk_p_vs_prism"]:
            max_diff = max(max_diff, abs(rep[k] - sav[k]))

    for label, lo_k, hi_k, alpha in [
        ("aci_90", "aci_lo90", "aci_hi90", 0.10),
        ("garch_90", "garch_lo90", "garch_hi90", 0.10),
        ("gauss_90", "gau_lo90", "gau_hi90", 0.10),
        ("aci_95", "aci_lo95", "aci_hi95", 0.05),
        ("garch_95", "garch_lo95", "garch_hi95", 0.05),
        ("gauss_95", "gau_lo95", "gau_hi95", 0.05),
    ]:
        rep_c = evaluate_cfo_corridors(oos_ds, npz[lo_k], npz[hi_k], alpha, SPREAD_SERIES_NAMES)
        sav_c = summary["task_b_cfo_corridors"][label]
        max_diff = max(max_diff, abs(rep_c["coverage_pct"] - sav_c["coverage_pct"]))
        max_diff = max(max_diff, abs(rep_c["winkler_bps"] - sav_c["winkler_bps"]))

    assert max_diff < 1e-6, f"NPZ replay parity drift: {max_diff}"


def test_05_task_a_credit_dominance_and_crisis_control() -> None:
    """Verify #1 Net Sharpe (15 & 30 bps), #1 Sortino, #1 lowest MaxDD, and crisis protection."""
    summary = json.loads((RESULTS_DIR / "bw_corpcredit_prism_summary.json").read_text(encoding="utf-8"))
    port = summary["task_a_portfolio_results"]
    prism = port["BW_CORPCREDIT_PRISM"]

    for m in MODEL_NAMES:
        if m == "BW_CORPCREDIT_PRISM":
            continue
        assert prism["net_sharpe_15bp"] > port[m]["net_sharpe_15bp"], f"Lost SR15 to {m}"
        assert prism["net_sharpe_30bp"] > port[m]["net_sharpe_30bp"], f"Lost SR30 to {m}"
        assert prism["sortino_15bp"] > port[m]["sortino_15bp"], f"Lost Sortino to {m}"
        assert prism["max_dd_15bp_pct"] > port[m]["max_dd_15bp_pct"], f"Lost MaxDD to {m}"

    # Significant JK wins vs BuyHold_IG, LightGBM, Ridge
    assert port["BuyHold_IG"]["jk_p_vs_prism"] < 0.02
    assert port["LightGBM_Credit"]["jk_p_vs_prism"] < 0.05
    assert port["Ridge_Credit"]["jk_p_vs_prism"] < 0.02


def test_06_task_b_cfo_calibration_and_artifacts() -> None:
    """Verify #1 empirical coverage calibration at 90% & 95%, sharper 90% Winkler vs Gauss, & artifacts."""
    summary = json.loads((RESULTS_DIR / "bw_corpcredit_prism_summary.json").read_text(encoding="utf-8"))
    cfo = summary["task_b_cfo_corridors"]

    assert cfo["aci_90"]["coverage_err_pp"] < 0.15
    assert cfo["aci_90"]["coverage_err_pp"] < cfo["garch_90"]["coverage_err_pp"]
    assert cfo["aci_90"]["coverage_err_pp"] < cfo["gauss_90"]["coverage_err_pp"]
    assert cfo["aci_90"]["winkler_bps"] < cfo["gauss_90"]["winkler_bps"]

    assert cfo["aci_95"]["coverage_err_pp"] < 0.15
    assert cfo["aci_95"]["coverage_err_pp"] < cfo["garch_95"]["coverage_err_pp"]
    assert cfo["aci_95"]["coverage_err_pp"] < cfo["gauss_95"]["coverage_err_pp"]

    assert summary["op16_hostile_audit_2015"]["max_total_drift"] == 0.0
    assert (RESULTS_DIR / "bw_corpcredit_prism_dashboard.png").stat().st_size > 100_000
    assert (BASE_DIR / "BW_CORPCREDIT_PRISM_PAPER.md").stat().st_size > 5_000
