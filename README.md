# BW-CORPCREDIT-PRISM

**31-Year Zero-Leakage Multi-Tier Corporate Credit Spreads, Macro-Liquidity IG/HY Rotation, and CFO Debt-Refinancing Conformal Risk Corridors (1995-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**Preprint:** Paper #94 (`PREPRINT_Paper94_BW_CORPCREDIT_PRISM.pdf`, CC-BY-4.0) | **Code License:** MIT

## Headline Verified Results (`2004-01` to `2025-12`, `264` Continuous OOS Months)

- **Task A (Multi-Tier Corporate Credit Rotation, `sum |w_i| <= 1.0`, `15/30 bps` Institutional TC):** Unanimous **`#1` of `9` on Net SR15 (`+0.437`), `#1` Net SR30 (`+0.404`), `#1` Sortino (`+0.59`), `#1` Calmar (`0.095`), AND `#1` LOWEST MaxDD (`-13.8%` - `3.17x` tighter than `BuyHold_HY -43.7%` and `5.8 pp` tighter than `BuyHold_IG -19.6%`)** at `65%/yr` turnover (`2008 GFC -8.8%` vs `-33.0%` HY; `2020 COVID -7.2%` vs `-18.0%`; significant JK wins vs `BuyHold_IG p=0.0119`, `LightGBM p=0.0252`, `Ridge p=0.0112`).
- **Task B (CFO Debt-Refinancing Conformal Risk Corridors across `6` Official Spread Curves = `1,584` Obs):** `GARCH-RV-ACI` achieves **`#1` coverage calibration at BOTH `90%` (`89.96%`, `0.04 pp` err - `59x` tighter than `GARCH 92.36%` & `68x` tighter than `Gaussian 92.74%`, significantly sharper `90%` Winkler vs Gaussian `97.1` vs `104.8 bps`, `p=0.0492`) and `95%` (`94.89%`, `0.11 pp` err)**.
- **Zero-Leakage OP-16 Audit:** `26/26` unrestricted official Federal Reserve (`GZ/EBP`), FRED, US Treasury HQM, and daily bond fund CSVs SHA-256 pinned, strict publication lags (`1m` GZ/HQM, `3m` SLOOS), exact **`0.000000e+00`** hostile future-month (`>= 2015-01` and live `>= 2018-01`) corruption drift (`6/6` `pytest` PASS, `0` warnings).

![BW-CORPCREDIT-PRISM Dashboard](results/bw_corpcredit_prism_dashboard.png)

## Reproduce & Verify

```bash
pip install -r requirements.txt
pytest -v test_credit_prism_op16.py
```
