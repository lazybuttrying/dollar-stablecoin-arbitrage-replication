"""Inference for f_dollar_corr's two fits (D and C, 2024 -- 2026) and f_btc_corr_2017's (bitcoin,
2017 -- 2018) robust to pairs that share a country: beside the OLS slope, t and R^2 each figure's
caption quotes, core.stats.dyadic's dyadic-robust t and QAP p. papers_dollar's captions alone; the
figures and the deck keep their OLS.

Run from the repository root: ./py analysis/c3_border/close/f_dollar_corr_inference.py
-> output/figures/c3_border/close/dollar_corr_inference.csv
"""
import pandas as pd
import statsmodels.formula.api as smf

from analysis.c3_border.close.f_btc_corr_2017 import daily_c
from analysis.c3_border.close.f_dollar_corr import MIN_DAYS, by_mean, daily_premia, pairs
from core.io.rawdata import group_of
from core.render import figure as FIG
from core.stats.dyadic import dyadic_t, qap_p


def inference(frame: pd.DataFrame, control: pd.Series) -> dict:
    fit = smf.ols("rho ~ control", frame).fit()
    return {"slope": fit.params["control"], "t": fit.tvalues["control"], "r2": fit.rsquared,
            "pairs": int(fit.nobs), "countries": len(set(frame["a"]) | set(frame["b"])),
            "t_dyadic": dyadic_t(frame), "p_qap": qap_p(frame, control)}


def main() -> None:
    c_days, d_days, control = daily_premia()
    corr = by_mean(d_days.corr(min_periods=MIN_DAYS))
    c_corr = c_days.corr(min_periods=MIN_DAYS).reindex(index=corr.index, columns=corr.columns)
    btc_days, btc_control = daily_c()
    btc_corr = by_mean(btc_days.corr(min_periods=MIN_DAYS))
    fits = {"D": (pairs(corr, control), control), "C": (pairs(c_corr, control), control),
            "BTC 2017-2018": (pairs(btc_corr, btc_control), btc_control)}
    numbers = pd.DataFrame({name: inference(*fit) for name, fit in fits.items()}).T
    out = FIG.save_numbers(numbers, "dollar_corr_inference", group_of(__file__))
    print(f"wrote {out}\n{numbers.to_string()}")


if __name__ == "__main__":
    main()
