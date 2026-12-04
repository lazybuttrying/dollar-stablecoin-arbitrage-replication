"""Griffin and Shams's (2020) controls and the daily-data conventions t_target and t_carrier
share, and t_carrier's own design: whether an asset's own on-chain netflow pushes its own
premium in 2019, before Upbit's USDT/KRW listing, when no Upbit trade-tick archive reaches that
far back, so the netflow enters directly, uninstrumented.
"""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from core.frames.panel import WINSOR
from core.io import hacks, prices
from core.io.onchain import crypto_net, netflow_tag
from core.render import tex
from core.stats.fit import coef, count

# Newey-West on daily data: Bartlett weights over ten days.
COV = {"cov_type": "kernel", "kernel": "bartlett", "bandwidth": 10}
EXOG = ["Prem1", "dPrem1", "sigma1", "dPrem1_x_sigma1"]


def lag_controls(frame: pd.DataFrame) -> pd.DataFrame:
    """Griffin and Shams's (2020) four controls, EXOG, from the frame's own Prem, dPrem and
    sigma."""
    frame["Prem1"], frame["dPrem1"] = frame["Prem"].shift(1), frame["dPrem"].shift(1)
    frame["sigma1"] = frame["sigma"].shift(1)
    frame["dPrem1_x_sigma1"] = frame["dPrem1"] * frame["sigma1"]
    return frame


def winsorize(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each column clipped at its own WINSOR quantiles over the frame's rows, `t_panel`'s bounds."""
    frame = frame.copy()
    for col in cols:
        frame[col] = frame[col].clip(*frame[col].quantile(list(WINSOR)))
    return frame


def winsorize_by_year(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Each column clipped at its own WINSOR quantiles within each calendar year of the rows."""
    by_year = frame[cols].groupby(frame.index.year)
    lo, hi = by_year.transform("quantile", WINSOR[0]), by_year.transform("quantile", WINSOR[1])
    return frame.assign(**{col: frame[col].clip(lo[col], hi[col]) for col in cols})


def standardise(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return (frame[cols] - frame[cols].mean()) / frame[cols].std()


def one_header_row(panel: tuple[str, pd.DataFrame]) -> tuple[str, pd.DataFrame]:
    """A panel of one window per asset needs no window row: its columns are numbered from 1
    beside their assets."""
    title, frame = panel
    frame = frame.copy()
    frame.columns = [rf"\makecell{{({n}) \\ {group}}}"
                     for n, (group, _) in enumerate(frame.columns, 1)]
    return title, frame


# 2019, before Upbit's USDT/KRW listing existed. BTC, ETH, XRP and TRX are the only assets
# whose own price and own on-chain reserve both reach back this far (Table
# \ref{tab:v9-tA-coverage}); XRP's reserve is the XRP Ledger's own payments, the rest Arkham's.
YEAR_2019 = ("2019-01-01", "2019-12-31")
ASSETS_2019 = (("btc", "K", "K"), ("eth", "eth", "K_{ETH}"), ("xrp", "xrp", "K_{XRP}"),
              ("trx", "trx", "K_{TRX}"))


def _design_2019(asset: str, prem: str) -> pd.DataFrame:
    frame = prices.premium_daily("upbit", prem).rename(columns={prem: "Prem", f"d{prem}": "dPrem"})
    frame = frame.join(crypto_net(asset, "upbit"))
    lag_controls(frame)
    frame = frame.dropna(subset=["dPrem", "dRsv"] + EXOG).loc[YEAR_2019[0]:YEAR_2019[1]]
    return winsorize(frame[~frame.index.isin(hacks.suspended_days(asset, "upbit"))], ["dRsv"])


ROWS_2019 = ((r"$\Delta \mathit{Reserve}_{i,v,t}$ ($\beta$)", "dRsv"),
             (r"$\mathit{Prem}_{i,t-1}$ ($\gamma_{0}$)", "Prem1"),
             (r"$\sigma_{i,t-1}$ ($\gamma_{1}$)", "sigma1"),
             (r"$\Delta \mathit{Prem}_{i,t-1}$ ($\gamma_{2}$)", "dPrem1"),
             (r"$\Delta \mathit{Prem}_{i,t-1}\sigma_{i,t-1}$ ($\gamma_{3}$)", "dPrem1_x_sigma1"),
             (r"$\alpha$", "const"))
ROWS_2019_ORDER = [label for label, _ in ROWS_2019] + ["Observations", r"Adjusted $R^{2}$"]


def fit_2019(frame: pd.DataFrame) -> dict[str, str]:
    """The reduced form: `dRsv` enters where `NetSide` would, uninstrumented -- 2019 has nothing
    to instrument it with."""
    z = standardise(frame, ["dPrem", "dRsv"] + EXOG)
    controls = sm.add_constant(z[EXOG], has_constant="add")
    model = IV2SLS(z["dPrem"], controls.join(z[["dRsv"]]), None, None).fit(**COV)
    out = {label: coef(model, key, "+.3f") for label, key in ROWS_2019}
    out["Observations"] = count(model)
    out[r"Adjusted $R^{2}$"] = f"{model.rsquared_adj:+.3f}"
    return out


def panels_2019(fit, rows: list[str]) -> tuple[str, pd.DataFrame]:
    """t_carrier: one column per asset, numbered from 1 -- 2019 has no window variants to span --
    titled with its own sample period."""
    cols, days = {}, []
    for asset, prem, symbol in ASSETS_2019:
        frame = _design_2019(asset, prem)
        days.append(frame.index)
        cols[(netflow_tag(asset, rf"$\Delta {symbol}$"), "")] = fit(frame)
    return one_header_row((tex.period(days[0].append(days[1:])),
                           pd.DataFrame(cols).reindex(rows)))


# The four controls every design here carries (Griffin and Shams's (2020) own set), folded into
# one vector so no equation has to spell all four out beside its own alpha/beta/instrument.
CONTROLS = (
    r"W_{i,t-1} = \left(\mathit{Prem}_{i,t-1},\ \sigma_{i,t-1},\ \Delta \mathit{Prem}_{i,t-1},\ "
    r"\Delta \mathit{Prem}_{i,t-1}\sigma_{i,t-1}\right)', \qquad "
    r"\gamma = \left(\gamma_{0},\gamma_{1},\gamma_{2},\gamma_{3}\right)'")
