"""Which crypto is the vehicle for BTC's own arbitrage across the won's border: the kimchi premium
K beside the day's BTC-in-j-out round trip through each candidate vehicle j, positive when it
runs, t_target."""
from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS

from core.io import prices, rawdata, upbit
from core.io.onchain import FEE_DISCOUNTS, MINUTE_END, crypto_net, post_listing
from core.render import notation, tex
from core.stats import iv
from core.stats.fit import coef, count

# Each column: (key, vehicle j, target i, premium). The vehicles are every crypto with both its own
# Upbit trade ticks and its own on-chain reserve after the listing (EOS has no trade book,
# tA_coverage). The first column is BTC's own leg alone, j's flow zero; the last is USDT's
# own leg alone on its own premium D, the same round trip read from the USDT side.
COLUMNS = (("btc", None, "btc", "K"),
           *((j, j, "btc", "K") for j in ("usdt", "eth", "xrp", "sol", "link", "avax", "trx",
                                        "doge")),
           ("dD", None, "usdt", "D"))
LABEL = {"btc": "0", "dD": r"$\Delta D$"}
TODAY = (post_listing("upbit")[0], MINUTE_END)
# Before Upbit's own listing: its trade-tick archive opens on 2022-05-01, and USDT has no KRW
# book on Upbit yet, so neither its vehicle column nor D exists. PAST runs through 2023, three
# weeks past Bithumb's own listing (2023-12-07).
PAST = ("2022-05-01", "2023-12-31")
PAST_MISSING = frozenset({"usdt", "dD"})
# t_target_usdt reports the two USDT columns, first stage beside second; t_target the rest.
USDT = tuple(c for c in COLUMNS if c[0] in PAST_MISSING)
OTHERS = tuple(c for c in COLUMNS if c[0] not in PAST_MISSING)
# Griffin and Shams's controls less the lagged level of the premium, in both stages.
EXOG = [c for c in iv.EXOG if c != "Prem1"]
# HC1: White's heteroskedasticity-robust errors scaled by n/(n-k), statsmodels' HC1 to 1e-15;
# linearmodels' plain "robust" is HC0. t_carrier keeps iv.COV's Newey-West.
COV = {"cov_type": "robust", "debiased": True}

# The round trip through j, printed: the NetSide version is the regressor, the dRsv version its
# instrument.
FLOW = r"\mathit{ArbFlow}^{\mathit{NetSide}}_{j,t}"
FLOW_HAT = r"\mathit{ArbFlow}^{\widehat{\mathit{NetSide}}}_{j,t}"
FLOW_IV = r"\mathit{ArbFlow}^{\Delta\mathit{Reserve}}_{j,t}"

ROWS = ((rf"${FLOW_HAT}$" + "\n" + r"($\beta$)", "ArbFlowNetSide"),
        (r"$\sigma_{t-1}$ ($\gamma_{1}$)", "sigma1"),
        (r"$\Delta K_{t-1}$ ($\gamma_{2}$)", "dPrem1"),
        (r"$\Delta K_{t-1}\sigma_{t-1}$ ($\gamma_{3}$)", "dPrem1_x_sigma1"),
        (r"$FeeDC_{j,t}$ ($\delta$)", "FeeDC"),
        (r"$\alpha$", "const"))
BETA_ROW = ROWS[0][0]
CHI2_ROW, ENDOG_ROW = r"First-stage $\chi^{2}(1)$", r"Endogeneity test, $p$"
N_ROW, R2_ROW = "Observations", r"Adjusted $R^{2}$"
STATS = [CHI2_ROW, ENDOG_ROW, N_ROW, R2_ROW]
ROWS_ORDER = [label for label, _ in ROWS] + STATS

# Both stages and the OLS in one table share a row per regressor, so a row names its variable,
# not its coefficient: the instrument fills the first stage's row, the fitted round trip the
# second stage's, USDT's own NetSide and dRsv the OLS's. Its columns price two premia, K and
# USDT's own D, so a row names the premium Prem.
HAT_ROW = rf"${FLOW_HAT}$" + "\n" + r"($\beta$)"
OWN = ("NetSide_i", "dRsv_i")
STAGE_ROWS = ((rf"${FLOW_IV}$" + "\n" + r"($\pi_{1}$)", "ArbFlowdRsv"),
              (HAT_ROW, "ArbFlowNetSide"),
              (r"$\mathit{NSell}_{USDT,t}$" + "\n" + r"($b_{1}$)", "NetSide_i"),
              (r"$\mathit{NIn}_{USDT,t}$" + "\n" + r"($b_{2}$)", "dRsv_i"),
              (r"$\sigma_{t-1}$", "sigma1"),
              (r"$\Delta \mathit{Prem}_{t-1}$", "dPrem1"),
              (r"$\Delta \mathit{Prem}_{t-1}\sigma_{t-1}$", "dPrem1_x_sigma1"),
              (r"$FeeDC_{j,t}$", "FeeDC"),
              ("Constant", "const"))
STAGE_ORDER = [label for label, _ in STAGE_ROWS] + STATS
TWO_SLS = "Panel A. Kimchi premium, USDT as a vehicle"
OLS = "Panel B. Dollar premium, USDT as a target"
FIRST_COL = (TWO_SLS, r"\makecell{(1) \\ First stage}")
SECOND_COL = (TWO_SLS, r"\makecell{(2) \\ Second stage}")
OLS_COL = (OLS, r"\makecell{(3) \\ $\Delta D$}")


def spec(fee: bool, prem: str = "K", ols: str = "") -> str:
    """The round trip's two stages on premium `prem`, the fee dummy only where a column carries
    it; with `ols`, that premium by OLS on the round trip and its netflow together too, W then
    built from each column's own premium."""
    first, second = (r" + \pi_{2}\,FeeDC_{j,t}", r" + \delta\,FeeDC_{j,t}") if fee else ("", "")
    lag = r"\Delta " + (r"\mathit{Prem}" if ols else prem) + r"_{t-1}"
    rf = (r" \\ \text{OLS:}\;\; \Delta " + ols + r"_{t} = b_{0} + b_{1}\,\mathit{NSell}_{USDT,t}"
          r" + b_{2}\,\mathit{NIn}_{USDT,t} + \lambda'W_{t-1}"
          + (r" + b_{3}\,FeeDC_{j,t}" if fee else "") + r" + e_{t}" if ols else "")
    target = r"i = \mathit{BTC}"
    return (
        notation.ARBFLOW + r", \qquad " + target + r" \\ " + notation.NETSIDE + r", \qquad "
        + notation.DRSV + r",\ \text{at Upbit} \\ " + notation.LEGS + r" \\ "
        r"W_{t-1} = \left(\sigma_{t-1},\ " + lag + r",\ " + lag + r"\sigma_{t-1}"
        r"\right)', \qquad \gamma = \left(\gamma_{1},\gamma_{2},\gamma_{3}\right)'"
        + tex.SPEC_GAP +
        r"\text{1st stage:}\;\; " + FLOW + r" = \pi_{0} + \pi_{1}\," + FLOW_IV + r" + "
        r"\pi'W_{t-1}" + first + r" + u_{t} \\ "
        r"\text{2nd stage:}\;\; \Delta " + prem + r"_{t} = \alpha + \beta\," + FLOW_HAT + r" + "
        r"\gamma'W_{t-1}" + second + r" + \varepsilon_{t}" + rf)


def _flows(crypto: str) -> pd.DataFrame:
    """A crypto's own daily NetSide and dRsv, in its own units."""
    return pd.DataFrame({"dRsv": crypto_net(crypto, "upbit"),
                         "NetSide": rawdata.daily(crypto)["NetSide"]})


def _usdt_price(crypto: str, index: pd.Index) -> pd.Series:
    if crypto == "usdt":
        return pd.Series(1.0, index=index)
    return prices.close_daily(crypto).reindex(index)


def design(j: str | None, i: str, prem: str,
           window: tuple[str, str] = TODAY) -> pd.DataFrame:
    """`prem`'s own daily change beside half vehicle j's flow less target i's, each leg its own
    quantity and j's put in i's units at the day's Binance closes, P^{j/i} = P^{j/USDT} /
    P^{i/USDT}: i brought in and sold while j is bought and sent out is one round trip, and it
    nets positive. Flows are not winsorized and the martial-law day stays in. With no j the j leg
    is zero, i's own leg alone."""
    frame = prices.premium_daily("upbit", prem, keep_martial_law=True)
    frame = frame.rename(columns={prem: "Prem", f"d{prem}": "dPrem"})
    iv.lag_controls(frame)
    legs = _flows(i).add_suffix("_i")
    if j is not None:
        legs = _flows(j).add_suffix("_j").join(legs)
    frame = frame.join(legs)
    rate = (_usdt_price(j, frame.index) / _usdt_price(i, frame.index) if j is not None
            else pd.Series(0.0, index=frame.index))
    frame = frame[rate.notna()].dropna(subset=["dPrem", *legs.columns, *EXOG])
    frame = frame.loc[slice(*window)]
    for leg in ("NetSide", "dRsv"):
        own = frame[f"{leg}_j"] * rate.reindex(frame.index) if j is not None else 0.0
        frame[f"ArbFlow{leg}"] = (own - frame[f"{leg}_i"]) / 2
    frame["FeeDC"] = 0.0
    if "usdt" in (j, i):
        for lo, hi in FEE_DISCOUNTS:
            frame.loc[lo:hi, "FeeDC"] = 1.0
    return frame


def _standardised(frame: pd.DataFrame, flows: tuple[str, ...] = ("ArbFlowNetSide", "ArbFlowdRsv")
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The frame standardized, and its controls with a constant; the fee dummy enters only where
    it is ever 1."""
    z = iv.standardise(frame, ["dPrem", *flows] + EXOG)
    exog = EXOG + (["FeeDC"] if frame["FeeDC"].any() else [])
    return z, sm.add_constant(z[EXOG].assign(FeeDC=frame["FeeDC"])[exog], has_constant="add")


def estimate(frame: pd.DataFrame):
    """The round trip, instrumented by its own on-chain netflow, on K's same-day change."""
    z, exog = _standardised(frame)
    return IV2SLS(z["dPrem"], exog, z[["ArbFlowNetSide"]], z[["ArbFlowdRsv"]]).fit(**COV)


def ols(frame: pd.DataFrame, flows: tuple[str, ...] = OWN):
    """The premium on its crypto's own trading and netflow together, uninstrumented: for D the
    netflow can move the premium through Upbit's own USDT stock, not only through the trading."""
    z, exog = _standardised(frame, OWN)
    # Negated as USDT's own leg enters ArbFlow, (0 - Flow)/2: positive is USDT sold on Upbit and
    # sent in, so the sign reads as the round trip's does in (1) and (2).
    return IV2SLS(z["dPrem"], exog.join(-z[list(flows)]), None, None).fit(**COV)


def design_btc(j: str | None, i: str, prem: str,
               window: tuple[str, str] = TODAY) -> pd.DataFrame:
    """`design` with every leg in BTC, NetSide each minute's won over that minute's BTC/KRW and
    dRsv at the day's mean price over BTC/KRW's, so the round trip is j's BTC less i's, no price
    ratio between them; each dRsv winsorized within each calendar year, as bin_legs's."""
    frame = design(j, i, prem, window)
    sides = [(side, crypto) for side, crypto in (("i", i), ("j", j)) if crypto is not None]
    for leg, in_btc_of in (("NetSide", upbit.net_side), ("dRsv", upbit.reserve_net)):
        for side, crypto in sides:
            series = in_btc_of(crypto)
            day = pd.DatetimeIndex(series.index).tz_localize(None).normalize()
            frame[f"{leg}_{side}"] = series.set_axis(day).reindex(frame.index)
    frame = frame.dropna(subset=[f"{leg}_{side}" for leg in ("NetSide", "dRsv") for side, _ in sides])
    frame = iv.winsorize_by_year(frame, [f"dRsv_{side}" for side, _ in sides])
    for leg in ("NetSide", "dRsv"):
        own = frame[f"{leg}_j"] if j is not None else 0.0
        frame[f"ArbFlow{leg}"] = (own - frame[f"{leg}_i"]) / 2
    return frame


def _coefs(model, rows) -> dict[str, str]:
    return {label: coef(model, key, "+.3f") if key in model.params else "--"
            for label, key in rows}


def _chi2(res) -> str:
    return f"{res.first_stage.diagnostics.loc['ArbFlowNetSide', 'f.stat']:.1f}"


def _endog(res) -> str:
    # linearmodels' "Wooldridge regression" test is Stata's robust regression-based test
    # (`estat endogenous`, r(regF)), not Wooldridge's score test.
    return f"{res.wooldridge_regression.pval:.3f}"


def fit(frame: pd.DataFrame) -> dict[str, str]:
    res = estimate(frame)
    return {**_coefs(res, ROWS), CHI2_ROW: _chi2(res), ENDOG_ROW: _endog(res),
            N_ROW: count(res), R2_ROW: f"{res.rsquared_adj:+.3f}"}


def label(key: str) -> str:
    return LABEL.get(key, key.upper())


def _header(n: int, key: str) -> str:
    return rf"\makecell{{({n}) \\ {label(key)}}}"


def _drop_empty_fee(frame: pd.DataFrame, rows) -> pd.DataFrame:
    fee_row = next(label for label, key in rows if key == "FeeDC")
    return frame.drop(index=fee_row) if (frame.loc[fee_row] == "--").all() else frame


def panel(label: str, window: tuple[str, str],
          columns: tuple = OTHERS) -> tuple[str, pd.DataFrame]:
    """One column per entry of `columns` over `window`, numbered from 1; titled `label` and the
    sample's own first and last day. A FeeDC row only where some column carries the dummy."""
    cols, days = {}, []
    for n, (key, j, i, prem) in enumerate(columns, 1):
        frame = design_btc(j, i, prem, window)
        days.append(frame.index)
        cols[_header(n, key)] = fit(frame)
    frame = _drop_empty_fee(pd.DataFrame(cols).reindex(ROWS_ORDER), ROWS)
    return f"{label}. " + tex.period(days[0].append(days[1:])), frame


def stages(window: tuple[str, str] = TODAY) -> tuple[str, pd.DataFrame]:
    """USDT's round trip on K, its first stage beside its second; then USDT's own NetSide and
    dRsv on D by OLS, the trading and the netflow together."""
    (_, j, i, prem), (_, own_j, own_i, own_prem) = USDT
    frame = design_btc(j, i, prem, window)
    own = design_btc(own_j, own_i, own_prem, window)
    res, fit_own = estimate(frame), ols(own)
    fs = res.first_stage.individual["ArbFlowNetSide"]
    table = pd.DataFrame({
        FIRST_COL: {**_coefs(fs, STAGE_ROWS), CHI2_ROW: _chi2(res), ENDOG_ROW: "",
                    N_ROW: count(fs), R2_ROW: f"{fs.rsquared_adj:+.3f}"},
        SECOND_COL: {**_coefs(res, STAGE_ROWS), CHI2_ROW: "", ENDOG_ROW: _endog(res),
                     N_ROW: count(res), R2_ROW: f"{res.rsquared_adj:+.3f}"},
        OLS_COL: {**_coefs(fit_own, STAGE_ROWS),
                  CHI2_ROW: "", ENDOG_ROW: "", N_ROW: count(fit_own),
                  R2_ROW: f"{fit_own.rsquared_adj:+.3f}"}}).reindex(STAGE_ORDER).fillna("--")
    return tex.period(frame.index.append(own.index)), _drop_empty_fee(table, STAGE_ROWS)


def _shaded(beta: str, chi2: str) -> str:
    # 5 percent or better, either sign, on a first stage above 10: the round trip runs with K
    # after the listing and against it before.
    strong = "**" in beta.split("\n")[0] and chi2 != "--" and float(chi2) > 10
    return tex.shaded(beta) if strong else beta


def shade_panel(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[BETA_ROW] = [_shaded(b, c)
                           for b, c in zip(frame.loc[BETA_ROW], frame.loc[CHI2_ROW])]
    return frame


def shade_stages(frame: pd.DataFrame) -> pd.DataFrame:
    frame.loc[HAT_ROW, SECOND_COL] = _shaded(frame.loc[HAT_ROW, SECOND_COL],
                                             frame.loc[CHI2_ROW, FIRST_COL])
    # USDT's own netflow on D at 5 percent or better, either sign: the OLS has no first stage.
    netflow = next(label for label, key in STAGE_ROWS if key == "dRsv_i")
    if "**" in frame.loc[netflow, OLS_COL].split("\n")[0]:
        frame.loc[netflow, OLS_COL] = tex.shaded(frame.loc[netflow, OLS_COL])
    return frame
