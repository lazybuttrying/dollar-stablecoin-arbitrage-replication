"""D on the five cryptos' own Upbit NetIn 10 minutes earlier, BTC's first as in the kimchi
regime table, fitted together, on the bins Upbit's USDT/KRW book prints in (as the exchange
table's): over every 10 minutes, after a fall and after a rise of D. Winsorized as H3's exchange
table: the change, its sigma and each NetIn, no minute floored, clipped over the whole window before
their lags, NetIn then standardized over it, martial law's hours kept. Then the same fit with
each crypto's gross deposits, In alone, in its NetIn's place on the bins whose D a bin earlier sits
BAND bp or more above one dollar, and its gross withdrawals, Out alone, on those BAND bp or more below.

-> output/tables/c3_border/close/t_target_legs_dollar_regime_slide,
   t_target_legs_dollar_regime_sd_slide (the same three columns, USDT's NetIn standard deviation
   in million USDT on its last row, for papers_dollar's Table 5),
   t_target_legs_dollar_regime_inflow_slide (Panel A In, Panel B Out to its right, other Korean
   venues in as NetIn keeps them, each clipped and standardized as NetIn),
   t_target_legs_dollar_regime_sides_stats_slide (In and Out apart, each on its gross panel's bins
   and with its own N, as the kimchi regime's stats table keeps NetBuy)
"""
from __future__ import annotations

import pandas as pd

from analysis.c3_border.close.t_target_legs import TEN, keep
from analysis.c3_border.close.t_target_legs_dollar_netside import CONTROLS
from analysis.c3_border.close.t_target_legs_dollar_netside_exchange import BAND, past_band, traded_premium
from core.io.corridors import ratio
from core.io.upbit import reserve_net_btc_binned, reserve_sides_btc_binned
from core.io.rawdata import group_of
from core.render import tex
from core.stats import bin_legs, target
from core.stats.fit import cell, coef, count

CRYPTOS = ("usdt", "btc", "eth", "xrp", "doge")
VEHICLES = tuple(c for c in CRYPTOS if c != "btc")
# A month short of bin_legs.END, for a cleaner cut.
LAST = pd.Timestamp("2026-09-01")
WINDOW = (pd.Timestamp(target.TODAY[0]), LAST)
# (header, the sign of D's lagged change as t_target_legs's; 0 keeps every bin)
COLUMNS = (("Full", 0), ("Lag Neg", -1), ("Lag Pos", 1))
# Section 4.3 reads USDT's coefficient in dollars on this row of Table 5.
SD_ROW = r"SD of $\mathit{NetIn}_{USDT}$ (mn USDT)"


# (row, design's column) per leg in Table 3's order; design's dRsv_<c> is the NetIn.
LEGS = tuple((rf"$\mathit{{NetIn}}_{{{c.upper()},t-1}}$", f"dRsv_{c}") for c in ("btc", *VEHICLES))
# The gross table's panels sit side by side, so a row is the crypto alone, its panel's title naming
# the flow.
INFLOWS = tuple((c.upper(), f"In_{c}") for c in ("btc", *VEHICLES))
OUTFLOWS = tuple((c.upper(), f"Out_{c}") for c in ("btc", *VEHICLES))
# (panel title, legs, the side of one dollar D sat on a bin earlier, the sign shaded): deposits sell
# into a premium, withdrawals buy into a discount.
GROSS = ((rf"Panel A. $\mathit{{In}}_{{x,t-1}}$, $\PDi{{t-1}} \geq {BAND:.0f}$ bp", INFLOWS, 1, "-"),
         (rf"Panel B. $\mathit{{Out}}_{{x,t-1}}$, $\PDi{{t-1}} \leq -{BAND:.0f}$ bp", OUTFLOWS, -1, "+"))
# The stats tables' column per crypto, BTC's first.
HEADS = {c: ("", rf"\textbf{{{c.upper()}}}") for c in ("btc", *VEHICLES)}
# (panel title, side, the side of one dollar D sat on a bin earlier): each on its gross panel's bins.
# The unit (BTC) sits in the paper's floatdesc: with it, Panel B's title outran the five columns.
SIDES = ((rf"Panel A. $\mathit{{In}}_{{x,t-1}}$, $\PDi{{t-1}} \geq {BAND:.0f}$ bp", "In", 1),
         (rf"Panel B. $\mathit{{Out}}_{{x,t-1}}$, $\PDi{{t-1}} \leq -{BAND:.0f}$ bp", "Out", -1))


def usdt_sd() -> float:
    """USDT's NetIn standard deviation as the fits scale it, in million USDT: over the window,
    clipped in BTC as `bin_legs.winsorized_leg` takes it and valued back at the bin's own USDT/BTC
    price."""
    lo, hi = WINDOW
    series = reserve_net_btc_binned("usdt", TEN, domestic=True, floored=False)
    clipped = bin_legs.clipped(series[(series.index >= lo) & (series.index < hi)])
    usdt = clipped / ratio("usdt").resample(TEN).mean().reindex(clipped.index).ffill()
    return usdt.std() / 1e6


def design() -> pd.DataFrame:
    """D's design on the bins Upbit's USDT/KRW book prints in, as the exchange table's: a carried
    level's zero change no observation."""
    frame = bin_legs.design("D", CRYPTOS, lag=1, freq=TEN, window=WINDOW, winsor=True, floored=False)
    return frame[traded_premium("upbit", frame.index).notna()]


def with_sides(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` beside each crypto's In and Out a bin earlier, its NetIn's transfers, floors, clipping
    and scaling, on `frame`'s bins."""
    sides = {c: reserve_sides_btc_binned(c, TEN, domestic=True, floored=False) for c in CRYPTOS}
    gross = pd.DataFrame({f"{side}_{c}": bin_legs.winsorized_leg(sides[c][side], TEN, 1, WINDOW)
                          for c in CRYPTOS for side in ("In", "Out")})
    return frame.join(gross).dropna(subset=list(gross))


def table(frame: pd.DataFrame, legs: tuple[tuple[str, str], ...], title: str = "", first: int = 1,
          extra: tuple[tuple[str, str], ...] = ()) -> pd.DataFrame:
    """One column per sign of the premium's lagged change under `title`, numbered from `first`,
    every leg in its whole window's sds in one fit with the controls, `extra`'s (row, column) among
    them; the legs' rows first, then `extra`'s, then the controls'."""
    keys = tuple(key for _, key in legs)
    controls = (*extra, *CONTROLS)
    cols = {}
    for k, (head, sign) in enumerate(COLUMNS, first):
        res = bin_legs.fit_legs(keep(frame, None, None, sign), keys, bin_legs.COV, "fPrem",
                                standardize=False, extra=tuple(key for _, key in extra))
        cols[(title, rf"\makecell{{({k}) \\ {head}}}")] = {
            **{name: cell(res.params[key], res.tstats[key], "+.3f") for name, key in legs},
            **{name: coef(res, key, "+.3f") for name, key in controls if key in res.params},
            target.N_ROW: count(res), target.R2_ROW: f"{res.rsquared_adj:+.3f}"}
    rows = [name for name, _ in legs] + [name for name, _ in controls] + [target.N_ROW, target.R2_ROW]
    body = pd.DataFrame(cols).reindex(rows).fillna("")
    return body[(body != "").any(axis=1)]


def write(panels: tuple[tuple[str, pd.DataFrame, tuple[tuple[str, str], ...], str], ...], name: str,
          group: str, extra: tuple[tuple[str, str], ...] = (),
          rows: tuple[tuple[str, str], ...] = ()) -> None:
    """Each (title, frame, legs, sign) panel's `table` side by side under its title, columns numbered
    on across them, `extra` among each fit's controls, to `<name>_slide`; its legs' cells
    significant with `sign` shaded, then each (row, value) of `rows` across every column."""
    bodies = [tex.shade_significant([("", table(frame, legs, title, 1 + i * len(COLUMNS), extra))],
                                    frozenset(row for row, _ in legs), sign)[0][1]
              for i, (title, frame, legs, sign) in enumerate(panels)]
    body = pd.concat(bodies, axis=1).fillna("")
    for row, value in rows:
        body.loc[row] = value
    tex.write_tabular([("", body)], f"{name}_slide", group=group)


def side_stats(frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Each crypto's In and Out a bin earlier in BTC, one panel each, on the fit's bins its gross panel
    keeps (`past_band`), each on its bins with a deposit or a withdrawal, no minute floored, neither
    clipped nor standardized; percentiles 1, 25, 50, 75 and 99 and skewness."""
    lagged = {c: reserve_sides_btc_binned(c, TEN, domestic=True, floored=False).shift(1, freq=TEN)
              for c in HEADS}
    columns = pd.MultiIndex.from_tuples(HEADS.values())

    def panel(side: str, band_side: int) -> pd.DataFrame:
        kept = past_band(frame, band_side).dropna(subset=["fPrem"]).index
        series = {c: lagged[c][side].reindex(kept) for c in HEADS}
        return pd.DataFrame([tex.summary(s[s > 0], 2, percentiles=tex.PERCENTILES, skew=True)
                             for s in series.values()], index=columns).T

    return [(title, panel(side, band_side)) for title, side, band_side in SIDES]


if __name__ == "__main__":
    frame = design()
    write((("", frame, LEGS, "-"),), "t_target_legs_dollar_regime", group_of(__file__))
    write((("", frame, LEGS, "-"),), "t_target_legs_dollar_regime_sd", group_of(__file__),
          rows=((SD_ROW, f"{usdt_sd():.2f}"),))
    gross = with_sides(frame)
    write(tuple((title, past_band(gross, side), legs, sign) for title, legs, side, sign in GROSS),
          "t_target_legs_dollar_regime_inflow", group_of(__file__))
    tex.write_tabular(side_stats(frame), "t_target_legs_dollar_regime_sides_stats_slide",
                      group=group_of(__file__), header_once=True)
