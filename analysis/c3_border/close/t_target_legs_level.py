"""The paper's three flow fits again with the premium's level a bin earlier among the controls, a
check that the flows' coefficients are not the premium's own mean reversion: Upbit's K on each
crypto's NetBuy (Panel A) and D on each crypto's NetIn (Panel B, to its right), every bin then after
a fall and after a rise, as the kimchi and dollar regime tables fit them, a row per crypto, and each
exchange's D on its USDT NetIn on its bins 10 bp or more from one dollar, as the exchange table
does. The level enters in percent, neither clipped nor standardized, so its coefficient prints at
three decimals; the main tables keep Griffin and Shams's controls without it.

-> output/tables/c3_border/close/t_target_legs_level_slide (Upbit),
   t_target_legs_level_exchange_slide (by exchange)
"""
from __future__ import annotations

import pandas as pd

from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from analysis.c3_border.close import t_target_legs_dollar_regime as dollar
from analysis.c3_border.close import t_target_legs_kimchi_regime as kimchi
from core.io.rawdata import group_of
from core.render import tex

LEVEL = (r"$\mathit{Premium}_{t-1}$", "Prem1_pct")
# A row per crypto, BTC's first, its panel's title naming the flow, as the gross table's.
CRYPTOS = ("btc", *dollar.VEHICLES)
PANELS = (("Panel A. Kimchi premium on order flow", kimchi.design,
           tuple((c.upper(), f"NBuy_{c}") for c in CRYPTOS)),
          ("Panel B. Dollar premium on deposits", dollar.design,
           tuple((c.upper(), f"dRsv_{c}") for c in CRYPTOS)))


def with_level(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` beside its premium a bin earlier in percent, the bp level over 100."""
    return frame.assign(**{LEVEL[1]: frame["Prem1"] / 100})


if __name__ == "__main__":
    group = group_of(__file__)
    dollar.write(tuple((title, with_level(design()), legs, "-") for title, design, legs in PANELS),
                 "t_target_legs_level", group, extra=(LEVEL,))
    _, frames, heads = exchange.by_volume()
    frames = {book: with_level(frame) for book, frame in frames.items()}
    tex.write_tabular(tex.shade_significant([("", exchange.table(frames, heads, extra=(LEVEL,)))],
                                            frozenset({exchange.NIN[0], exchange.CROSS[0]})),
                      "t_target_legs_level_exchange_slide", group=group)
