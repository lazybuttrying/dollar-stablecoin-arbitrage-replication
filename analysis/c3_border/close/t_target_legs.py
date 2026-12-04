"""Each premium on BTC's and USDT's own Upbit legs in BTC, the Tether Treasury's own transfers left out: K on BTC's, D on USDT's and C on both
by the hour; then D on USDT's ten minutes earlier, read as BTC's are (NIn), over every
bin, the 72 hours after a Tether Treasury issuance into Upbit and the rest, as Griffin and Shams's
Table II splits on Tether issuances; then K
on BTC's legs beside a vehicle j's, USDT, XRP, ETH or DOGE, a bin earlier by ten minutes and the
hour, and apart the same day.
Every column of one bin on the bins all of them share, the other bins kept to the hours.
t_target_legs_stats_slide: those half-hours' legs with offshore exchanges (Panel A), with Binance
and Bybit alone (Panel B) and with the other Korean ones (Panel C), then K (Panel D).

-> output/tables/c3_border/close/t_target_legs_slide, t_target_legs_dollar_slide,
   t_target_legs_kimchi_slide, t_target_legs_stats_slide
"""

import pandas as pd

from core.io import upbit
from core.io.rawdata import group_of
from core.io.treasury import after_issuance
from core.render import tex
from core.stats import corridor_legs, bin_legs, target
from core.stats.fit import cell, coef, count, stars

BOTH = ("btc", "usdt")
VEHICLES = tuple((name, ("btc", name.lower())) for name in ("USDT", "XRP", "ETH", "DOGE"))
THIRTY, TEN = "30min", "10min"
SAMPLE = "After USDT/KRW listing"
# (header, premium, cryptos, lag in bins, bin)
TABLE = ((r"\makecell{(1) \\ Kimchi \\ $x$ = BTC}", "K", ("btc",), 0, THIRTY),
         (r"\makecell{(2) \\ Dollar \\ $x$ = USDT}", "D", ("usdt",), 0, THIRTY),
         (r"\makecell{(3) \\ Crypto \\ $x$ = BTC, USDT}", "C", BOTH, 0, THIRTY))
# (header, premium, cryptos, lag, bin, (after an issuance, sign of the lagged change)): Griffin and Shams's
# Table II columns: Issuance the 72 hours after an issuance and No Issuance the rest, Lag Neg and Lag Pos the
# bins after a fall and after a rise, and Lag Neg, Issuance a fall within the 72 hours; a panel for each
# bin.
DOLLAR_STEPS = (("30 min", THIRTY),)
DOLLAR = tuple(((unit, rf"\makecell{{({n}) \\ {head}}}"), "D", ("usdt",), 1, step, sample)
               for unit, step in DOLLAR_STEPS
               for n, (head, sample) in enumerate((
                   ("Issuance", (True, 0)),
                   ("No Issuance", (False, 0)),
                   ("Lag Neg", (None, -1)),
                   ("Lag Pos", (None, 1)),
                   ("Lag Neg, Issuance", (True, -1))), 1))
# (group, member) headers: USDT's ten-minute and half-hour columns side by side, each other
# vehicle's half-hour one, its legs a bin earlier.
STEPS = {"USDT": (("10 min", TEN), ("30 min", THIRTY))}
KIMCHI = tuple(((rf"$j$ = {name}", rf"\makecell{{({n}) \\ {unit}}}"), "K", cryptos, 1, step)
               for n, (name, cryptos, unit, step) in enumerate(
                   ((name, cryptos, unit, step) for name, cryptos in VEHICLES
                    for unit, step in STEPS.get(name, (("30 min", THIRTY),))), 1))
CONTROLS = ((r"$\sigma_{t-1}$", "sigma1"),
            (r"$\Delta\mathit{Premium}_{t-1}$", "dPrem1"),
            (r"$\Delta\mathit{Premium}_{t-1}\sigma_{t-1}$", "dPrem1_x_sigma1"),
            (r"$FeeDC_{j,t}$", "FeeDC"),
            ("Constant", "const"))
# The round trip's legs in order, keyed by whether the crypto is BTC: buy the vehicle, send it
# out, take BTC in, sell it.
TRIP = {False: "NOut", True: "NIn"}


def _legs(cryptos: tuple[str, ...], when: str, vehicle: bool,
          targets: tuple[str, ...] = ("btc",)) -> tuple[tuple[str, str, float], ...]:
    """Each crypto's row in the round trip's order and the sign its fitted leg takes: a vehicle's
    NOut = -NIn first, then a target's NIn as fitted. With `vehicle`, the non-BTC rows read j, so
    the columns of different vehicles share them."""
    rows = []
    for c in sorted(cryptos, key=lambda c: c in targets):
        own = c in targets
        who = "j" if vehicle and c != "btc" else c.upper()
        rows.append((rf"$\mathit{{{TRIP[own]}}}_{{{who},{when}}}$", f"dRsv_{c}", 1.0 if own else -1.0))
    return tuple(rows)


def table(columns: tuple, fits: list, when: str = "t", vehicle: bool = False, shade: int = 0,
          targets: tuple[str, ...] = ("btc",)) -> tuple[str, pd.DataFrame]:
    """One column per fit, its legs dated `when` (t+h shares one row per leg across the lags,
    the column naming h and its bin): a leg's key names no lag. With `shade` +1 (-1), a column
    whose vehicle NOut is positive (negative) and significant at 5 percent shades it."""
    cols, rank = {}, {}
    for (head, _, cryptos, *_), res in zip(columns, fits):
        own = _legs(cryptos, when, vehicle, targets)
        for i, (label, key, sign) in enumerate(own):
            if key in res.params:
                rank.setdefault(label, (sign > 0, i))
        cells = {label: cell(sign * res.params[key], sign * res.tstats[key], "+.3f")
                 for label, key, sign in own if key in res.params}
        trip = [(label, sign * res.tstats[key]) for label, key, sign in own
                if sign < 0 and key in res.params]
        if shade and trip and all(t * shade > 0 and "**" in stars(t) for _, t in trip):
            cells |= {label: tex.shaded(cells[label]) for label, _ in trip}
        cols[head] = {**cells, **{label: coef(res, key, "+.3f") for label, key in CONTROLS
                                  if key in res.params},
                      target.N_ROW: count(res), target.R2_ROW: f"{res.rsquared_adj:+.3f}"}
    order = sorted(rank, key=rank.__getitem__) +[label for label, _ in CONTROLS] + [target.N_ROW,
                                                                            target.R2_ROW]
    return SAMPLE, pd.DataFrame(cols).reindex(order).fillna("")


TABLES = (("t_target_legs_slide", TABLE, "t", False, 0, ("btc",)),
          ("t_target_legs_dollar_slide", DOLLAR, "t-1", False, 0, ("usdt",)),
          ("t_target_legs_kimchi_slide", KIMCHI, "t-1", True, 1, ("btc",)))


def designs() -> tuple[dict[str, tuple], dict[str, list[pd.DataFrame]]]:
    """Every column of the leg tables, by bin, and its frame on the bins its bin's columns share,
    the shorter and longer bins kept to the hours."""
    columns = [c for _, cols, *_ in TABLES for c in cols]
    by_bin = {b: tuple(c for c in columns if c[4] == b) for b in (TEN, THIRTY)}
    specs = {b: tuple(c[1:4] for c in by_bin[b]) for b in by_bin}
    _, hours = bin_legs.common(specs[THIRTY])
    return by_bin, {b: bin_legs.common(specs[b], b, span=hours)[0] for b in by_bin}


def keep(frame: pd.DataFrame, issuance: pd.Series | None, after: bool | None, sign: int) -> pd.DataFrame:
    """`frame`'s bins within 72 hours of an issuance (`after`) or not, and with the lagged change of
    `sign`'s side of zero; None and 0 keep every bin."""
    rows = pd.Series(True, index=frame.index) if after is None else issuance == after
    return frame[rows & (frame["dPrem1"] * sign > 0 if sign else True)]


def venue_leg(crypto: str, korean: bool, index: pd.DatetimeIndex) -> pd.Series:
    """The crypto's Upbit NOut in BTC per half-hour of `index`, at offshore exchanges or, with
    `korean`, the other Korean ones: the whole reserve less the offshore share."""
    offshore = upbit.reserve_net_btc_binned(crypto, THIRTY, domestic=False)
    whole = upbit.reserve_net_btc_binned(crypto, THIRTY, domestic=True)
    return ((whole - offshore) if korean else offshore).reindex(index)


def stats(frames: dict[str, pd.DataFrame]) -> list[tuple[str, pd.DataFrame]]:
    """K in bp, then each crypto's legs in BTC with every exchange abroad, with Binance and Bybit
    alone and with the other Korean exchanges, on the half-hours the vehicles' `frames` share."""
    first = next(iter(frames.values()))

    def legs(leg) -> pd.DataFrame:
        rows = {rf"$\mathit{{NOut}}_{{{name},t}}$": tex.summary(leg(name.lower()), 2) for name in frames}
        rows[r"$\mathit{NIn}_{BTC,t}$"] = tex.summary(-leg("btc"), 2)
        return pd.DataFrame(rows).T
    return [("Panel A. Upbit with offshore exchanges", legs(lambda c: venue_leg(c, False, first.index))),
            ("Panel B. Upbit with Binance and Bybit", legs(lambda c: corridor_legs.nout(c, first.index, THIRTY))),
            ("Panel C. Upbit with other Korean exchanges", legs(lambda c: venue_leg(c, True, first.index))),
            ("Panel D. Kimchi premium", pd.DataFrame({r"$K_{t}$": tex.summary(first["Prem"], 1)}).T)]


if __name__ == "__main__":
    by_bin, frames_of = designs()
    fit_of = {}
    for b, cols in by_bin.items():
        issuance = after_issuance(frames_of[b][0].index) if any(len(c) > 5 for c in cols) else None
        frames = [f if len(c) < 6 else keep(f, issuance, *c[5]) for f, c in zip(frames_of[b], cols)]
        fit_of |= dict(zip(cols, bin_legs.fit(frames, tuple(c[1:4] for c in cols))))
    for name, cols, when, vehicle, shade, targets in TABLES:
        if cols is DOLLAR:
            panels = [(SAMPLE,
                       table(part, [fit_of[c] for c in part], when, vehicle, shade, targets)[1])
                      for _, step in DOLLAR_STEPS for part in [tuple(c for c in cols if c[4] == step)]]
            panels = tex.shade_significant(
                panels, frozenset(label for label, *_ in _legs(("usdt",), when, False, targets)))
        else:
            panels = [table(cols, [fit_of[c] for c in cols], when, vehicle, shade, targets)]
        tex.write_tabular(panels, name, group=group_of(__file__), header_once=len(panels) > 1)
    halves = {}
    for c, frame in zip(by_bin[THIRTY], frames_of[THIRTY]):
        if c in KIMCHI:
            halves.setdefault(c[2][1].upper(), frame)
    tex.write_tabular(stats(halves),
                      "t_target_legs_stats_slide", group=group_of(__file__), header_once=True)
