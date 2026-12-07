"""Griffin and Shams's (2020) Table II on each exchange alone: the change in the USDT/fiat book's D
over a 10-minute bin, that bin's alone rather than their mean of three, on its exchange's USDT NetIn
a bin earlier, NetIn's product with the lagged change and the controls, by `bin_legs.fit_legs` (OLS,
Newey-West errors over 3 bins), over the books whose
exchange's wallets are known, one per exchange. NetIn in USDT itself (`reserve_net_usdt_binned`), the
flow and the outcome both in dollars. Winsorized (`bin_legs.winsorized_leg`, `winsor`):
the change, its sigma and NetIn each clipped over the exchange's whole window before their lags,
NetIn then standardized over it, martial law's hours kept. Each fit reads every bin the book
prints in (user, 2026-12-04, no 10 bp band). Then the slide table's fit with the exchange's USDT In,
its deposits alone, in NetIn's place on its bins with D 10 minutes earlier above one dollar,
and its USDT Out, its withdrawals alone, on those below.

-> output/tables/c3_border/close/t_target_legs_dollar_netside_exchange_slide (every bin),
   t_target_legs_dollar_netside_exchange_fx_open_slide (every bin USD/fiat prints in, so no FX
   weekend or holiday),
   t_target_legs_dollar_netside_exchange_stats_slide (each book's mean daily USDT volume, then D
   on the slide table's bins with a print and NetIn on those with a transfer as it came, one panel
   each with its own N, percentiles 1, 25, 50, 75 and 99 and skewness),
   t_target_legs_dollar_netside_exchange_inflow_slide (Panel A In, Panel B Out, each clipped and
   standardized as NetIn),
   t_target_legs_dollar_netside_exchange_sides_stats_slide (In and Out apart, each on its gross
   panel's bins and with its own N, as the stats table's NetIn)
"""
from __future__ import annotations

import pandas as pd

from analysis.c3_border.close.t_dollar_share import CONTROL_EDITIONS, COUNTRIES
from analysis.c3_border.close.t_target_legs import TEN
from analysis.c3_border.close.t_target_legs_dollar_netside import CONTROLS, NAMES, NIN, WINDOW, traded_premium
from core.io import fiat, upbit, venue_usdt
from core.io.fiat import BOOKS
from core.io.rawdata import group_of
from core.io.reference import mean_capital_control
from core.render import tex
from core.stats import bin_legs, target
from core.stats.fit import coef, count

# Heritage's country for each fiat, as Table 5 reads it, and South Africa for VALR's ZAR. Hong Kong,
# which Heritage has not scored since its 2021 edition, has none.
COUNTRY = {currency: country for currency, _, _, _, country, _ in COUNTRIES} | {"ZAR": "South Africa"}
CROSS = (r"$\mathit{NetIn}_{USDT,t-1}\Delta\mathit{Premium}_{t-1}$", "nin_x_dPrem1")
SIGMA, DPREM, DPREM_X_SIGMA, _, CONST = CONTROLS
# Griffin and Shams's order: the lagged change, the flow and their product, then volatility.
ROWS = (DPREM, NIN, CROSS, SIGMA, DPREM_X_SIGMA, CONST)
IN = (r"$\mathit{In}_{USDT,t-1}$", "In_usdt")
IN_CROSS = (r"$\mathit{In}_{USDT,t-1}\Delta\mathit{Premium}_{t-1}$", "in_x_dPrem1")
OUT = (r"$\mathit{Out}_{USDT,t-1}$", "Out_usdt")
OUT_CROSS = (r"$\mathit{Out}_{USDT,t-1}\Delta\mathit{Premium}_{t-1}$", "out_x_dPrem1")
# An exchange trading several fiats enters on the books named here, each carrying its wallets' NetIn
# again: Bitso, the deck's venue for Mexico and Brazil, on both; Coinbase on its EUR alone (user,
# 2026-11-17), its USD book being USDT's own dollar price with no premium over another currency.
HOME = {"bitso": ("bitso_mxn", "bitso_brl"), "coinbase": ("coinbase_eur",), "kraken": ("kraken_eur",)}
# (panel title, flow, its product with the lagged change, the side of one dollar D sat on a bin
# earlier, the sign shaded): deposits sell into a premium, withdrawals buy into a discount.
GROSS = ((r"Panel A. $\mathit{In}_{USDT,t-1}$, $\PDi{t-1} > 0$", IN, IN_CROSS, 1, "-"),
         (r"Panel B. $\mathit{Out}_{USDT,t-1}$, $\PDi{t-1} < 0$", OUT, OUT_CROSS, -1, "+"))
# (panel title, the frame's column, digits, scale): D's level, and NetIn as the reserve gave it.
VOLUME = "Panel A. Daily volume, denominated in million USDT"
STATS = ((r"Panel B. $\PDi{t}$, bp", "Prem", 1, 1.0),
         (r"Panel C. $\mathit{NetIn}_{USDT,t-1}$, denominated in thousand USDT", NIN[1], 1, 1e-3))
# (panel title, side, the side of one dollar D sat on a bin earlier): each on its gross panel's bins.
SIDE_STATS = (
    (r"Panel A. $\mathit{In}_{USDT,t-1}$, $\PDi{t-1} > 0$, denominated in thousand USDT", "In", 1),
    (r"Panel B. $\mathit{Out}_{USDT,t-1}$, $\PDi{t-1} < 0$, denominated in thousand USDT", "Out", -1))


def books() -> tuple[str, ...]:
    """Each exchange whose NetIn reads a chain (`venue_usdt.nin_chains`; none at Bithumb, whose
    deposit addresses are not pulled), once: on HOME's books, else on its first in BOOKS."""
    out: dict[str, tuple[str, ...]] = {}
    for book, spec in BOOKS.items():
        if book == "upbit" or (spec.venue in venue_usdt.VENUES and venue_usdt.nin_chains(spec.venue)):
            out.setdefault(spec.venue, HOME.get(spec.venue, (book,)))
    return tuple(book for homes in out.values() for book in homes)


def reserve(book: str, every_bin: bool = True) -> pd.Series:
    """The book's exchange's USDT dRsv per 10 minutes in USDT, Upbit's other Korean venues in, no
    minute floored: on every bin, a bin without a transfer a zero, or with `every_bin` off on the
    bins with one alone."""
    if book == "upbit":
        return (upbit.reserve_net_usdt_binned(TEN, domestic=True, floored=False) if every_bin
                else upbit.reserve_net_usdt_moved(TEN, domestic=True))
    venue = BOOKS[book].venue
    return (venue_usdt.reserve_net_usdt_binned(venue, TEN, floored=False) if every_bin
            else venue_usdt.reserve_net_usdt_moved(venue, TEN))


def sides(book: str) -> pd.DataFrame:
    """The book's exchange's USDT Out and In per 10 minutes in USDT on `reserve`'s bins, no minute
    floored."""
    if book == "upbit":
        return upbit.reserve_sides_usdt_binned(TEN, domestic=True, floored=False)
    return venue_usdt.reserve_sides_usdt_binned(BOOKS[book].venue, TEN)


def frame(book: str, fx_print: bool = False) -> pd.DataFrame:
    """The book's D per 10 minutes beside its exchange's USDT NetIn a bin earlier, negated as
    `bin_legs.design` negates Upbit's, over `WINDOW`, on the bins the book prints in (a carried
    level's zero change left out), with `fx_print` those USD/fiat prints in too; no NetSell, so a book
    with no taker side keeps its bins."""
    nin = -bin_legs.winsorized_leg(reserve(book), TEN, 1, WINDOW)
    frame = bin_legs.assemble("D", nin.rename(NIN[1]).to_frame(), TEN, fee=False,
                              window=WINDOW, venue=book, winsor=True, fx_print=fx_print)
    return frame[traded_premium(book, frame.index).notna()]


def with_sides(book: str, frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` beside its exchange's USDT In and Out a bin earlier, each clipped and standardized as
    its NetIn."""
    both = sides(book)
    return frame.join(pd.DataFrame({key: bin_legs.winsorized_leg(both[side], TEN, 1, WINDOW)
                                    for side, (_, key) in (("In", IN), ("Out", OUT))}))


def past_side(frame: pd.DataFrame, side: int) -> pd.DataFrame:
    """`frame`'s bins whose D 10 minutes earlier sits strictly on `side`'s side of one dollar, a bin
    at one dollar in neither side's (user, 2026-12-06)."""
    return frame[frame["Prem1"] * side > 0]


def daily_volume(book: str) -> pd.Series:
    """The book's USDT traded per UTC day with a trade in `WINDOW`, in millions."""
    lo, hi = (edge.tz_localize("UTC") for edge in WINDOW)
    return fiat.daily_volume(book, lo, hi) / 1e6


def fit(frame: pd.DataFrame, flow: str = NIN[1], cross: str | None = CROSS[1],
        extra: tuple[str, ...] = ()):
    """The book's bins on the `flow` column, NetIn's by default, its product with the lagged change
    as `cross` unless None, both from the flow in the sds it came in, and the controls, `extra`
    among them."""
    part = frame.dropna(subset=["dPrem", flow])
    if cross is not None:
        part = part.assign(**{cross: part[flow] * part["dPrem1"]})
        extra = (cross, *extra)
    return bin_legs.fit_legs(part, (flow,), bin_legs.COV, "dPrem", extra=extra, standardize=False)


def table(frames: dict[str, pd.DataFrame], heads: dict[str, tuple[str, str, str]],
          flow: tuple[str, str] = NIN, cross: tuple[str, str] | None = CROSS,
          extra: tuple[tuple[str, str], ...] = ()) -> pd.DataFrame:
    """One column per book under its (group, fiat, exchange) head, fitted on `flow`, its `cross`
    with the lagged change unless None, and those of `extra`'s (row, column) controls its frame
    carries, their rows after `cross`'s (or `flow`'s); a row no column fills dropped."""
    order = tuple(row for row in ({NIN: flow, CROSS: cross}.get(row, row) for row in ROWS) if row)
    at = order.index(cross or flow) + 1
    order = (*order[:at], *extra, *order[at:])
    cols = {}
    for book, head in heads.items():
        res = fit(frames[book], flow[1], None if cross is None else cross[1],
                  tuple(key for _, key in extra if key in frames[book]))
        cols[head] = {**{label: coef(res, key, "+.3f") for label, key in order if key in res.params},
                      target.N_ROW: count(res), target.R2_ROW: f"{res.rsquared_adj:+.3f}"}
    rows = [label for label, _ in order] + [target.N_ROW, target.R2_ROW]
    body = pd.DataFrame(cols, columns=pd.MultiIndex.from_tuples(heads.values()))
    body = body.reindex(rows).fillna("")
    return body[(body != "").any(axis=1)]


def raw_nin(book: str) -> pd.Series:
    """The book's exchange's USDT NetIn in USDT a bin earlier, on the bins with a transfer alone,
    neither clipped nor standardized."""
    return -reserve(book, every_bin=False).shift(1, freq=TEN)


def kept(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """The slide table's bins of the book's `frame`."""
    return frame.dropna(subset=["dPrem", NIN[1]]).index


def panel(series: dict[str, pd.Series], columns: pd.MultiIndex, digits: int, scale: float
          ) -> pd.DataFrame:
    """One column per book of the series' summary statistics, percentiles 1, 25, 50, 75 and 99 and skewness, each its own N."""
    rows = [tex.summary(s * scale, digits, ar1=False, percentiles=tex.PERCENTILES, skew=True)
            for s in series.values()]
    # Each panel's P25 and P75 rows shaded across: the variable's range at every book.
    for row in rows:
        row["P25"], row["P75"] = tex.shaded(row["P25"]), tex.shaded(row["P75"])
    return pd.DataFrame(rows, index=columns).T


def stats(frames: dict[str, pd.DataFrame], heads: dict[str, tuple[str, str, str]],
          volumes: dict[str, pd.Series]) -> list[tuple[str, pd.DataFrame]]:
    """The slide table's bins: the book's mean daily volume, then one panel per STATS variable, one
    column per book under the slide table's heads; each of those panels' N its own bins with a trade
    or a transfer."""
    bins = {book: kept(frames[book]) for book in heads}
    series = {book: {"Prem": traded_premium(book, bins[book]), NIN[1]: raw_nin(book).reindex(bins[book])}
              for book in heads}
    columns = pd.MultiIndex.from_tuples(heads.values())
    volume = pd.DataFrame([{"Mean": f"{volumes[book].mean():,.2f}"} for book in heads], index=columns).T
    return [(VOLUME, volume)] + [
        (title, panel({book: series[book][key] for book in heads}, columns, digits, scale))
        for title, key, digits, scale in STATS]


def side_stats(frames: dict[str, pd.DataFrame], heads: dict[str, tuple[str, str, str]]
               ) -> list[tuple[str, pd.DataFrame]]:
    """The book's exchange's USDT In and Out a bin earlier, one panel each, on the slide table's bins
    its gross panel keeps (`past_side`), each on its bins with a deposit or a withdrawal, neither
    clipped nor standardized."""
    lagged = {book: sides(book).shift(1, freq=TEN) for book in heads}
    columns = pd.MultiIndex.from_tuples(heads.values())

    def on_band(book: str, side: str, band_side: int) -> pd.Series:
        series = lagged[book][side].reindex(kept(past_side(frames[book], band_side)))
        return series[series > 0]

    return [(title, panel({book: on_band(book, side, band_side) for book in heads}, columns, 1, 1e-3))
            for title, side, band_side in SIDE_STATS]


def controls(books, editions: tuple[int, ...] = CONTROL_EDITIONS) -> dict[str, float]:
    """Each book's fiat's capital control, the mean of `editions`, by default as Table 5 prints it."""
    control = mean_capital_control(editions)
    return {book: control.get(COUNTRY.get(BOOKS[book].fiat)) for book in books}


def ordered(books: tuple[str, ...], level, control: pd.Series | None = None) -> list[str]:
    """`books` as Table 5 orders its rows (user, 2026-12-04): the fiat's capital control, by default
    the mean of CONTROL_EDITIONS, highest first, then `level(book)`, its mean premium, highest first;
    a fiat Heritage does not score last."""
    control = mean_capital_control(CONTROL_EDITIONS) if control is None else control
    return sorted(books, key=lambda b: (-control.get(COUNTRY.get(BOOKS[b].fiat), -1.0), -level(b)))


def group(score: float) -> str:
    """The capital-control group (user, 2026-12-04): 0.40 or more, from 0.30 up to 0.40, under 0.30,
    or no Heritage score."""
    if pd.isna(score):
        return "No score"
    return "High (0.40 or more)" if score >= 0.40 - 1e-9 else "Middle" if score >= 0.30 - 1e-9 else "Low (under 0.30)"


def mean_dollar(book: str) -> float:
    """The book's D in bp over `WINDOW`, averaged over the minutes it prints."""
    lo, hi = (edge.tz_localize("UTC") for edge in WINDOW)
    return float(fiat.dollar_minutes(book, lo, hi).mean())


def by_control() -> tuple[dict[str, pd.Series], dict[str, pd.DataFrame], dict[str, tuple[str, str, str]]]:
    """Each book's daily volume, then its `frame` and its (group, fiat, exchange) head, the books in
    Table 5's order (`ordered`), D's mean breaking a tie."""
    volumes = {book: daily_volume(book) for book in books()}
    frames = {book: frame(book) for book in ordered(tuple(volumes), mean_dollar)}
    heads = {book: ("", tex.bold_code(BOOKS[book].fiat), f"({NAMES[BOOKS[book].venue]})")
             for book in frames}
    return volumes, frames, heads


if __name__ == "__main__":
    volumes, frames, heads = by_control()
    print(heads)
    group, shade = group_of(__file__), frozenset({NIN[0], CROSS[0]})
    tex.write_tabular(tex.shade_significant([("", table(frames, heads))], shade),
                      "t_target_legs_dollar_netside_exchange_slide", group=group)
    tex.write_tabular(stats(frames, heads, volumes),
                      "t_target_legs_dollar_netside_exchange_stats_slide",
                      group=group, header_once=True)
    tex.write_tabular(side_stats(frames, heads),
                      "t_target_legs_dollar_netside_exchange_sides_stats_slide",
                      group=group, header_once=True)
    gross = {book: with_sides(book, frames[book]) for book in frames}
    tex.write_tabular(
        [tex.shade_significant(
            [(title, table({book: past_side(f, side) for book, f in gross.items()}, heads, flow, cross))],
            frozenset({flow[0], cross[0]}), sign)[0]
         for title, flow, cross, side, sign in GROSS],
        "t_target_legs_dollar_netside_exchange_inflow_slide", group=group, header_once=True)
    fx_open = {book: frame(book, fx_print=True) for book in frames}
    tex.write_tabular(tex.shade_significant([("", table(fx_open, heads))], shade),
                      "t_target_legs_dollar_netside_exchange_fx_open_slide", group=group)
