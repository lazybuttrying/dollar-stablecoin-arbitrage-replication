"""Table 7 by capital control (user, 2026-12-04): t_target_legs_dollar_netside_exchange's fit pooled
over the books of each capital-control group, each year's bins in the group of that year's Heritage
edition (`exchange.group`, user 2026-12-06), so a book whose score crosses a cut sits in two groups,
KRW its own column between High and Middle, with a fixed effect per exchange and Driscoll-Kraay errors
over 3 bins (Newey-West on the exchanges' summed scores). Each book keeps every bin it prints in and
its NetIn clipped and standardized over its own whole window before the split. Hong Kong, unscored,
joins no group. The constant is the exchanges' average intercept, as Stata's xtreg, fe reports it.

-> output/tables/c3_border/close/t_target_legs_dollar_netside_groups_slide
"""
from __future__ import annotations

import pandas as pd
from linearmodels.panel import PanelOLS

from analysis.c3_border.close import t_target_legs_dollar_netside_exchange as exchange
from core.io.fiat import BOOKS
from core.io.rawdata import group_of
from core.render import tex
from core.stats import bin_legs, target
from core.stats.fit import coef, count

COV = {"cov_type": "kernel", "kernel": "bartlett", "bandwidth": bin_legs.COV["bandwidth"]}
FE_ROW, EXCHANGES, R2_ROW = "Exchange FE", "Exchanges", r"Within $R^{2}$"
OWN = "KRW"
GROUPS = (exchange.group(0.40), OWN, exchange.group(0.35), exchange.group(0.0))
YEARS = (2024, 2025, 2026)


def column(book: str, score: float) -> str | None:
    """The book's column: KRW's own, else its capital-control group; None for an unscored fiat."""
    if BOOKS[book].fiat == OWN:
        return OWN
    return None if pd.isna(score) else exchange.group(score)


def pooled(frames: dict[str, pd.DataFrame]):
    """The books' bins stacked, each on its NetIn, NetIn's product with the lagged change and the
    controls, the exchange's fixed effect absorbing its intercept."""
    flow, cross = exchange.NIN[1], exchange.CROSS[1]
    parts = []
    for book, frame in frames.items():
        part = frame.dropna(subset=["dPrem", flow])
        parts.append(part[["dPrem", flow, *target.EXOG]]
                     .assign(**{cross: part[flow] * part["dPrem1"]}, exchange=book))
    data = pd.concat(parts).rename_axis("time").reset_index().set_index(["exchange", "time"])
    exog = ["const", flow, cross, *target.EXOG]
    # One exchange alone: its fixed effect is the constant, and linearmodels tests FE on entities - 1.
    return PanelOLS(data["dPrem"], data.assign(const=1.0)[exog], entity_effects=len(frames) > 1).fit(**COV)


def pools(frames: dict[str, pd.DataFrame], scores: dict[int, dict[str, float]]
          ) -> dict[str, dict[str, pd.DataFrame]]:
    """Each group's books, each on its bins of the years its fiat's score (`scores[year]`) puts it there."""
    out: dict[str, dict[str, list[pd.DataFrame]]] = {name: {} for name in GROUPS}
    for year, score in scores.items():
        for book, frame in frames.items():
            name, part = column(book, score[book]), frame[frame.index.year == year]
            if name is not None and not part.empty:
                out[name].setdefault(book, []).append(part)
    return {name: {book: pd.concat(parts) for book, parts in books.items()} for name, books in out.items()}


def table(groups: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """One column per group, its books pooled; a row no column fills dropped."""
    cols = {}
    for name, books in groups.items():
        res = pooled(books)
        cols[("", name)] = {**{label: coef(res, key, "+.3f") for label, key in exchange.ROWS
                               if key in res.params},
                            FE_ROW: "Yes", EXCHANGES: f"{len(books)}", target.N_ROW: count(res),
                            R2_ROW: f"{res.rsquared_within:+.3f}"}
    rows = [label for label, _ in exchange.ROWS] + [FE_ROW, EXCHANGES, target.N_ROW, R2_ROW]
    body = pd.DataFrame(cols, columns=pd.MultiIndex.from_tuples(cols)).reindex(rows).fillna("")
    return body[(body != "").any(axis=1)]


if __name__ == "__main__":
    scores = {year: exchange.controls(exchange.books(), (year,)) for year in YEARS}
    frames = {book: exchange.frame(book) for book in exchange.books()
              if any(column(book, score[book]) for score in scores.values())}
    groups = pools(frames, scores)
    for name, books in groups.items():
        print(f"{name:20s} {', '.join(f'{b} {sorted(set(f.index.year))}' for b, f in books.items())}")
    tex.write_tabular(tex.shade_significant([("", table(groups))],
                                            frozenset({exchange.NIN[0], exchange.CROSS[0]})),
                      "t_target_legs_dollar_netside_groups_slide", group=group_of(__file__))
