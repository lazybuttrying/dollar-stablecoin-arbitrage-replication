"""Stacked-panel LaTeX tables and their CSV twins, written to v9/output/tables/<group>/."""
from __future__ import annotations

import pathlib
import re
import textwrap

import pandas as pd

OUT = pathlib.Path(__file__).resolve().parents[2] / "output" / "tables"
_SPECIAL = re.compile(r"(?<!\\)([_%&#])")
# Between two coefficient-over-t rows, and between the last of them and the rows that describe the
# fit (Observations, R^2); \addlinespace stays out of a shaded cell, where \\[gap] would not.
ROW_GAP, FIT_GAP = r"\addlinespace[3pt]", r"\addlinespace[6pt]"
CAPTION_WIDTH = 96
# The stats tables' percentiles: the quartiles and the 1/99 tails the fits winsorize at.
PERCENTILES = (1, 25, 50, 75, 99)

SHADE = r"\cellcolor{yellow!25}"
SLIDE_PREMIUM = re.compile(r"(?<![\\A-Za-z])([KD])_\{([^{}]*)\}")
# A row label's trailing coefficient tag, e.g. "($\beta_{1}$)"; the slides name the variable alone.
COEF_TAG = re.compile(r"\s*\(\$[^$]*\$\)$")

STAR_NOTE = (" $t$ in parentheses beneath each coefficient; $^{*}$, $^{**}$ and $^{***}$ mark "
             "10, 5 and 1 percent against two-sided normal cutoffs.")

# A blank line inside a `spec`, between the variables it defines and the equations it fits.
SPEC_GAP = r" \\[\baselineskip] "


def _day(ts: pd.Timestamp) -> str:
    return f"{ts.day} {ts:%b} {ts.year}"


def period(index: pd.Index) -> str:
    """A sample's first and last day, `D M Y -- D M Y`."""
    return _day(index.min()) + " -- " + _day(index.max())


def summary(series: pd.Series, digits: int, ar1: bool = True,
            percentiles: tuple[int, ...] = (5, 50, 95), extremes: bool = True,
            skew: bool = False) -> dict[str, str]:
    """A summary-statistics row: N, mean, SD, with `skew` the skewness, min, the `percentiles`, max,
    and the first-order autocorrelation between consecutive rows; min and max left out with
    `extremes=False`, the autocorrelation left out with `ar1=False`."""
    fmt = f"{{:.{digits}f}}".format
    q = series.quantile([p / 100 for p in percentiles])
    row = {"N": f"{series.count():,}", "Mean": fmt(series.mean()), "SD": fmt(series.std())}
    row |= {"Skewness": f"{series.skew():.2f}"} if skew else {}
    row |= {"Min": fmt(series.min())} if extremes else {}
    row |= {f"P{p}": fmt(v) for p, v in zip(percentiles, q)}
    row |= {"Max": fmt(series.max())} if extremes else {}
    return row | ({"AR(1)": f"{series.autocorr(1):.2f}"} if ar1 else {})


def _tex(text: str) -> str:
    """Escape LaTeX specials not escaped already, unless the string is already math, where `_` is a
    subscript."""
    if "$" in text:
        return text
    return _SPECIAL.sub(r"\\\1", text)


def bold_code(label: str) -> str:
    """A currency label, `KRW` or `KRW (Upbit)`, with its code in bold."""
    code, space, rest = label.partition(" ")
    return r"\textbf{" + code + "}" + space + rest


def shaded(value: str) -> str:
    """One cell shaded, where `shade` in `write_panels` shades a whole row."""
    return SHADE + value


def shade_significant(panels: list[tuple[str, pd.DataFrame]], rows: frozenset[str],
                      sign: str = "-") -> list[tuple[str, pd.DataFrame]]:
    """Shade a cell in `rows`, `core.stats.fit.cell`'s own format (estimate and stars over t,
    split by a newline), where the estimate has `sign` and is significant at 5 percent or
    better."""
    def cell(value):
        if isinstance(value, str) and value.startswith(sign) and "**" in value.split("\n")[0]:
            return shaded(value)
        return value
    out = []
    for title, frame in panels:
        frame = frame.copy()
        for row in rows:
            if row in frame.index:
                frame.loc[row] = frame.loc[row].map(cell)
        out.append((title, frame))
    return out


def _cell(value, shade: bool = False) -> str:
    value = str(value)
    if value.startswith(SHADE):
        value, shade = value.removeprefix(SHADE), True
    value = _tex(value)
    if "\n" in value:
        value = r"\makecell{" + r" \\ ".join(value.split("\n")) + "}"
    return SHADE + value if shade and value else value


def _header(columns: list, col_shade: frozenset[str] = frozenset(), vlines: bool = False) -> list[str]:
    """Two header rows when the columns are (group, member): the group spans its members. A
    member's own label is shaded when it (or the plain column, ungrouped) is in `col_shade`. A
    third row when they are (group, member, under): an `under` label spans the run of columns
    sharing it within a group, as one exchange over its books. No column naming a group, the
    group row and its rules are left out. With `vlines`, a spanning cell keeps the rule that
    `write_tabular` draws after each group."""
    if not isinstance(columns[0], tuple):
        return [" & " + " & ".join(_cell(c, c in col_shade) for c in columns) + r" \\"]
    spans, col = [], 2
    for group, *_ in columns:
        if spans and spans[-1][0] == group:
            spans[-1] = (group, spans[-1][1], spans[-1][2] + 1)
        else:
            spans.append((group, col, col))
        col += 1
    ends = {hi for _, _, hi in spans[:-1]} if vlines else set()
    align = lambda hi: "c|" if hi in ends else "c"
    top = " & " + " & ".join(r"\multicolumn{" + str(hi - lo + 1) + "}{" + align(hi) + "}{" + _tex(g) + "}"
                             for g, lo, hi in spans)
    rules = " ".join(r"\cmidrule(lr){" + f"{lo}-{hi}" + "}" for g, lo, hi in spans if g)
    bottom = " & " + " & ".join(_cell(m, m in col_shade) for _, m, *_ in columns)
    lines = ([top + r" \\", rules] if any(g for g, *_ in spans) else []) + [bottom + r" \\"]
    if len(columns[0]) == 3:
        runs: list[list] = []
        for group, _, under in columns:
            if runs and runs[-1][0] == (group, under):
                runs[-1][1] += 1
            else:
                runs.append([(group, under), 1])
        cells, col = [], 1
        for (_, under), n in runs:
            col += n
            cells.append(_tex(under) if n == 1 and col not in ends
                         else r"\multicolumn{" + str(n) + "}{" + align(col) + "}{" + _tex(under) + "}")
        lines.append(" & " + " & ".join(cells) + r" \\")
    return lines


def _header_lines(frame: pd.DataFrame, col_shade: frozenset[str], vlines: bool = False) -> list[str]:
    header = _header(list(frame.columns), col_shade, vlines)
    if len(header) == 1:
        header.append(r"\cmidrule(lr){2-" + str(frame.shape[1] + 1) + "}")
    return header


def _tabular(panels: list[tuple[str, pd.DataFrame]], width: int, shade: frozenset[str],
             col_shade: frozenset[str] = frozenset(), header_once: bool = False,
             merge: frozenset[str] = frozenset(), merge_rows: bool = False,
             vlines: bool = False) -> list[str]:
    lines = [r"\toprule"] if header_once else []
    # A shaded cell right under a title row paints over its descenders unless the row is padded.
    title_end = r" \\[2pt]" if header_once else r" \\"
    for i, (title, frame) in enumerate(panels):
        if i or not header_once:
            lines.append(r"\midrule" if i else r"\toprule")
        if header_once and (not i or list(frame.columns) != list(panels[i - 1][1].columns)):
            lines.extend(_header_lines(frame, col_shade, vlines))
        if title:
            lines.append(r"\multicolumn{" + str(width) + r"}{l}{\textit{" + _tex(title) + "}}"
                         + title_end)
        if not header_once:
            lines.extend(_header_lines(frame, col_shade, vlines))
        leaves = [c[1] if isinstance(c, tuple) else c for c in frame.columns]
        col_hits = [leaf in col_shade for leaf in leaves]
        merged = [merge_rows] + [leaf in merge for leaf in leaves]
        above = [None] * len(merged)
        after_stacked = False
        for idx, row in zip(frame.index, frame.to_numpy()):
            cells = [idx, *row]
            # With merged row labels, a new label starts a new group: nothing merges across it.
            same_group = not merge_rows or idx == above[0]
            shown = ["" if merged[k] and same_group and v == above[k] and str(v) else v
                     for k, v in enumerate(cells)]
            above = cells
            stacked = any("\n" in str(v) for v in row)
            if after_stacked:
                lines.append(ROW_GAP if stacked else FIT_GAP)
            after_stacked = stacked
            pad = [""] * (width - 1 - len(row))
            hit = idx in shade
            lines.append(_cell(shown[0], hit) + " & "
                         + " & ".join([_cell(v, hit or col_hits[j])
                                       for j, v in enumerate(shown[1:])] + pad)
                         + r" \\")
    return lines


def write_panels(panels: list[tuple[str, pd.DataFrame]], name: str, caption: str,
                 spec: str = "", group: str = "", shade: frozenset[str] = frozenset(),
                 col_shade: frozenset[str] = frozenset(), size: str = "footnotesize",
                 body: str = "", stretch: float = 1.0, header_once: bool = False,
                 merge: frozenset[str] = frozenset(), merge_rows: bool = False) -> None:
    """One float, a header row per panel, one caption; the long-form CSV beside it.

    `spec` is the estimated equation as raw LaTeX math, set between the caption and the tabular
    so the reader meets the model before its coefficients. Rows labelled in `shade` are shaded in
    every panel, to point the reader at the cells the table's claim rests on; `col_shade` shades
    the same way by a column's own member label (the group, if any, is never matched). `size` is
    the font the float is set in, smaller for a table too tall for its page; `stretch`, below 1,
    tightens `\\arraystretch` next, for a table still too tall at its smallest size. `body` is
    the column type of every column after the first, `p{...}` for text that must wrap; centred
    by default. `header_once` prints the column header above the first panel and again above a
    panel alone whose column order differs from the one before it. `merge` blanks a cell in the
    named columns (and `merge_rows` in the row labels) that repeats the one above it in its panel,
    so a run of equal text or dates reads as one merged cell; the CSV keeps every value.
    """
    out = OUT / group
    out.mkdir(parents=True, exist_ok=True)
    long = []
    for title, frame in panels:
        flat = frame.map(lambda v: v.removeprefix(SHADE) if isinstance(v, str) else v)
        flat.index = flat.index.map(lambda v: v.removeprefix(SHADE) if isinstance(v, str) else v)
        flat.columns = [" | ".join(c) if isinstance(c, tuple) else str(c) for c in flat.columns]
        tidy = flat.stack(future_stack=True).rename("value").reset_index()
        tidy.columns = ["row", "column", "value"]
        long.append(tidy.assign(panel=title))
    pd.concat(long)[["panel", "row", "column", "value"]].to_csv(out / f"{name}.csv", index=False)
    width = max(f.shape[1] for _, f in panels) + 1
    wrapped = "\n".join(textwrap.wrap(caption, CAPTION_WIDTH, break_long_words=False,
                                      break_on_hyphens=False))
    (out / f"{name}.tex").write_text("\n".join(
        [r"% requires \usepackage{amsmath}, \usepackage{makecell}, \usepackage{booktabs} and "
         r"\usepackage[table]{xcolor}",
         r"\begin{table}[htbp]\centering" + "\\" + size,
         r"\caption{" + wrapped + "}",
         r"\label{tab:v9-" + name.replace("_", "-") + "}",
         *([r"\renewcommand{\arraystretch}{" + f"{stretch:g}" + "}"] if stretch != 1.0 else []),
         *([r"{\small \begin{gather*}" + spec + r"\end{gather*}}\vspace{-0.6em}"] if spec else []),
         r"\begin{tabular}{l" + (body or "c") * (width - 1) + "}"]
        + _tabular(panels, width, shade, col_shade, header_once, merge, merge_rows)
        + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]))
    for title, frame in panels:
        print(f"\n{name}  {title}\n{frame.to_string()}")


def write_tabular(panels: list[tuple[str, pd.DataFrame]], name: str, group: str = "",
                  header_once: bool = False, shade: frozenset[str] = frozenset(),
                  col_shade: frozenset[str] = frozenset(), vlines: bool = False) -> None:
    """The panels as a bare tabular, no float or caption, for a slide that sets its own; the
    thesis's K and D in the slides' own names (`\\PKi`, `\\PDi`, slides/preamble.tex), each row
    its variable's name without its coefficient. With `vlines`, a vertical rule after each group
    of (group, ...) columns but the last."""
    out = OUT / group
    out.mkdir(parents=True, exist_ok=True)
    panels = [(title, frame.rename(index=lambda label: COEF_TAG.sub("", str(label))))
              for title, frame in panels]
    width = max(f.shape[1] for _, f in panels) + 1
    groups = [c[0] if isinstance(c, tuple) else None for c in panels[0][1].columns]
    spec = "l" + "".join("c" + ("|" if vlines and k + 1 < len(groups) and groups[k] != groups[k + 1] else "")
                         for k in range(width - 1))
    text = "\n".join([r"\begin{tabular}{" + spec + "}"]
                     + _tabular(panels, width, shade, col_shade, header_once=header_once, vlines=vlines)
                     + [r"\bottomrule", r"\end{tabular}", ""])
    (out / f"{name}.tex").write_text(SLIDE_PREMIUM.sub(r"\\P\1i{\2}", text))
