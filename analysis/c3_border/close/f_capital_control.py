"""Each Table 4 country's capital control (1 - Heritage Investment Freedom / 100, EUR the euro area's median
member) over the 2017 to 2026 editions (2016 to 2025 data), one line a currency: seven hues solid,
then the same seven dashed, then dotted, in the order of the 2026 edition's control, each line
labelled at its end.

-> output/figures/c3_border/close/capital_control.png, .csv
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analysis.c3_border.close.t_dollar_share import COUNTRIES
from analysis.c3_border.flows.f_krw_value_share import INK, MUTED, SURF
from core.io.rawdata import group_of
from core.io.reference import EDITIONS, capital_control
from core.render import figure

NAME = "capital_control"
# The dataviz skill's validated categorical order, slots 1 to 7; the line style tells a hue's two uses
# apart.
HUES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6")
STYLES = ("-", (0, (4, 2)), (0, (1, 1.5)))
GAP = 0.02   # the least height between two end labels, in capital control: an 11-point line


def series() -> pd.DataFrame:
    """Capital control by currency (rows, Table 4's) and edition (columns), the highest in 2026 first."""
    countries = {currency: country for currency, _, _, _, country, _ in COUNTRIES}
    frame = pd.DataFrame({edition: capital_control(edition) for edition in EDITIONS})
    frame = frame.loc[list(countries.values())].set_axis(list(countries), axis=0)
    return frame.sort_values(EDITIONS[-1], ascending=False)


def spread(ends: pd.Series) -> pd.Series:
    """Each end label's height: labels closer than GAP merge into a block GAP apart, centred on its
    lines' mean, until no two blocks overlap."""
    blocks = [[name] for name in ends.sort_values().index]

    def bottom(block: list[str]) -> float:
        return ends[block].mean() - GAP * (len(block) - 1) / 2

    i = 0
    while i < len(blocks) - 1:
        if bottom(blocks[i]) + GAP * len(blocks[i]) > bottom(blocks[i + 1]):
            blocks[i:i + 2] = [blocks[i] + blocks[i + 1]]
            i = max(i - 1, 0)
        else:
            i += 1
    return pd.Series({name: bottom(block) + GAP * k for block in blocks for k, name in enumerate(block)})


def main() -> None:
    frame = series()
    years = list(EDITIONS)
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.patch.set_facecolor(SURF)
    ax.set_facecolor(SURF)
    colors = {}
    for i, (currency, row) in enumerate(frame.iterrows()):
        colors[currency] = HUES[i % len(HUES)]
        ax.plot(years, row.to_numpy(), color=colors[currency], lw=2, marker="o", ms=4,
                ls=STYLES[i // len(HUES)])
    for currency, height in spread(frame[years[-1]]).items():
        ax.annotate(currency, xy=(years[-1], frame.at[currency, years[-1]]), xytext=(years[-1] + 0.45, height),
                    va="center", fontsize=11, color=INK,
                    arrowprops={"arrowstyle": "-", "color": colors[currency], "lw": 1.2,
                                "shrinkA": 0, "shrinkB": 2})
    ax.set_xticks(years)
    ax.set_xlim(years[0] - 0.3, years[-1] + 1.1)
    ax.set_xlabel("Heritage edition", color=INK, fontsize=11)
    ax.set_ylabel("Capital control", color=INK, fontsize=11)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=10)
    figure.despine(ax)
    print(figure.save(fig, NAME, group_of(__file__), dpi=150, facecolor=SURF, bbox_inches="tight"))
    plt.close(fig)
    figure.save_numbers(frame.round(4), NAME, group_of(__file__))


if __name__ == "__main__":
    main()
