"""Slide figure: bitcoin's premium by local fiat currency, quarterly mean of daily premia; KRW and
EUR drawn in colour, the other currencies in grey.

Run from the repository root: ./py analysis/slides/context/f_fiat_premium.py
-> output/figures/slides/context/fiat_premium.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from core.io import fiat as F
from core.io.rawdata import group_of
from core.render import figure as FIG

START = pd.Timestamp("2017-07-01")
HIGHLIGHT = {"EUR": "#1F4F9C", "KRW": "#C0392B"}
GREY = "#B3B3B3"


def quarterly(currency: str) -> pd.Series:
    daily = F.premium_daily(currency).loc[START:] * 100
    # A quarter its data stops inside is a few days' mean, not a quarter's.
    complete = (daily.index.max() + pd.Timedelta(days=1)).to_period("Q").start_time
    daily = daily[daily.index < complete]
    return daily.groupby(daily.index.to_period("Q").to_timestamp()).mean()


def main() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 3.4))
    for currency in F.EXCHANGE:
        if currency not in HIGHLIGHT:
            ax.plot(quarterly(currency), color=GREY, lw=1.4)
    for currency, color in HIGHLIGHT.items():
        ax.plot(quarterly(currency), color=color, lw=3, label=currency)
    ax.axhline(0, **FIG.ZERO)
    ax.set_xlim(left=pd.Timestamp("2017-01-01"))
    ax.set_ylabel("Premium (%)", fontsize=20)
    ax.tick_params(labelsize=18)
    ax.legend(frameon=False, fontsize=18, loc="upper left")
    ax.grid(alpha=0.25)
    FIG.despine(ax)
    fig.tight_layout()
    out = FIG.save(fig, "fiat_premium", group_of(__file__), dpi=170, facecolor="white",
                   bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
