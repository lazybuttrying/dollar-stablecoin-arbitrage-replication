"""Where every figure is written: v9/output/figures/<group>/<name>.png, and beside it
<name>.csv for any number its caption quotes."""
from __future__ import annotations

import pathlib

OUT = pathlib.Path(__file__).resolve().parents[2] / "output" / "figures"
# Above the grid (zorder 1.5), below the data (2), so the grid does not split the line in two.
ZERO = {"color": "black", "lw": 1.6, "zorder": 1.8}


def save(fig, name: str, group: str, **savefig) -> pathlib.Path:
    """Write `fig` as `name`.png under `group`, passing `savefig` through, and return the path."""
    out = OUT / group
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, **savefig)
    return path


def save_numbers(frame, name: str, group: str) -> pathlib.Path:
    """Write the numbers a figure's caption quotes as `name`.csv beside its png."""
    out = OUT / group
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    frame.to_csv(path)
    return path


def despine(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def arrow(ax, at, lo: float, hi: float, text: str, side: str, color: str,
          height: float = 0.5) -> None:
    ax.annotate("", xy=(at, hi), xytext=(at, lo),
                arrowprops={"arrowstyle": "<->", "color": color, "lw": 2})
    padded = "\n".join(f"  {line}  " for line in text.split("\n"))
    ax.text(at, lo + (hi - lo) * height, padded, color=color, fontsize=16, fontweight="bold",
            va="center", ha=side)
