"""OLS with fixed effects absorbed, and the cell each coefficient prints as."""
from __future__ import annotations

import pandas as pd
from linearmodels.iv.absorbing import AbsorbingLS

# Two-sided normal cutoffs at 10, 5 and 1 percent. Every estimate here is HAC- or
# cluster-robust OLS, whose inference is asymptotic, so a finite-sample t would claim a
# precision it lacks.
STARS = ((2.5758, "***"), (1.9600, "**"), (1.6449, "*"))

def stars(t: float) -> str:
    return next((mark for cut, mark in STARS if abs(t) >= cut), "")


def cell(estimate: float, t: float, fmt: str = "+.4f") -> str:
    """A coefficient with its stars over its t, split by a newline the writer turns to makecell."""
    return f"{estimate:{fmt}}{stars(t)}\n({t:+.2f})"


def coef(model, name: str, fmt: str = "+.4f") -> str:
    """Either library's fit: statsmodels names its t `tvalues`, linearmodels `tstats`."""
    t = model.tvalues if hasattr(model, "tvalues") else model.tstats
    return cell(model.params[name], t[name], fmt)


def count(model) -> str:
    return f"{int(model.nobs):,}"


def absorbed(y: pd.Series, x: pd.DataFrame, effects: pd.DataFrame, cluster: pd.Series):
    """OLS with each column of `effects` absorbed as a fixed effect, errors clustered on
    `cluster`. The effects take the constant, so the model has none."""
    cats = effects.astype("category")
    return AbsorbingLS(y, x, absorb=cats, drop_absorbed=True).fit(
        cov_type="clustered", clusters=pd.factorize(cluster)[0])
