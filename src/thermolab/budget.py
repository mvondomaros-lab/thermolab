"""An error budget: how large is the effect of each model assumption on G?

The notebooks add one entry per assumption they examine; the table grows with
the parts you work through and becomes a checklist for your own projects.

Sign convention: an entry "X instead of Y" gives G(X) - G(Y), the change of G
(or of a reaction's Delta G) caused by using the approximation X in place of
the better treatment Y. The factor in K is the factor (at least 1) by which
this change raises or lowers an equilibrium constant.

The entries are stored in ``budget.json`` next to the calculation cache
(``$THERMOLAB_BUDGET`` selects another file; the notebook tests use it to keep
their entries out of your table). Entries are keyed by the assumption, so
running a notebook again updates its entries instead of adding them twice.
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path

from . import cache
from .reaction import factor_in_K


def _path() -> Path:
    if "THERMOLAB_BUDGET" in os.environ:
        return Path(os.environ["THERMOLAB_BUDGET"]).expanduser()
    return cache.directory() / "budget.json"


def _load() -> dict:
    path = _path()
    return json.loads(path.read_text()) if path.exists() else {}


def add(
    assumption: str, effect: float, example: str = "", note: str = "", *, part: int | None = None
) -> None:
    """Record the effect on G (kJ/mol) of one approximation.

    ``assumption`` reads "X instead of Y"; ``effect`` is G(X) - G(Y), the change
    caused by the approximation X. ``part`` is the number of the notebook; the
    table is ordered by it. An effect that is not a finite number (e.g. from an
    empty table) is refused.
    """
    effect = float(effect)
    if not math.isfinite(effect):
        raise ValueError(
            f"The effect of {assumption!r} is {effect}, not a number. The values it is "
            "computed from are incomplete, probably because an exercise above is unfinished."
        )
    entries = _load()
    entries[assumption] = {"part": part, "effect": effect, "example": example, "note": note}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=1))


def _factor_text(factor: float) -> str:
    """1.27, 5.4, 56, 9.9e33: readable at a glance."""
    if factor < 2:
        return f"{factor:.2f}"
    if factor < 10:
        return f"{factor:.1f}"
    if factor < 1e4:
        return f"{factor:.0f}"
    mantissa, exponent = f"{factor:.1e}".split("e")
    return f"{mantissa}e{int(exponent)}"


@functools.cache
def _table_class():
    import pandas as pd

    class BudgetTable(pd.DataFrame):
        """A table that shows its notes in full."""

        @property
        def _constructor(self):
            return pd.DataFrame

        def _repr_html_(self):
            with pd.option_context("display.max_colwidth", None, "display.width", None):
                return super()._repr_html_()

        def __repr__(self):
            with pd.option_context("display.max_colwidth", None, "display.width", None):
                return super().__repr__()

    return BudgetTable


def table(T: float = 298.15, digits: int | None = 2):
    """All entries so far, ordered by part, with the factor in K each one corresponds to.

    Values are rounded to ``digits`` decimals; ``digits=None`` keeps them unrounded
    and the factor in K as a number.
    """
    import pandas as pd

    entries = _load()
    order = sorted(
        entries,
        key=lambda name: (entries[name].get("part") is None, entries[name].get("part") or 0),
    )
    rows = [
        {
            "assumption": name,
            "part": entries[name].get("part"),
            "effect on G / kJ/mol": entries[name]["effect"],
            "factor in K": max(
                factor_in_K(entries[name]["effect"], T), factor_in_K(-entries[name]["effect"], T)
            ),
            "example": entries[name]["example"],
            "note": entries[name]["note"],
        }
        for name in order
    ]
    columns = ["assumption", "part", "effect on G / kJ/mol", "factor in K", "example", "note"]
    frame = pd.DataFrame(rows, columns=columns).set_index("assumption")
    frame["part"] = frame["part"].astype("Int64")
    if digits is None:
        return frame
    frame = frame.round(digits)
    frame["factor in K"] = [_factor_text(f) for f in frame["factor in K"]]
    return _table_class()(frame)


def plot(T: float = 298.15, ax=None):
    """Bars of all entries on a logarithmic scale; dashed line: a factor of 10 in K."""
    import matplotlib.pyplot as plt

    from .reaction import decade

    frame = table(T, digits=None)
    effects = frame["effect on G / kJ/mol"].abs()
    effects = effects[effects >= 0.005].iloc[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 1.1 + 0.34 * max(len(effects), 1)), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    larger = effects >= decade(T)
    ax.barh(range(len(effects)), effects, color=["#EE6677" if x else "#4477AA" for x in larger])
    for y, value in enumerate(effects):
        ax.annotate(
            f" {value:.0f}" if value >= 100 else f" {value:.1f}",
            (value, y),
            va="center",
            fontsize=9,
        )
    ax.axvline(decade(T), color="0.3", lw=1, ls="--")
    ax.annotate("factor 10 in K ", (decade(T), 1.0), xycoords=("data", "axes fraction"),
                ha="right", va="bottom", fontsize=9, color="0.3")  # fmt: skip
    labels = [
        f"{name} ({frame.loc[name, 'example']})" if frame.loc[name, "example"] else name
        for name in effects.index
    ]
    ax.set_yticks(range(len(effects)), labels, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(0.05, max(20.0, 3 * effects.max()) if len(effects) else 20.0)
    ax.set_xlabel("size of the effect on G / kJ/mol")
    return ax


def reset() -> None:
    """Delete all entries."""
    _path().unlink(missing_ok=True)
