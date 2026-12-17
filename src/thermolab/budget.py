"""An error budget: how large is the effect of each model assumption on G?

Each notebook collects the assumptions it examines in its own budget. The
entries live in the memory of the running kernel only: restarting the kernel
or ``reset()`` empties the budget, and running a notebook again rebuilds it.

Sign convention: an entry "X instead of Y" gives G(X) - G(Y), the change of G
(or of a reaction's Delta G) caused by using the approximation X in place of
the better treatment Y. The factor in K is the factor (at least 1) by which
this change raises or lowers an equilibrium constant.

Entries are kept in the order in which they were added. Adding an assumption
that is already there replaces its values and keeps its place, so running a
cell again does not add it twice.
"""

from __future__ import annotations

import functools
import math
import textwrap

from .reaction import decade, factor_in_K

_entries: dict[str, dict] = {}

WITHIN = "#4477AA"  # bars inside the band of a factor 10 in K
BEYOND = "#EE6677"  # bars outside it
BAND = "0.9"


def add(
    assumption: str, effect: float, example: str = "", note: str = "", *, part: int | None = None
) -> None:
    """Record the effect on G (kJ/mol) of one approximation.

    ``assumption`` reads "X instead of Y"; ``effect`` is G(X) - G(Y), the change
    caused by the approximation X. ``example`` names the molecule or reaction,
    ``note`` anything worth remembering. An effect that is not a finite number
    (e.g. from an empty table) is refused. ``part`` has no effect; notebooks from
    before December 2026 pass it.
    """
    effect = float(effect)
    if not math.isfinite(effect):
        raise ValueError(
            f"The effect of {assumption!r} is {effect}, not a number. The values it is "
            "computed from are incomplete, probably because an exercise above is unfinished."
        )
    _entries[assumption] = {"effect": effect, "example": example, "note": note}


def reset() -> None:
    """Delete all entries."""
    _entries.clear()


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
    """All entries, in the order in which they were added, with the factor in K of each.

    Values are rounded to ``digits`` decimals; ``digits=None`` keeps them unrounded
    and the factor in K as a number.
    """
    import pandas as pd

    rows = [
        {
            "assumption": name,
            "effect on G / kJ/mol": entry["effect"],
            "factor in K": max(factor_in_K(entry["effect"], T), factor_in_K(-entry["effect"], T)),
            "example": entry["example"],
            "note": entry["note"],
        }
        for name, entry in _entries.items()
    ]
    columns = ["assumption", "effect on G / kJ/mol", "factor in K", "example", "note"]
    frame = pd.DataFrame(rows, columns=columns).set_index("assumption")
    if digits is None:
        return frame
    frame = frame.round(digits)
    frame["factor in K"] = [_factor_text(f) for f in frame["factor in K"]]
    return _table_class()(frame)


def _value_text(value: float) -> str:
    """+1.6, −36.0, −230: the effect with its sign."""
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value):.0f}" if abs(value) >= 100 else f"{sign}{abs(value):.1f}"


def _power_of_ten(value, _position=None) -> str:
    exponent = int(round(value))
    return f"$10^{{{exponent}}}$" if abs(value - exponent) < 1e-6 else ""


def plot(T: float = 298.15, ax=None, pKa: bool = False, title: str | None = None):
    """Signed bars of all entries, first entry on top.

    The grey band marks effects smaller than a factor of 10 in K; bars beyond it
    have the second colour. The upper axis gives the effect in powers of ten in K
    (a higher Delta G lowers K), or with ``pKa=True`` in pKa units.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    one_decade = decade(T)
    names = list(_entries)
    effects = [_entries[name]["effect"] for name in names]
    labels = [
        textwrap.fill(f"{name} ({_entries[name]['example']})" if _entries[name]["example"]
                      else name, 48)
        for name in names
    ]  # fmt: skip
    lines = sum(label.count("\n") + 1 for label in labels)
    if ax is None:
        height = 1.55 + 0.3 * max(lines, 1) + 0.12 * len(names) + (0.3 if title else 0)
        _, ax = plt.subplots(figsize=(8, height), layout="constrained")
    figure = ax.figure
    ax.spines[["right"]].set_visible(False)
    rows = len(names)
    band_row = rows  # one free row below the bars for the label of the band
    ax.axvspan(-one_decade, one_decade, color=BAND, lw=0, zorder=0)
    if rows:
        ax.vlines(0, -0.5, rows - 0.5, color="0.3", lw=0.8, zorder=1)  # not through the label
    ax.barh(
        range(rows), effects, height=0.62, zorder=2,
        color=[BEYOND if abs(e) > one_decade else WITHIN for e in effects],
    )  # fmt: skip
    texts = [
        ax.annotate(
            _value_text(value), (value, y), xytext=(4 if value >= 0 else -4, 0),
            textcoords="offset points", ha="left" if value >= 0 else "right", va="center",
            fontsize=9,
        )
        for y, value in enumerate(effects)
    ]  # fmt: skip
    band_text = ax.text(0, band_row, "factor 10 in K", ha="center", va="center", fontsize=9,
                        color="0.35")  # fmt: skip
    ax.set_yticks(range(rows), labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(band_row + 0.6, -0.6)
    ax.set_xlabel("effect on G / kJ/mol")
    low = min([-one_decade, *effects]) * 1.04
    high = max([one_decade, *effects]) * 1.04
    ax.set_xlim(low, high)

    # Widen the axis until every value and the label of the band fit inside it.
    for _ in range(4):
        figure.canvas.draw()
        to_data = ax.transData.inverted()
        left, right = ax.get_xlim()
        for text in texts:
            box = text.get_window_extent()
            x0 = to_data.transform((box.x0, box.y0))[0]
            x1 = to_data.transform((box.x1, box.y0))[0]
            left, right = (
                min(left, x0 - 0.01 * (right - left)),
                max(right, x1 + 0.01 * (right - left)),
            )
        box = band_text.get_window_extent()
        width = abs(to_data.transform((box.x1, 0))[0] - to_data.transform((box.x0, 0))[0])
        if -width / 2 < left or width / 2 > right:  # no room in the middle: beside the band
            room_right, room_left = right - one_decade, -one_decade - left
            if room_right >= room_left:
                band_text.set_position((one_decade, band_row))
                band_text.set_ha("left")
            else:
                band_text.set_position((-one_decade, band_row))
                band_text.set_ha("right")
        if (left, right) == ax.get_xlim():
            break
        ax.set_xlim(left, right)

    if pKa:
        top = ax.secondary_xaxis(
            "top", functions=(lambda g: g / one_decade, lambda p: p * one_decade)
        )
        top.xaxis.set_major_locator(MaxNLocator(nbins=6))
        top.set_xlabel("error in pKa units")
    else:
        top = ax.secondary_xaxis(
            "top", functions=(lambda g: -g / one_decade, lambda d: -d * one_decade)
        )
        top.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
        top.xaxis.set_major_formatter(FuncFormatter(_power_of_ten))
        top.set_xlabel("factor in K")
    top.tick_params(labelsize=9)
    if title:
        ax.set_title(title, fontsize=11, loc="left")
    if not names:
        band_text.set_text("factor 10 in K; no entries yet")
        ax.set_yticks([])
    return ax
