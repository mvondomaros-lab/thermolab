"""Estimates: write down a number before you calculate it, and collect points.

``estimate("rotation barrier of ethane", my_estimate, barrier, "kJ/mol")`` compares an
estimate with the calculated value. Three points for an estimate within the
tolerance (default: 10 % of the value), two within twice, one within four times
the tolerance. The first estimate counts; running the cell again does not change it. If the result
changes because a mistake in the cell was corrected, the first estimate is counted again.
The estimates are kept across notebooks and kernel restarts, in ``estimates.json``
next to the calculation cache (``$THERMOLAB_ESTIMATES`` selects another file; the
notebook tests use it to keep their estimates out of yours).
"""

from __future__ import annotations

import json
import math
import numbers
import os
from pathlib import Path

from . import cache
from ._options import InvalidInput


def _path() -> Path:
    if "THERMOLAB_ESTIMATES" in os.environ:
        return Path(os.environ["THERMOLAB_ESTIMATES"]).expanduser()
    return cache.directory() / "estimates.json"


def _load() -> dict:
    path = _path()
    return json.loads(path.read_text()) if path.exists() else {}


def points(estimate: float, value: float, tolerance: float) -> int:
    """0 to 3 points, depending on the distance in units of the tolerance."""
    distance = abs(estimate - value) / tolerance
    return 3 if distance <= 1 else 2 if distance <= 2 else 1 if distance <= 4 else 0


def _rule(tolerance: float | None, unit: str) -> str:
    """How the points are given, in words."""
    if tolerance is None:
        one, two, four = "10 %", "20 %", "40 %"
    else:
        one, two, four = (f"{n * tolerance:g}{unit}" for n in (1, 2, 4))
    return f"3 points within {one} of the result, 2 within {two}, 1 within {four}"


def estimate(name: str, estimate, value: float, unit: str = "", tolerance: float | None = None):
    """Compare your estimate with the calculated value and count the points.

    ``estimate`` is None until you replace it by a number; nothing is revealed before.
    """
    if estimate is None or estimate is ...:
        print("Write your estimate in place of None, then run the cell again.")
        print(f"Points: {_rule(tolerance, f' {unit}' if unit else '')}.")
        return
    if not isinstance(estimate, numbers.Real) or isinstance(estimate, bool):
        raise InvalidInput(f"An estimate is one number, such as 12.5; got {estimate!r}.")
    value = float(value)
    rule = _rule(tolerance, f" {unit}" if unit else "")
    tolerance = tolerance or 0.1 * abs(value) or 1.0
    entries = _load()
    known = name in entries
    if not known:
        entries[name] = {
            "estimate": float(estimate), "value": value, "unit": unit,
            "points": points(float(estimate), value, tolerance),
        }  # fmt: skip
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    entry = entries[name]
    if not math.isclose(entry["value"], value, rel_tol=1e-3):
        # the calculation was corrected since: count the first estimate against the new result
        entry["value"], entry["points"] = value, points(entry["estimate"], value, tolerance)
        _path().write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    digits = max(0, 2 - math.floor(math.log10(abs(value)))) if value else 1
    digits = min(digits, 3)
    unit = f" {unit}" if unit else ""
    shown = f"{value:g}" if value.is_integer() else f"{value:.{digits}f}"
    print(f"{name}: result {shown}{unit}, your estimate {estimate:g}{unit}")
    score = f"{entry['points']} of 3 points"
    if known and entry["estimate"] != float(estimate):
        score += f" (your first estimate, {entry['estimate']:g}{unit}, counts)"
    total = sum(e["points"] for e in entries.values())
    print(f"{score}; total so far: {total} of {3 * len(entries)}")
    print(f"({rule})")


def record_best(name: str, found: float, value: float, unit: str, tolerance: float) -> int:
    """Count a result of a game, where the best attempt counts; returns its points."""
    entries = _load()
    score = points(found, value, tolerance)
    if name not in entries or score > entries[name]["points"]:
        entries[name] = {"estimate": found, "value": value, "unit": unit, "points": score}
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=1, ensure_ascii=False))
    return score


def estimates():
    """Table of all estimates so far."""
    import pandas as pd

    entries = _load()
    if entries:
        total = sum(e["points"] for e in entries.values())
        print(f"total: {total} of {3 * len(entries)} points")
    rows = [
        {
            "quantity": name,
            "your estimate": f"{e['estimate']:.4g} {e['unit']}",
            "result": f"{e['value']:.4g} {e['unit']}",
            "points": e["points"],
        }
        for name, e in entries.items()
    ]
    return pd.DataFrame(rows, columns=["quantity", "your estimate", "result", "points"]).set_index(
        "quantity"
    )
