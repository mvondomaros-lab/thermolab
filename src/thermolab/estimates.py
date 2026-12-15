"""Estimates: write down a number before you calculate it, and collect points.

``estimate("rotation barrier of ethane", my_estimate, barrier, "kJ/mol")`` compares an
estimate with the calculated value. Three points for an estimate within the
tolerance (default: 10 % of the value), two within twice, one within four times
the tolerance. The first estimate counts; running the cell again does not change it.
The estimates are stored next to the error budget.
"""

from __future__ import annotations

import json
import math
import numbers

from . import budget
from ._options import InvalidInput


def _path():
    return budget._path().with_name("estimates.json")


def _load() -> dict:
    path = _path()
    return json.loads(path.read_text()) if path.exists() else {}


def points(estimate: float, value: float, tolerance: float) -> int:
    """0 to 3 points, depending on the distance in units of the tolerance."""
    distance = abs(estimate - value) / tolerance
    return 3 if distance <= 1 else 2 if distance <= 2 else 1 if distance <= 4 else 0


def estimate(name: str, estimate, value: float, unit: str = "", tolerance: float | None = None):
    """Compare your estimate with the calculated value and count the points.

    ``estimate`` is None until you replace it by a number; nothing is revealed before.
    """
    if estimate is None or estimate is ...:
        print("Write your estimate in place of None, then run the cell again.")
        return
    if not isinstance(estimate, numbers.Real) or isinstance(estimate, bool):
        raise InvalidInput(f"An estimate is one number, such as 12.5; got {estimate!r}.")
    value = float(value)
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


def estimates():
    """Table of all estimates so far."""
    import pandas as pd

    entries = _load()
    rows = [
        {
            "quantity": name,
            "your estimate": f"{e['estimate']:g} {e['unit']}",
            "result": f"{e['value']:.4g} {e['unit']}",
            "points": e["points"],
        }
        for name, e in entries.items()
    ]
    return pd.DataFrame(rows, columns=["quantity", "your estimate", "result", "points"]).set_index(
        "quantity"
    )
