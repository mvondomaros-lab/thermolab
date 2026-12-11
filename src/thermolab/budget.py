"""An error budget: which model assumption costs how many kJ/mol in G?

Each notebook adds entries; the table persists between notebooks (stored next
to the calculation cache) and becomes a checklist for your own projects.
"""

from __future__ import annotations

import json

from . import cache
from .reaction import factor_in_K


def _path():
    return cache.directory() / "budget.json"


def _load() -> dict:
    path = _path()
    return json.loads(path.read_text()) if path.exists() else {}


def add(assumption: str, effect: float, example: str = "", note: str = "") -> None:
    """Record the effect on G (kJ/mol) of dropping or changing one assumption."""
    entries = _load()
    entries[assumption] = {"effect": float(effect), "example": example, "note": note}
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=1))


def table(T: float = 298.15):
    """All entries so far, with the factor in K each one corresponds to."""
    import pandas as pd

    rows = [
        {
            "assumption": name,
            "effect on G / kJ/mol": entry["effect"],
            "factor in K": max(factor_in_K(entry["effect"], T), factor_in_K(-entry["effect"], T)),
            "example": entry["example"],
            "note": entry["note"],
        }
        for name, entry in _load().items()
    ]
    columns = ["assumption", "effect on G / kJ/mol", "factor in K", "example", "note"]
    return pd.DataFrame(rows, columns=columns).set_index("assumption")


def reset() -> None:
    _path().unlink(missing_ok=True)
