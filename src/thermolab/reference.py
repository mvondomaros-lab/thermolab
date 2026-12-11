"""Precomputed reference calculations shipped with the package.

Density functional results for the workshop molecules, so that every notebook
can compare the fast method with a better one without waiting.
"""

from __future__ import annotations

import re
from pathlib import Path

from .engines.base import Result

DATA = Path(__file__).parent / "data"
DEFAULT_LEVEL = "b3lyp-d4/def2-tzvp"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def path(name: str, level: str = DEFAULT_LEVEL, solvent: str | None = None) -> Path:
    folder = _slug(level) + (f"-{_slug(solvent)}" if solvent else "")
    return DATA / folder / f"{_slug(name)}.json"


def load(name: str, level: str = DEFAULT_LEVEL, solvent: str | None = None) -> Result:
    """Reference result for a molecule by name, e.g. ``load("water")``."""
    file = path(name, level, solvent)
    if not file.exists():
        raise KeyError(
            f"no reference data for {name!r}; available: {', '.join(available(level, solvent))}"
        )
    return Result.load(file)


def available(level: str = DEFAULT_LEVEL, solvent: str | None = None) -> list[str]:
    folder = path("x", level, solvent).parent
    return sorted(Result.load(f).molecule.name for f in folder.glob("*.json"))
