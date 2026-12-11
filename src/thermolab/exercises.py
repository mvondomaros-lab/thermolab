"""Help for the workshop exercises: a hint first, then one possible solution."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).parent / "data"


def _lookup(name: str, exercise: str) -> str:
    entries = json.loads((DATA / name).read_text())
    key = str(exercise).strip()
    if key not in entries:
        raise KeyError(
            f"no exercise {key!r}; exercises are numbered like '3.2' (part 3, second exercise)"
        )
    return entries[key]


def hint(exercise: str) -> None:
    """Print a hint for an exercise, e.g. ``tl.hint("1.2")``."""
    text = _lookup("hints.json", exercise) or "No hint for this exercise."
    print(f"Hint for exercise {exercise}:\n{text}")
    print(f'\nStill stuck? tl.solution("{exercise}") shows one way to do it.')


def solution(exercise: str) -> None:
    """Print one possible solution of an exercise, e.g. ``tl.solution("1.2")``."""
    print(f"# One solution of exercise {exercise}:\n{_lookup('solutions.json', exercise)}")
