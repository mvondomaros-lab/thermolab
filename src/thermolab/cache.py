"""Remember finished calculations so that notebooks rerun instantly.

Results are stored as JSON under ``~/.cache/thermolab`` (or ``$THERMOLAB_CACHE``),
keyed by a hash of everything that defines the calculation.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .molecule import Molecule

ENABLED = True


def directory() -> Path:
    return Path(os.environ.get("THERMOLAB_CACHE", "~/.cache/thermolab")).expanduser()


def key(molecule: Molecule, *parts) -> str:
    """Hash of geometry (rounded), masses, charge, multiplicity and the settings."""
    payload = {
        "symbols": list(molecule.symbols),
        "coords": np.round(molecule.coords, 5).tolist(),
        "masses": np.round(molecule.masses, 4).tolist(),
        "charge": molecule.charge,
        "multiplicity": molecule.multiplicity,
        "smiles": molecule.smiles,
        "parts": [repr(p) for p in parts],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:24]


def fetch(name: str):
    """Stored JSON data for a key, or None."""
    path = directory() / f"{name}.json"
    if ENABLED and path.exists():
        return json.loads(path.read_text())
    return None


def store(name: str, data) -> None:
    if not ENABLED:
        return
    path = directory() / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data))
    temporary.replace(path)


def clear() -> None:
    """Delete all stored results."""
    shutil.rmtree(directory(), ignore_errors=True)
