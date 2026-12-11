"""Read results of other programs.

The thermochemistry needs only three things from an electronic-structure
program: the geometry, the electronic energy and the harmonic wavenumbers.
:func:`read` extracts them from the output of Gaussian, Turbomole, xtb, Psi4,
Q-Chem, NWChem and others (parsed with cclib).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from .constants import ANGSTROM, BOHR, HARTREE, SYMBOLS
from .engines.base import Result
from .molecule import Molecule

EV = 1.602176634e-19  # J


def _last_number(text: str, label: str) -> float:
    return float(re.findall(rf"{label}\s+(-?\d+\.\d+)", text)[-1])


def example(name: str = "") -> Path:
    """Path of a file in thermolab's ``examples`` folder (or of the folder itself)."""
    for folder in (
        Path(__file__).resolve().parents[2] / "examples",
        Path.cwd() / "examples",
        Path.cwd().parent / "examples",
    ):
        if folder.is_dir():
            return folder / name if name else folder
    raise FileNotFoundError("the examples folder of thermolab was not found")


def _read_repaired(path: Path):
    """Parse a copy of an output whose version header cclib cannot digest."""
    import logging
    import tempfile

    import cclib

    text = path.read_text(errors="replace")
    text = re.sub(r"Git: Rev \{\} \w+", "Git: Rev {master} 0000000", text)  # Psi4 conda builds
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / path.name
        copy.write_text(text)
        return cclib.io.ccread(str(copy), loglevel=logging.CRITICAL)


def read(path, name: str | None = None) -> Result:
    """Read a calculation from a file.

    Accepts thermolab JSON files, xyz files (geometry only, energy 0), Turbomole
    job directories and output files of common quantum chemistry programs. The program's own
    thermochemistry, where printed, ends up in ``result.extra["program_thermo"]``
    so that you can compare it with yours.
    """
    path = Path(path)
    if path.is_dir():
        return read_turbomole(path, name)
    if path.suffix == ".json":
        return Result.load(path)
    if path.suffix == ".xyz":
        return Result(Molecule.from_xyz(path), 0.0, program="xyz file")

    head = path.read_text(errors="replace")[:4000]
    if "Psi4: An Open-Source" in head:
        return read_psi4(path, name)

    import cclib

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            data = cclib.io.ccread(str(path))
        except Exception:  # noqa: BLE001 - retry once with a repaired header
            data = _read_repaired(path)
    if data is None:
        raise ValueError(f"{path} is not the output of a program cclib recognises")

    molecule = Molecule(
        tuple(SYMBOLS[z - 1] for z in data.atomnos),
        data.atomcoords[-1],
        charge=int(getattr(data, "charge", 0)),
        multiplicity=int(getattr(data, "mult", 1)),
        name=name or path.stem,
    )
    energy = float(data.scfenergies[-1]) * EV / HARTREE if hasattr(data, "scfenergies") else 0.0
    frequencies = np.array(data.vibfreqs, dtype=float) if hasattr(data, "vibfreqs") else None
    modes = np.array(data.vibdisps, dtype=float) if hasattr(data, "vibdisps") else None

    if frequencies is not None and len(frequencies) == 3 * molecule.natoms:
        # Some programs also print the translations and rotations (wavenumber ~ 0).
        external = 5 if molecule.shape == "linear" else 6
        keep = np.sort(np.argsort(np.abs(frequencies))[external:])
        frequencies = frequencies[keep]
        modes = modes[keep] if modes is not None and len(modes) == 3 * molecule.natoms else modes

    metadata = getattr(data, "metadata", {})
    package = str(metadata.get("package", ""))
    level = [
        metadata.get("functional") or (metadata.get("methods") or [""])[-1],
        metadata.get("basis_set"),
    ]
    methods = "/".join(str(x) for x in level if x)
    extra = {}
    text = path.read_text(errors="replace")
    if package.lower() == "xtb" and "TOTAL FREE ENERGY" in text:
        total = _last_number(text, "TOTAL ENERGY")
        extra["program_thermo"] = {
            "H - E / Eh": _last_number(text, "TOTAL ENTHALPY") - total,
            "G - E / Eh": _last_number(text, "TOTAL FREE ENERGY") - total,
            "temperature / K": 298.15,
            "pressure / Pa": 101325.0,
        }
    elif hasattr(data, "freeenergy") and abs(float(data.freeenergy) - energy) < 5.0:
        extra["program_thermo"] = {
            "H - E / Eh": float(data.enthalpy) - energy,
            "G - E / Eh": float(data.freeenergy) - energy,
            "temperature / K": float(getattr(data, "temperature", 298.15)),
            "pressure / Pa": float(getattr(data, "pressure", 1.0)) * 101325.0,
        }
    return Result(molecule, energy, frequencies, modes, package, methods, None, extra)


def read_psi4(path, name: str | None = None) -> Result:
    """Read a Psi4 output file (geometry, energy, wavenumbers, Psi4's thermochemistry)."""
    path = Path(path)
    text = path.read_text(errors="replace")
    blocks = list(
        re.finditer(
            r"Geometry \(in Angstrom\), charge = (-?\d+), multiplicity = (\d+):\s*\n\s*\n(.*?)\n\s*\n",
            text,
            re.DOTALL,
        )
    )
    if not blocks:
        raise ValueError(f"no geometry found in {path}")
    last = blocks[-1]
    symbols, coords = [], []
    for line in last.group(3).splitlines():
        parts = line.split()
        symbols.append(parts[0])
        coords.append([float(x) for x in parts[1:4]])
    molecule = Molecule(
        tuple(symbols), np.array(coords), charge=int(last.group(1)), multiplicity=int(last.group(2)),
        name=name or path.stem,
    )  # fmt: skip

    frequencies = None
    analysis = text.rfind("post-proj  all modes")
    if analysis >= 0:
        values = []
        for line in re.findall(r"Freq \[cm\^-1\](.*)", text[analysis:]):
            for item in line.split():
                values.append(-float(item[:-1]) if item.endswith("i") else float(item))
        frequencies = np.array(values)

    def last_number(pattern: str):
        found = re.findall(pattern, text)
        return float(found[-1]) if found else None

    energy = last_number(r"Total E_e, Electronic energy at well bottom\s+(-?\d+\.\d+)")
    if energy is None:
        energy = last_number(r"Total Energy =\s+(-?\d+\.\d+)") or 0.0
    extra = {}
    correction_g = last_number(r"Correction G\s.*?(-?\d+\.\d+) \[Eh\]")
    if correction_g is not None:
        extra["program_thermo"] = {
            "H - E / Eh": last_number(r"Correction H\s.*?(-?\d+\.\d+) \[Eh\]"),
            "G - E / Eh": correction_g,
            "S / J/(mol K)": last_number(r"Total S\s.*?(-?\d+\.\d+) \[J/\(mol K\)\]"),
            "symmetry number": last_number(r"symmetry no\. = (\d+)"),
            "temperature / K": last_number(r"Temperature \(K\)\s*=?\s*(\d+\.\d+)") or 298.15,
            "pressure / Pa": last_number(r"Pressure \(Pa\)\s*=?\s*(\d+\.\d+)") or 101325.0,
        }
    method = re.search(r"frequenc(?:y|ies)\('([^']+)'", text)
    basis = re.search(r"set basis (\S+)", text)
    level = "/".join(m.group(1) for m in (method, basis) if m)
    return Result(molecule, energy, frequencies, None, "Psi4", level, None, extra)


def _data_group(text: str, keyword: str) -> list[str]:
    """Lines of a Turbomole data group ``$keyword`` (without comment lines)."""
    match = re.search(
        rf"^\${re.escape(keyword)}.*?\n(.*?)(?=^\$)", text, flags=re.MULTILINE | re.DOTALL
    )
    if not match:
        return []
    return [
        line
        for line in match.group(1).splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def read_turbomole(directory, name: str | None = None) -> Result:
    """Read a Turbomole job directory: ``coord``, ``energy``, ``vibspectrum``, ``control``.

    The energy is the last total energy in the ``energy`` file. For double
    hybrids and other post-SCF methods that file holds the SCF part only;
    pass the final energy to ``thermochemistry(..., energy=...)`` yourself.
    """
    directory = Path(directory)
    symbols, coords = [], []
    for line in _data_group((directory / "coord").read_text(), "coord"):
        parts = line.split()
        symbols.append(parts[3])
        coords.append([float(x) for x in parts[:3]])
    control = (directory / "control").read_text() if (directory / "control").exists() else ""
    charge = re.search(r"^\$charge.*?\n\s*(-?\d+(?:\.\d+)?)", control, flags=re.MULTILINE)
    molecule = Molecule(
        tuple(symbols),
        np.array(coords) * BOHR / ANGSTROM,
        charge=round(float(charge.group(1))) if charge else 0,
        name=name or directory.name,
    )
    energy = 0.0
    if (directory / "energy").exists():
        lines = _data_group((directory / "energy").read_text(), "energy")
        energy = float(lines[-1].split()[1]) if lines else 0.0
    frequencies = None
    if (directory / "vibspectrum").exists():
        text = (directory / "vibspectrum").read_text()
        values = [
            float(re.findall(r"-?\d+\.\d+", line)[0])
            for line in _data_group(text, "vibrational spectrum")
        ]
        frequencies = np.array(
            [v for v in values if abs(v) > 1e-2]
        )  # drop translations and rotations
    functional = re.search(r"^\s*functional\s+(\S+)", control, flags=re.MULTILINE)
    basis = re.search(r"basis\s*=\s*\S+\s+(\S+)", control)
    level = "/".join(m.group(1) for m in (functional, basis) if m)
    solvent = "COSMO" if "$cosmo" in control else None
    return Result(molecule, energy, frequencies, None, "Turbomole", level, solvent)
