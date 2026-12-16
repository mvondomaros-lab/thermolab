"""Semiempirical tight binding with xtb (GFN2-xTB by default) and CREST.

Fast enough for interactive work: seconds for molecules with tens of atoms.
"""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import replace

import numpy as np

from ..molecule import Molecule
from ..thermo.normalmodes import harmonic_analysis
from .base import EngineError, Result, find_program, run_program

METHODS = {
    "gfn2": ("--gfn", "2"),
    "gfn1": ("--gfn", "1"),
    "gfn0": ("--gfn", "0"),
    "gfnff": ("--gfnff",),
}
LABELS = {"gfn2": "GFN2-xTB", "gfn1": "GFN1-xTB", "gfn0": "GFN0-xTB", "gfnff": "GFN-FF"}


def _method(method: str | None) -> str:
    key = (method or "gfn2").lower().replace("-xtb", "").replace("-", "")
    if key not in METHODS:
        raise ValueError(f"unknown xtb method {method!r}; choose from {sorted(METHODS)}")
    return key


SOLVENT_MODELS = {"alpb": "ALPB", "gbsa": "GBSA", "cpcmx": "CPCM-X", "cosmo": "COSMO"}


def split_solvent(solvent: str | None) -> tuple[str | None, str | None]:
    """``"water"`` -> ("alpb", "water"); ``"cpcmx:water"`` -> ("cpcmx", "water")."""
    if not solvent:
        return None, None
    model, _, name = solvent.rpartition(":")
    model = (model or "alpb").lower()
    if model not in SOLVENT_MODELS:
        raise ValueError(f"unknown solvation model {model!r}; choose from {sorted(SOLVENT_MODELS)}")
    return model, name


def _flags(molecule: Molecule, method: str, solvent: str | None) -> list[str]:
    flags = [
        *METHODS[method],
        "--chrg",
        str(molecule.charge),
        "--uhf",
        str(molecule.multiplicity - 1),
    ]
    model, name = split_solvent(solvent)
    if model:
        flags += [f"--{model}", name]
    return flags


def _solvent_label(solvent: str | None) -> str | None:
    model, name = split_solvent(solvent)
    return f"{SOLVENT_MODELS[model]}({name})" if model else None


def _grep(text: str, label: str) -> float:
    """Last number printed after ``label`` in the xtb output."""
    return float(re.findall(rf"{label}\s+(-?\d+\.\d+)", text)[-1])


def _read_hessian(path, natoms: int) -> np.ndarray:
    values = [float(x) for line in path.read_text().splitlines()[1:] for x in line.split()]
    return np.array(values).reshape(3 * natoms, 3 * natoms)


def _read_xyz_frames(text: str):
    """Yield (comment, symbols, coords) for each frame of a multi-structure xyz file."""
    lines = text.splitlines()
    i = 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i])
        block = [line.split() for line in lines[i + 2 : i + 2 + n]]
        yield lines[i + 1], [b[0] for b in block], np.array([b[1:4] for b in block], dtype=float)
        i += n + 2


def run(
    molecule: Molecule,
    task: str = "optfreq",
    method: str | None = None,
    solvent: str | None = None,
    level: str = "tight",
    keep: str | None = None,
    threads: int | None = None,
) -> Result:
    """Run xtb. ``task``: ``energy``, ``opt``, ``freq`` (at the given geometry) or ``optfreq``.

    ``solvent`` names the solvent, optionally with a model in front:
    ``"water"`` (ALPB), ``"gbsa:water"``, ``"cosmo:water"``, ``"cpcmx:water"``.
    CPCM-X is available for single-point energies only.
    """
    key = _method(method)
    if split_solvent(solvent)[0] == "cpcmx" and task != "energy":
        raise ValueError(
            "CPCM-X gives single-point energies only: optimise with ALPB or in the gas phase first"
        )
    if molecule.natoms == 1 and task != "energy":
        # an atom has no internal coordinates: nothing to optimise, no vibrations
        result = run(molecule, "energy", method, solvent, level, keep, threads)
        if task == "opt":
            return result
        return replace(result, frequencies=np.array([]), modes=np.zeros((0, 1, 3)))
    task_flags = {
        "energy": [],
        "opt": ["--opt", level],
        "freq": ["--hess"],
        "optfreq": ["--ohess", level],
    }[task]
    command = [
        find_program("xtb"),
        "mol.xyz",
        *task_flags,
        *_flags(molecule, key, solvent),
        "--json",
    ]
    stdout, workdir = run_program(command, {"mol.xyz": molecule.to_xyz()}, keep, threads)
    try:
        if (workdir / "fort.6").exists():  # xtb prints the CPCM-X part there
            stdout += (workdir / "fort.6").read_text(errors="replace")
        energy = _grep(stdout, "TOTAL ENERGY")
        final = molecule
        if task in ("opt", "optfreq"):
            _, _, coords = next(_read_xyz_frames((workdir / "xtbopt.xyz").read_text()))
            final = molecule.with_coords(coords)
        frequencies = modes = None
        extra = {}
        if task in ("freq", "optfreq"):
            hessian = _read_hessian(workdir / "hessian", molecule.natoms)
            frequencies, modes, _ = harmonic_analysis(hessian, final.masses, final.coords)
            # xtb's own thermochemistry (1 atm, modified RRHO), kept for comparison.
            total = _grep(stdout, "TOTAL ENERGY")
            extra["program_thermo"] = {
                "H - E / Eh": _grep(stdout, "TOTAL ENTHALPY") - total,
                "G - E / Eh": _grep(stdout, "TOTAL FREE ENERGY") - total,
                "pressure / Pa": 101325.0,
                "model": "Grimme quasi-RRHO, cutoff 50 1/cm",
            }
        return Result(
            final, energy, frequencies, modes, "xtb", LABELS[key],
            _solvent_label(solvent), extra,
        )  # fmt: skip
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def scan(
    molecule: Molecule,
    dihedral: tuple[int, int, int, int],
    steps: int = 37,
    start: float | None = None,
    span: float = 360.0,
    method: str | None = None,
    solvent: str | None = None,
):
    """Relaxed scan of a dihedral angle (0-based atom indices).

    Returns (angles in degrees, energies in Hartree, list of molecules).
    """
    key = _method(method)
    i, j, k, m = (a + 1 for a in dihedral)
    begin = dihedral_angle(molecule.coords, dihedral) if start is None else start
    if abs(abs(dihedral_angle(molecule.coords, dihedral)) - 180.0) < 0.1:
        # xtb's dihedral constraint has no force at exactly 180 degrees: the scan
        # would stay at the start. A small turn of the first atom gives it one.
        molecule = molecule.with_coords(_turn_atom(molecule.coords, dihedral, 0.5))
    control = (
        "$constrain\n force constant=1.0\n"
        f" dihedral: {i},{j},{k},{m},{begin:.4f}\n"
        f"$scan\n 1: {begin:.4f},{begin + span:.4f},{steps}\n$end\n"
    )
    command = [
        find_program("xtb"), "mol.xyz", "--opt", "tight", "--input", "scan.inp",
        *_flags(molecule, key, solvent),
    ]  # fmt: skip
    _, workdir = run_program(command, {"mol.xyz": molecule.to_xyz(), "scan.inp": control})
    try:
        frames = list(_read_xyz_frames((workdir / "xtbscan.log").read_text()))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    energies = np.array(
        [float(re.search(r"energy:\s*(-?\d+\.\d+)", c).group(1)) for c, _, _ in frames]
    )
    structures = [molecule.with_coords(xyz) for _, _, xyz in frames]
    angles = np.linspace(begin, begin + span, steps)
    return angles, energies, structures


def crest_conformers(
    molecule: Molecule,
    method: str | None = None,
    solvent: str | None = None,
    window: float = 25.0,
    quick: bool = True,
    threads: int = 2,
) -> list[Result]:
    """Conformer search with CREST (metadynamics-based sampling on the xtb surface).

    Returns the unique conformers within ``window`` kJ/mol, lowest first.
    Mirror images and rotamers of one conformer appear once.
    """
    key = _method(method)
    command = [
        find_program("crest"), "mol.xyz", *METHODS[key][:1], *METHODS[key][1:],
        "--chrg", str(molecule.charge), "--uhf", str(molecule.multiplicity - 1),
        "--ewin", f"{window / 4.184:.3f}", "-T", str(threads),
    ]  # fmt: skip
    if key == "gfn2":
        command[2:4] = ["--gfn2"]
    elif key == "gfn1":
        command[2:4] = ["--gfn1"]
    elif key == "gfn0":
        command[2:4] = ["--gfn0"]
    if solvent:
        command += ["--alpb", solvent]
    if quick:
        command += ["--quick"]
    _, workdir = run_program(command, {"mol.xyz": molecule.to_xyz()})
    try:
        path = workdir / "crest_conformers.xyz"
        if not path.exists():
            raise EngineError("CREST finished without writing conformers")
        frames = list(_read_xyz_frames(path.read_text()))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    results = []
    for number, (comment, _, coords) in enumerate(frames, start=1):
        member = molecule.with_coords(coords).named(
            f"{molecule.name or molecule.formula} #{number}"
        )
        results.append(
            Result(
                member,
                float(comment.split()[0]),
                None,
                None,
                "crest",
                LABELS[key],
                _solvent_label(solvent),
            )
        )
    return results


def _turn_atom(coords, dihedral, degrees: float) -> np.ndarray:
    """Coordinates with the first atom of ``dihedral`` turned about the central bond."""
    i, j, k, _ = dihedral
    coords = np.array(coords, dtype=float)
    axis = coords[k] - coords[j]
    axis /= np.linalg.norm(axis)
    v = coords[i] - coords[j]
    t = math.radians(degrees)
    turned = (
        v * math.cos(t) + np.cross(axis, v) * math.sin(t) + axis * (axis @ v) * (1 - math.cos(t))
    )
    coords[i] = coords[j] + turned
    return coords


def dihedral_angle(coords, atoms) -> float:
    """Dihedral angle in degrees of four atoms (0-based indices)."""
    p0, p1, p2, p3 = (np.asarray(coords)[a] for a in atoms)
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - (b0 @ b1) * b1
    w = b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))
