"""Internal rotation about a bond: which atoms turn, with which inertia, in which mode."""

from __future__ import annotations

import numpy as np

from ._options import InvalidInput
from .constants import AMU, ANGSTROM
from .molecule import Molecule


def _structure(value, label: str) -> Molecule:
    """The molecule of a calculation result, or the molecule itself."""
    molecule = getattr(value, "molecule", value)
    if not isinstance(molecule, Molecule):
        got = "..." if value is ... else f"a value of type {type(value).__name__}"
        raise InvalidInput(f"{label} needs a tl.Molecule or a calculation result, got {got}.")
    return molecule


def bonds(molecule: Molecule, tolerance: float = 1.25) -> list[tuple[int, int]]:
    """Bonded atom pairs from distances: r < tolerance * (sum of covalent radii).

    ``molecule`` is a tl.Molecule or a calculation result (its ``.molecule`` is used).
    """
    from rdkit import Chem

    molecule = _structure(molecule, "rotor.bonds")

    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRcovalent(int(z)) for z in molecule.numbers])
    distances = np.linalg.norm(molecule.coords[:, None] - molecule.coords[None], axis=-1)
    close = distances < tolerance * (radii[:, None] + radii[None])
    return [
        (i, j) for i in range(molecule.natoms) for j in range(i + 1, molecule.natoms) if close[i, j]
    ]


def top_atoms(molecule: Molecule, i: int, j: int) -> list[int]:
    """Atoms on the side of atom ``j`` when the bond i-j is cut (``j`` included)."""
    neighbours: dict[int, set[int]] = {k: set() for k in range(molecule.natoms)}
    for a, b in bonds(molecule):
        neighbours[a].add(b)
        neighbours[b].add(a)
    seen, stack = {j}, [j]
    while stack:
        for k in neighbours[stack.pop()] - seen - {i}:
            seen.add(k)
            stack.append(k)
    if i in seen:
        raise ValueError("the bond is part of a ring: no internal rotation about it")
    return sorted(seen)


def _moment_about_axis(molecule: Molecule, atoms, origin, axis) -> float:
    r = (molecule.coords[atoms] - origin) * ANGSTROM
    perpendicular = r - np.outer(r @ axis, axis)
    return float((molecule.masses[atoms] * AMU) @ (perpendicular**2).sum(axis=1))


def reduced_inertia(molecule: Molecule, i: int, j: int) -> float:
    """Reduced moment of inertia I_r (kg m^2) for rotation about the bond i-j.

    Both parts turn about the bond axis in opposite directions:
    I_r = I_1 I_2 / (I_1 + I_2). Exact for two symmetric tops on a common
    axis (ethane); a good approximation when one part is much heavier.
    """
    axis = molecule.coords[j] - molecule.coords[i]
    axis = axis / np.linalg.norm(axis)
    top = top_atoms(molecule, i, j)
    rest = [k for k in range(molecule.natoms) if k not in top]
    first = _moment_about_axis(molecule, top, molecule.coords[i], axis)
    second = _moment_about_axis(molecule, rest, molecule.coords[i], axis)
    return first * second / (first + second)


def torsion_mode(result, i: int, j: int) -> tuple[int, float]:
    """Index of the normal mode that is the torsion about the bond i-j.

    Compares every mode with the counter-rotation of the two parts about the
    bond (in mass-weighted coordinates). Returns (index, overlap); an overlap
    well below 1 means the torsion is mixed with other motions.
    """
    molecule = result.molecule
    axis = molecule.coords[j] - molecule.coords[i]
    axis = axis / np.linalg.norm(axis)
    top = top_atoms(molecule, i, j)
    rest = [k for k in range(molecule.natoms) if k not in top]
    first = _moment_about_axis(molecule, top, molecule.coords[i], axis)
    second = _moment_about_axis(molecule, rest, molecule.coords[i], axis)
    rotation = np.cross(axis, molecule.coords - molecule.coords[i])
    rotation[top] *= 1 / first
    rotation[rest] *= -1 / second
    root = np.sqrt(molecule.masses)[:, None]
    reference = (rotation * root).ravel()
    reference /= np.linalg.norm(reference)
    overlaps = []
    for mode in result.modes:
        weighted = (np.asarray(mode) * root).ravel()
        overlaps.append(abs(weighted @ reference) / np.linalg.norm(weighted))
    index = int(np.argmax(overlaps))
    return index, float(overlaps[index])
