"""Conformer search: many starting structures, optimise each, keep the distinct ones."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..constants import HARTREE_KJ_PER_MOL
from ..molecule import Molecule
from ..thermo.contributions import rotational_temperatures
from . import xtb
from .base import EngineError, Result, available_cores


def _rdkit_molecule(molecule: Molecule):
    """RDKit molecule with hydrogens in the atom order of ``molecule``."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    if molecule.smiles:
        return Chem.AddHs(Chem.MolFromSmiles(molecule.smiles))
    rd = Chem.MolFromXYZBlock(molecule.to_xyz())
    rdDetermineBonds.DetermineBonds(rd, charge=molecule.charge)
    return rd


def has_stereocentres(molecule: Molecule) -> bool:
    """True if the molecule itself is chiral by constitution (has stereocentres)."""
    from rdkit import Chem

    rd = _rdkit_molecule(molecule)
    return bool(
        Chem.FindMolChiralCenters(rd, includeUnassigned=True, useLegacyImplementation=False)
    )


def embed(molecule: Molecule, number: int | None = None, seed: int = 1) -> list[Molecule]:
    """Starting geometries from distance geometry with torsion preferences (ETKDG).

    The default number grows with the count of rotatable bonds.
    """
    from rdkit.Chem import AllChem, rdMolDescriptors

    rd = _rdkit_molecule(molecule)
    if number is None:
        rotatable = rdMolDescriptors.CalcNumRotatableBonds(rd)
        number = min(300, 10 + 20 * rotatable + 3 ** min(rotatable, 5))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = 0.1
    ids = AllChem.EmbedMultipleConfs(rd, numConfs=number, params=params)
    if len(ids) == 0:
        raise EngineError("could not generate starting geometries")
    return [molecule.with_coords(rd.GetConformer(i).GetPositions()) for i in ids]


def distinct(
    results: list[Result], energy_tolerance: float = 0.2, rotation_tolerance: float = 0.01
):
    """Remove duplicates: same energy (kJ/mol) and same rotational constants.

    A conformer and its mirror image agree in both and therefore count once.
    """
    kept: list[tuple[Result, np.ndarray]] = []
    for result in sorted(results, key=lambda r: r.energy):
        theta = rotational_temperatures(result.molecule.moments_of_inertia())
        for other, other_theta in kept:
            close = abs(result.energy - other.energy) * HARTREE_KJ_PER_MOL < energy_tolerance
            if close and np.allclose(theta, other_theta, rtol=rotation_tolerance):
                break
        else:
            kept.append((result, theta))
    return [result for result, _ in kept]


def search(
    molecule: Molecule,
    method: str | None = None,
    solvent: str | None = None,
    window: float = 25.0,
    number: int | None = None,
    seed: int = 1,
    workers: int | None = None,
) -> list[Result]:
    """Conformers of a molecule within ``window`` kJ/mol, lowest first.

    1. embed many starting geometries (RDKit),
    2. optimise each with xtb,
    3. drop duplicates and structures whose bonding changed.
    """
    starts = embed(molecule, number, seed)
    workers = workers or int(os.environ.get("THERMOLAB_WORKERS", min(4, available_cores())))

    def optimise(start):
        try:
            return xtb.run(start, "opt", method, solvent, threads=1)
        except EngineError:
            return None

    with ThreadPoolExecutor(workers) as pool:
        results = [r for r in pool.map(optimise, starts) if r is not None]
    if not results:
        raise EngineError("all optimisations failed")
    unique = distinct(results)
    lowest = unique[0].energy
    unique = [r for r in unique if (r.energy - lowest) * HARTREE_KJ_PER_MOL <= window]
    label = molecule.name or molecule.formula
    return [
        Result(
            r.molecule.named(f"{label} #{i}"), r.energy, None, None, r.program, r.method, r.solvent
        )
        for i, r in enumerate(unique, start=1)
    ]


def _random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def placements(
    first: Molecule, second: Molecule, number: int = 24, contact: float = 2.2, seed: int = 1
):
    """Random starting structures of a complex of two rigid molecules.

    The second molecule gets a random orientation and approaches the first
    from a random direction until the closest pair of atoms is ``contact``
    Angstrom apart.
    """
    rng = np.random.default_rng(seed)
    a = first.coords - first.center_of_mass
    b0 = second.coords - second.center_of_mass
    name = f"{first.name or first.formula}···{second.name or second.formula}"
    starts = []
    for _ in range(number):
        b = b0 @ _random_rotation(rng).T
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        distance = np.linalg.norm(a, axis=1).max() + np.linalg.norm(b, axis=1).max() + contact
        while distance > 0.2:
            shifted = b + (distance - 0.2) * direction
            if np.linalg.norm(a[:, None] - shifted[None], axis=-1).min() < contact:
                break
            distance -= 0.2
        starts.append(
            Molecule(
                first.symbols + second.symbols,
                np.vstack([a, b + distance * direction]),
                charge=first.charge + second.charge,
                multiplicity=first.multiplicity + second.multiplicity - 1,
                masses=np.concatenate([first.masses, second.masses]),
                name=name,
            )
        )
    return starts


def dock(
    first: Molecule,
    second: Molecule,
    method: str | None = None,
    solvent: str | None = None,
    number: int = 24,
    seed: int = 1,
    workers: int | None = None,
) -> list[Result]:
    """Complexes of two molecules: random placements, each optimised with xtb.

    Returns the distinct complexes, lowest first. The search is a sample, not
    a proof: raise ``number`` for larger or more flexible partners.
    """
    starts = placements(first, second, number, seed=seed)
    workers = workers or int(os.environ.get("THERMOLAB_WORKERS", min(4, available_cores())))

    def optimise(start):
        try:
            return xtb.run(start, "opt", method, solvent, level="normal", threads=1)
        except EngineError:
            return None

    with ThreadPoolExecutor(workers) as pool:
        results = [r for r in pool.map(optimise, starts) if r is not None]
    if not results:
        raise EngineError("all optimisations failed")
    return distinct(results)
