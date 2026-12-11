"""Calculations in one line each: the workflow from structure to free energy.

Every function takes a :class:`~thermolab.Molecule` and the name of an engine
(``"xtb"`` or ``"pyscf"``) and returns results that
:func:`~thermolab.thermochemistry` understands. Finished calculations are cached.
"""

from __future__ import annotations

import numpy as np

from . import cache
from .constants import HARTREE_KJ_PER_MOL, ROOM_TEMPERATURE, STANDARD_PRESSURE
from .ensemble import Ensemble
from .engines.base import Result
from .molecule import Molecule
from .thermo import thermochemistry

ENGINES = ("xtb", "pyscf")


def _engine(name: str):
    if name == "xtb":
        from .engines import xtb as module
    elif name == "pyscf":
        from .engines import pyscf as module
    else:
        raise ValueError(f"unknown engine {name!r}; choose from {ENGINES}")
    return module


def _as_molecule(source) -> Molecule:
    if isinstance(source, str):
        return Molecule.from_smiles(source)
    return getattr(source, "molecule", source)


def _run(task: str, source, engine: str, method, solvent, use_cache: bool) -> Result:
    molecule = _as_molecule(source)
    name = cache.key(molecule, task, engine, method, solvent)
    stored = cache.fetch(name) if use_cache else None
    if stored is not None:
        return Result.from_dict(stored)
    result = _engine(engine).run(molecule, task, method, solvent)
    if use_cache:
        cache.store(name, result.to_dict())
    return result


def singlepoint(molecule, engine="xtb", method=None, solvent=None, cache=True) -> Result:
    """Electronic energy at the given geometry."""
    return _run("energy", molecule, engine, method, solvent, cache)


def optimize(molecule, engine="xtb", method=None, solvent=None, cache=True) -> Result:
    """Relax the geometry to the nearest stationary point."""
    return _run("opt", molecule, engine, method, solvent, cache)


def frequencies(molecule, engine="xtb", method=None, solvent=None, cache=True) -> Result:
    """Hessian and harmonic wavenumbers at the given (already optimised) geometry."""
    return _run("freq", molecule, engine, method, solvent, cache)


def optfreq(molecule, engine="xtb", method=None, solvent=None, cache=True) -> Result:
    """Optimise, then compute harmonic wavenumbers: the standard first two steps.

    ``molecule`` may also be a SMILES string or a previous result.
    """
    return _run("optfreq", molecule, engine, method, solvent, cache)


def scan(
    molecule, dihedral, steps: int = 37, span: float = 360.0, method=None, solvent=None, cache=True
):
    """Relaxed torsion scan with xtb.

    ``dihedral`` holds four 0-based atom indices. Returns the angles (degrees,
    starting at the current value), the energies relative to the lowest point
    (kJ/mol) and the structures.
    """
    from .engines import xtb

    molecule = _as_molecule(molecule)
    name = globals()["cache"].key(molecule, "scan", tuple(dihedral), steps, span, method, solvent)
    stored = globals()["cache"].fetch(name) if cache else None
    if stored is None:
        angles, energies, structures = xtb.scan(
            molecule, tuple(dihedral), steps, None, span, method, solvent
        )
        stored = {
            "angles": angles.tolist(),
            "energies": energies.tolist(),
            "coords": [s.coords.tolist() for s in structures],
        }
        if cache:
            globals()["cache"].store(name, stored)
    energies = np.array(stored["energies"])
    structures = [molecule.with_coords(c) for c in stored["coords"]]
    return np.array(stored["angles"]), (energies - energies.min()) * HARTREE_KJ_PER_MOL, structures


def conformers(
    molecule,
    method=None,
    solvent=None,
    window: float = 25.0,
    number: int | None = None,
    mirror_images: bool | None = None,
    search: str = "embed",
    T: float = ROOM_TEMPERATURE,
    cache=True,
) -> Ensemble:
    """Search the conformers of a molecule (xtb energies) and return them as an ensemble.

    The members are calculation results; their electronic energies stand in
    for the free energies until :func:`refine` adds the thermal contributions.

    mirror_images : count a chiral conformer twice, because its mirror image
        is a second, equally populated minimum. Default: yes, unless the
        molecule has stereocentres (then the mirror image is another compound).
    search : ``"embed"`` (RDKit starting structures + xtb) or ``"crest"``.
    """
    from .engines import conformers as searcher
    from .engines import xtb

    molecule = _as_molecule(molecule)
    name = globals()["cache"].key(molecule, "conformers", search, method, solvent, window, number)
    stored = globals()["cache"].fetch(name) if cache else None
    if stored is None:
        if search == "crest":
            found = xtb.crest_conformers(molecule, method, solvent, window)
        else:
            found = searcher.search(molecule, method, solvent, window, number)
        stored = [r.to_dict() for r in found]
        if cache:
            globals()["cache"].store(name, stored)
    members = [Result.from_dict(d) for d in stored]
    if mirror_images is None:
        mirror_images = not searcher.has_stereocentres(molecule)
    energies = np.array([m.energy for m in members]) * HARTREE_KJ_PER_MOL
    return Ensemble(members, energies, T, _degeneracies(members, mirror_images))


def _degeneracies(members, mirror_images: bool):
    if not mirror_images:
        return None
    return np.array([2 if getattr(m, "molecule", m).is_chiral else 1 for m in members])


def refine(
    ensemble: Ensemble,
    engine="xtb",
    method=None,
    solvent=None,
    T: float = ROOM_TEMPERATURE,
    p: float = STANDARD_PRESSURE,
    vib: str = "grimme",
    cache=True,
    **options,
) -> Ensemble:
    """Free energy of every conformer: optimise, frequencies, thermochemistry.

    Returns an ensemble whose members are :class:`~thermolab.Thermochemistry`
    objects. Each conformer carries its own rotational symmetry number.
    """
    members = []
    for member in ensemble.members:
        result = optfreq(member, engine, method, solvent, cache)
        members.append(thermochemistry(result, T=T, p=p, vib=vib, **options))
    mirror = ensemble.degeneracies is not None
    return Ensemble(members, [m.G for m in members], T, _degeneracies(members, mirror))


def dock(first, second, method=None, solvent=None, number: int = 24, cache=True) -> Result:
    """Lowest complex of two molecules.

    ``number`` random relative placements are optimised with xtb; the lowest
    structure is returned. Atoms of the first molecule come first.
    """
    from .engines import conformers as searcher

    first, second = _as_molecule(first), _as_molecule(second)
    name = globals()["cache"].key(
        first, "dock2", globals()["cache"].key(second), method, solvent, number
    )
    stored = globals()["cache"].fetch(name) if cache else None
    if stored is None:
        stored = searcher.dock(first, second, method, solvent, number)[0].to_dict()
        if cache:
            globals()["cache"].store(name, stored)
    return Result.from_dict(stored)


def to_minimum(
    result, engine="xtb", method=None, solvent=None, amplitude=0.3, attempts=4, cache=True
) -> Result:
    """Leave a saddle point: step along the imaginary modes and optimise again.

    Repeats until the frequency calculation shows no imaginary mode (at most
    ``attempts`` times) and returns the last result. ``amplitude`` is the
    largest atomic displacement of each step in Angstrom.
    """
    if result.frequencies is None:
        result = optfreq(result, engine, method, solvent, cache)
    for _ in range(attempts):
        imaginary = np.flatnonzero(result.frequencies < 0)
        if len(imaginary) == 0 or result.modes is None:
            break
        step = sum(result.modes[i] / np.abs(result.modes[i]).max() for i in imaginary)
        displaced = result.molecule.with_coords(result.molecule.coords + amplitude * step)
        result = optfreq(displaced, engine, method, solvent, cache)
    return result


def microsolvate(
    molecule, number: int = 1, solvent_molecule="O", method=None, solvent=None, cache=True
) -> Result:
    """Surround a solute with explicit solvent molecules, one at a time.

    Each solvent molecule (default: water) is docked to the growing cluster;
    the final cluster is optimised to a minimum in the continuum ``solvent``
    (or the gas phase) and returned with its wavenumbers. The result is one
    low-lying cluster structure, found by a limited search.
    """
    cluster = optimize(molecule, "xtb", method, None, cache).molecule
    extra = optimize(solvent_molecule, "xtb", method, None, cache).molecule
    label = cluster.name or cluster.formula
    for count in range(1, number + 1):
        cluster = dock(cluster, extra, method, None, 32, cache).molecule.named(
            f"{label}·{count}{extra.formula}"
        )
    return to_minimum(
        optfreq(cluster, "xtb", method, solvent, cache), "xtb", method, solvent, cache=cache
    )
