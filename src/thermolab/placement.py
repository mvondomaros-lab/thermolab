"""Place a water molecule next to an ion by hand: a distance and two angles.

    pair = tl.place(ion, water, distance=2.6, direction=0, turn=0)

Both molecules keep their shapes; only the water molecule moves. The ion has a
central atom X with hydrogen atoms bonded to it, such as H3O+ or OH-; the
water molecule has the atoms O, H, H in this order.

distance
    X...O in Angstrom, from the central atom of the ion to the oxygen atom of water.
direction
    Where the oxygen atom of water sits, seen from X, in degrees. 0 points along
    the first X-H bond of the ion, 180 straight away from it. The angle turns in
    a plane that contains this bond. For H3O+ the plane also contains the
    threefold axis, and directions near 110 point to the lone pair of H3O+;
    for OH- every plane through the bond is equivalent.
turn
    How the water molecule is turned about its oxygen atom, in degrees. 0: both
    hydrogen atoms point away from the ion, the oxygen atom faces it. 180 (or
    -180): both hydrogen atoms point towards the ion. At about 128 or -128
    (180 minus half the H-O-H angle) one O-H bond points straight at X.
    Positive angles turn the molecule the same way as positive directions.

The water molecule lies in the plane of ``direction``.
"""

from __future__ import annotations

import itertools
import shutil

import numpy as np

from . import cache as stored_results
from ._options import InvalidInput
from .constants import HARTREE_KJ_PER_MOL
from .molecule import Molecule

HYDROGEN = ("H", "D", "T")
OVERLAP = 1.0  # Angstrom: closer atoms of the two molecules count as overlapping


class PlacementError(InvalidInput):
    """A placement that cannot be calculated; the message says what to change."""


def _unit(vector) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _perpendicular(u) -> np.ndarray:
    """A fixed unit vector perpendicular to u."""
    trial = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    return _unit(trial - (trial @ u) * u)


def ion_frame(ion: Molecule):
    """Central atom X, the bond direction u (X to its first hydrogen atom) and the axis v.

    ``direction`` turns from u towards v. v points away from the hydrogen atoms
    of the ion (to the lone pair of H3O+), made perpendicular to u.
    """
    heavy = [i for i, s in enumerate(ion.symbols) if s not in HYDROGEN]
    if not heavy:
        raise InvalidInput("tl.place needs an ion with an atom other than hydrogen, such as H3O+.")
    centre = ion.coords[heavy[0]]
    hydrogens = [
        i
        for i, s in enumerate(ion.symbols)
        if s in HYDROGEN and np.linalg.norm(ion.coords[i] - centre) < 1.3
    ]
    if not hydrogens:
        raise InvalidInput("tl.place needs an ion with a hydrogen atom on its central atom.")
    u = _unit(ion.coords[hydrogens[0]] - centre)
    away = -sum(_unit(ion.coords[i] - centre) for i in hydrogens)
    v = away - (away @ u) * u
    v = _unit(v) if np.linalg.norm(v) > 1e-3 else _perpendicular(u)
    return centre, u, v


def _water_frame(water: Molecule):
    """Oxygen position, bisector (O towards the H atoms) and the in-plane perpendicular."""
    if list(water.symbols) != ["O", "H", "H"]:
        raise InvalidInput("tl.place needs a water molecule with the atoms O, H, H in this order.")
    oxygen, h1, h2 = water.coords
    bisector = _unit(_unit(h1 - oxygen) + _unit(h2 - oxygen))
    across = h1 - h2
    return oxygen, bisector, _unit(across - (across @ bisector) * bisector)


def _molecule(source, what: str) -> Molecule:
    molecule = getattr(source, "molecule", source)
    if not isinstance(molecule, Molecule):
        raise InvalidInput(f"tl.place needs {what} as a tl.Molecule or a calculation result.")
    return molecule


def place(ion, water, distance: float = 3.0, direction: float = 0.0, turn: float = 0.0) -> Molecule:
    """The ion and one water molecule as one structure; the atoms of the ion come first.

    distance : X...O in Angstrom, from the central atom of the ion to the oxygen atom of water.
    direction : degrees; 0 along the first X-H bond of the ion, 180 opposite to it.
    turn : degrees; 0 the oxygen atom of water faces the ion, 180 both hydrogen atoms do,
        about 128 one O-H bond points at the ion.

    ``help(tl.placement)`` gives the exact definitions.
    """
    ion, water = _molecule(ion, "the ion"), _molecule(water, "a water molecule")
    if not distance > 0:
        raise InvalidInput(f"distance must be a positive number of Angstrom, got {distance}.")
    centre, u, v = ion_frame(ion)
    theta, tau = np.radians(direction), np.radians(turn)
    outward = np.cos(theta) * u + np.sin(theta) * v  # from X to the oxygen atom of water
    sideways = -np.sin(theta) * u + np.cos(theta) * v  # in the plane, towards larger directions
    bisector = np.cos(tau) * outward + np.sin(tau) * sideways
    across = -np.sin(tau) * outward + np.cos(tau) * sideways
    oxygen, old_bisector, old_across = _water_frame(water)
    old = np.column_stack([old_bisector, old_across, np.cross(old_bisector, old_across)])
    new = np.column_stack([bisector, across, np.cross(bisector, across)])
    moved = (water.coords - oxygen) @ old @ new.T + centre + distance * outward
    return Molecule(
        ion.symbols + water.symbols,
        np.vstack([ion.coords, moved]),
        charge=ion.charge + water.charge,
        multiplicity=ion.multiplicity,
        name=f"{ion.name or ion.formula}·H2O",
    )


def closest_contact(pair: Molecule, first: int) -> float:
    """Shortest distance (Angstrom) between one of the first ``first`` atoms and one of the rest."""
    a, b = pair.coords[:first], pair.coords[first:]
    return float(np.linalg.norm(a[:, None] - b[None], axis=2).min())


def _energy(molecule, method, solvent, use_cache=True) -> float:
    from .calc import singlepoint

    return singlepoint(molecule, "xtb", method, solvent, use_cache).energy


def interaction(
    ion, water, distance=3.0, direction=0.0, turn=0.0, solvent="water", method=None, cache=True
):
    """Place the water molecule (see :func:`place`) and return (structure, energy in kJ/mol).

    The interaction energy is E(pair) - E(ion) - E(water), each a GFN2-xTB single
    point in ``solvent`` (None: gas phase) with the shapes of the molecules as given.
    A placement in which atoms overlap, or a failed calculation, raises a
    :class:`PlacementError` with a short message.
    """
    from .engines.base import EngineError

    pair = place(ion, water, distance, direction, turn)
    ion, water = _molecule(ion, "the ion"), _molecule(water, "a water molecule")
    contact = closest_contact(pair, ion.natoms)
    if contact < OVERLAP:
        raise PlacementError(
            f"Two atoms overlap ({contact:.2f} Å apart). Move the water molecule further away "
            "or turn it."
        )
    try:
        apart = _energy(ion, method, solvent, cache) + _energy(water, method, solvent, cache)
        together = _energy(pair, method, solvent, cache)
    except EngineError:
        raise PlacementError(
            "The calculation did not converge for this placement. Try a neighbouring position."
        ) from None
    return pair, (together - apart) * HARTREE_KJ_PER_MOL


def _superimpose(shape, target) -> np.ndarray:
    """Coordinates ``shape`` moved rigidly onto ``target`` (least squares, no reflection)."""
    p, q = shape - shape.mean(axis=0), target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    return p @ (u @ flip @ vt) + target.mean(axis=0)


def _rigid_relax(pair: Molecule, first: int, method, solvent) -> Molecule:
    """Optimise the pair with xtb, all distances within each molecule held, then restore the shapes."""
    from .engines import xtb
    from .engines.base import run_program

    lines = ["$constrain", " force constant=5.0"]
    for group in (range(first), range(first, pair.natoms)):
        lines += [f" distance: {i + 1}, {j + 1}, auto" for i, j in itertools.combinations(group, 2)]
    lines.append("$end")
    command = [
        xtb.find_program("xtb"), "mol.xyz", "--opt", "tight", "--input", "hold.inp",
        *xtb._flags(pair, xtb._method(method), solvent),
    ]  # fmt: skip
    _, workdir = run_program(
        command, {"mol.xyz": pair.to_xyz(), "hold.inp": "\n".join(lines) + "\n"}
    )
    try:
        _, _, coords = next(xtb._read_xyz_frames((workdir / "xtbopt.xyz").read_text()))
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    rigid = pair.coords.copy()
    rigid[:first] = _superimpose(pair.coords[:first], coords[:first])
    rigid[first:] = _superimpose(pair.coords[first:], coords[first:])
    return pair.with_coords(rigid)


STARTS = [(2.8, direction, turn) for direction in (0, 90, 180, 270) for turn in (0, 120)]


def rigid_optimum(ion, water, solvent="water", method=None, cache=True):
    """Lowest interaction energy of the two molecules with their shapes held fixed.

    The water molecule may move in all six ways (three shifts, three turns),
    also out of the plane that :func:`place` uses. Eight placements around the
    ion are optimised with xtb, the distances within each molecule held fixed;
    the lowest result is returned as (structure, interaction energy in kJ/mol).
    """
    from .engines.base import EngineError

    ion, water = _molecule(ion, "the ion"), _molecule(water, "a water molecule")
    store = stored_results
    name = store.key(ion, "rigid optimum", store.key(water), method, solvent, STARTS)
    stored = store.fetch(name) if cache else None
    if stored is None:
        best = None
        for start in STARTS:
            try:
                pair = _rigid_relax(place(ion, water, *start), ion.natoms, method, solvent)
                if closest_contact(pair, ion.natoms) < OVERLAP:
                    continue
                energy = _energy(pair, method, solvent, cache)
            except EngineError:  # this start failed; the others may still succeed
                continue
            if best is None or energy < best[1]:
                best = (pair, energy)
        if best is None:
            raise PlacementError("None of the starting positions led to a result.")
        stored = {"coords": best[0].coords.tolist(), "energy": best[1]}
        if cache:
            store.store(name, stored)
    pair = place(ion, water).with_coords(stored["coords"])
    apart = _energy(ion, method, solvent, cache) + _energy(water, method, solvent, cache)
    return pair, (stored["energy"] - apart) * HARTREE_KJ_PER_MOL


def show(pair: Molecule, ion_atoms: int, width: int = 480, height: int = 400):
    """3D view of a pair from :func:`place`, always seen from the same side.

    The plane of ``direction`` is the screen: direction 0 points to the right,
    larger directions turn anticlockwise. The oxygen atom of the ion is blue.
    Dashed lines are hydrogen bonds.
    """
    import py3Dmol

    from .viz import STYLE, hydrogen_bonds

    ion = Molecule(pair.symbols[:ion_atoms], pair.coords[:ion_atoms], charge=0)
    centre, u, v = ion_frame(ion)
    turned = pair.with_coords((pair.coords - centre) @ np.column_stack([u, v, np.cross(u, v)]))
    viewer = py3Dmol.view(width=width, height=height)
    viewer.addModel(turned.to_xyz(), "xyz")
    viewer.setStyle(STYLE)
    heavy = [i for i, s in enumerate(ion.symbols) if s not in HYDROGEN]
    viewer.setStyle(
        {"index": heavy}, {"stick": {"radius": 0.13}, "sphere": {"scale": 0.32, "color": "#4477AA"}}
    )
    for hydrogen, acceptor in hydrogen_bonds(turned):
        ends = [dict(zip("xyz", map(float, turned.coords[i]))) for i in (hydrogen, acceptor)]
        viewer.addCylinder(
            {"start": ends[0], "end": ends[1], "radius": 0.05, "color": "gray", "dashed": True}
        )
    viewer.zoomTo({"index": list(range(ion_atoms))})
    viewer.zoom(1.1)  # room for the water molecule at 4 Å
    viewer.show()


class DockingGame:
    """Sliders that place one water molecule next to an ion, with the interaction energy.

    ``ions`` and ``water`` are optimised molecules. The lowest energy found for each ion
    is remembered, and :meth:`score` compares it with :func:`rigid_optimum`.
    """

    DISTANCES = (2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 3.0, 3.5, 4.0)
    TOLERANCE = 5.0  # kJ/mol: the coarse steps of the sliders come closer than this

    def __init__(self, ions, water, solvent="water"):
        self.ions = {_molecule(ion, "the ion").name: ion for ion in ions}
        self.water, self.solvent = water, solvent
        self.lowest = {}

    def play(self):
        from .viz import sliders

        names = list(self.ions)

        @sliders(
            ion=names,
            distance=list(self.DISTANCES),
            direction=list(range(0, 360, 30)),
            turn=list(range(-180, 181, 30)),
        )
        def step(ion=names[0], distance=3.5, direction=180, turn=90):
            self._step(ion, distance, direction, turn)

    def _step(self, ion, distance, direction, turn):
        try:
            pair, energy = interaction(
                self.ions[ion], self.water, distance, direction, turn, solvent=self.solvent
            )
        except PlacementError as problem:
            print(problem)
            return
        if ion not in self.lowest or energy < self.lowest[ion][0]:
            self.lowest[ion] = (energy, distance, direction, turn)
        best, *where = self.lowest[ion]
        print(f"{ion} with H2O: {energy:6.1f} kJ/mol")
        print(f"lowest so far: {best:6.1f} kJ/mol at {where[0]} Å, direction {where[1]}°, turn {where[2]}°")  # fmt: skip
        show(pair, _molecule(self.ions[ion], "the ion").natoms)

    def score(self):
        """Compare the lowest energies found with the best possible ones; the best attempt counts."""
        from .estimates import record_best

        for name, ion in self.ions.items():
            found = self.lowest.get(name)
            if found is None or found[0] > 0:
                print(
                    f"{name}: no position with a negative energy yet. Select {name} above and try."
                )
                continue
            target = rigid_optimum(ion, self.water, solvent=self.solvent)[1]
            points = record_best(
                f"docking by hand: {name} with one water",
                found[0],
                target,
                "kJ/mol",
                self.TOLERANCE,
            )
            print(f"{name}: you found {found[0]:.1f} kJ/mol, the program {target:.1f} kJ/mol: {points} of 3 points")  # fmt: skip
