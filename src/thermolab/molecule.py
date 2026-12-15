"""Molecular geometry: atoms, masses, moments of inertia and symmetry number."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ._options import InvalidInput, InvalidSmiles, InvalidValue
from .constants import AMU, ANGSTROM, BOHR, atomic_mass, atomic_number

# Rotational symmetry number of each point group (n is filled in below).
_SIGMA_FIXED = {
    "C1": 1, "Cs": 1, "Ci": 1, "Coov": 1, "Dooh": 2,
    "T": 12, "Td": 12, "Th": 12, "O": 24, "Oh": 24, "I": 60, "Ih": 60,
}  # fmt: skip


def symmetry_number_of(point_group: str) -> int:
    """Rotational symmetry number sigma of a point group label such as ``D6h``.

    sigma counts the proper rotations that map the molecule onto itself:
    n for C_n, C_nv, C_nh; 2n for D_n, D_nh, D_nd; n for S_2n.
    """
    if point_group in _SIGMA_FIXED:
        return _SIGMA_FIXED[point_group]
    match = re.fullmatch(r"([CDS])(\d+)[vhd]?", point_group)
    if not match:
        raise ValueError(f"unknown point group {point_group!r}")
    kind, n = match.group(1), int(match.group(2))
    return {"C": n, "D": 2 * n, "S": n // 2}[kind]


def symmetry_operations(labels, coords, tolerance: float = 0.05, improper: bool = False) -> int:
    """Number of rotations (or rotoreflections) that map a nonlinear molecule onto itself.

    An operation is fixed by the images of two atoms that are not in line with the
    centre. Every pair of equivalent atoms is tried: it defines an orthogonal matrix,
    and the operation counts if every atom lands on an atom of the same kind, within
    ``tolerance`` in Angstrom after a least-squares fit.
    """
    labels = np.asarray(labels)
    xyz = np.asarray(coords, dtype=float)
    xyz = xyz - xyz.mean(axis=0)
    radius = np.linalg.norm(xyz, axis=1)

    def equivalent(i):
        return np.flatnonzero((labels == labels[i]) & (abs(radius - radius[i]) < 2 * tolerance))

    outside = [i for i in range(len(xyz)) if radius[i] > 0.3]
    a = min(outside, key=lambda i: (len(equivalent(i)), -radius[i]))
    height = np.linalg.norm(np.cross(xyz, xyz[a] / radius[a]), axis=1)  # distance from the axis
    b = min(
        (i for i in outside if height[i] > max(0.3, 0.3 * height.max())),
        key=lambda i: (len(equivalent(i)), -height[i]),
    )
    sign = -1.0 if improper else 1.0

    def frame(u, v, handedness=1.0):
        first = u / np.linalg.norm(u)
        second = v - (v @ first) * first
        second = second / np.linalg.norm(second)
        return np.column_stack([first, second, handedness * np.cross(first, second)])

    start = frame(xyz[a], xyz[b])
    found = set()
    for i in equivalent(a):
        for j in equivalent(b):
            if (
                abs(np.linalg.norm(xyz[i] - xyz[j]) - np.linalg.norm(xyz[a] - xyz[b]))
                > 2 * tolerance
            ):
                continue
            if np.linalg.norm(np.cross(xyz[i], xyz[j])) < 1e-3:
                continue
            moved = xyz @ (frame(xyz[i], xyz[j], sign) @ start.T).T
            distance = np.linalg.norm(moved[:, None] - xyz[None], axis=2)
            distance[labels[:, None] != labels[None]] = np.inf
            images = distance.argmin(axis=1)
            if len(set(images)) < len(xyz) or distance.min(axis=1).max() > 0.5:
                continue
            u, _, vt = np.linalg.svd(xyz.T @ xyz[images])
            flip = np.diag([1.0, 1.0, sign * np.sign(np.linalg.det(u @ vt))])
            fitted = xyz @ (u @ flip @ vt)
            if np.linalg.norm(fitted - xyz[images], axis=1).max() < tolerance:
                found.add(tuple(images))
    return len(found)


def _smiles_text(smiles) -> str:
    if smiles is ...:
        raise InvalidInput(
            "from_smiles got ... (Ellipsis, the three dots of an unfinished exercise) "
            'instead of a SMILES string such as "O".'
        )
    if not isinstance(smiles, str):
        raise InvalidInput(
            f'from_smiles needs a SMILES string in quotes, such as "O" for water; '
            f"got a value of type {type(smiles).__name__}."
        )
    return smiles


def _invalid_smiles(smiles: str) -> str:
    """Error message for a SMILES string that RDKit cannot read."""
    text = f"{smiles!r} is not a valid SMILES string."
    if "_" in smiles:
        text += (
            " If it is the name of a variable, write it without quotes: "
            "tl.Molecule.from_smiles(my_smiles)."
        )
    elif "0" in smiles:
        text += " The digit 0 (zero) is not the element O."
    elif re.search(r"(Cl|Br|[CNOFIPSH])\d", smiles) and not re.search(r"(\d).*\1", smiles):
        text += (
            " A digit does not count atoms. Write every atom, with branches in parentheses: "
            '"C(Cl)(Cl)(Cl)Cl" is CCl4. Hydrogen atoms are left out.'
        )
    elif any(c.islower() for c in smiles):
        text += (
            " Lowercase letters stand for aromatic atoms in a ring (c1ccccc1 is benzene); "
            "write other atoms in capitals, as in C or O."
        )
    else:
        text += ' SMILES contain element symbols and bonds, no counts: CO₂ is "O=C=O".'
    return text + " See the box SMILES at the end of Part 0."


@dataclass(frozen=True)
class Molecule:
    """A molecular geometry.

    Parameters
    ----------
    symbols : element symbols; ``D`` and ``T`` denote hydrogen isotopes.
    coords : Cartesian coordinates in Angstrom, shape (n, 3).
    charge : total charge in units of e.
    multiplicity : spin multiplicity 2S + 1 (= electronic degeneracy g).
    masses : atomic masses in u; defaults to natural average masses.
    name : free label used in tables and plots.
    """

    symbols: tuple[str, ...]
    coords: np.ndarray
    charge: int = 0
    multiplicity: int = 1
    masses: np.ndarray | None = None
    name: str = ""
    sigma: int | None = field(default=None, repr=False)
    smiles: str | None = field(default=None, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "symbols", tuple(s.strip().capitalize() for s in self.symbols))
        coords = np.array(self.coords, dtype=float).reshape(-1, 3)
        if len(coords) != len(self.symbols):
            raise ValueError("number of symbols and coordinates differ")
        object.__setattr__(self, "coords", coords)
        if self.masses is None:
            masses = np.array([atomic_mass(s) for s in self.symbols])
        else:
            masses = np.array(self.masses, dtype=float)
        object.__setattr__(self, "masses", masses)

    # ---------------------------------------------------------------- creation

    @classmethod
    def from_xyz(cls, source: str | Path, **kwargs) -> Molecule:
        """Read an xyz file, or parse xyz text / a bare ``symbol x y z`` block."""
        text = str(source)
        if "\n" not in text and Path(text).exists():
            kwargs.setdefault("name", Path(text).stem)
            text = Path(text).read_text()
        lines = [line for line in text.strip().splitlines()]
        if lines and lines[0].strip().isdigit():
            n = int(lines[0])
            lines = lines[2 : 2 + n]
        symbols, coords = [], []
        for line in lines:
            parts = line.split()
            if len(parts) < 4:
                continue
            symbols.append(parts[0])
            coords.append([float(x) for x in parts[1:4]])
        return cls(tuple(symbols), np.array(coords), **kwargs)

    @classmethod
    def from_smiles(cls, smiles: str, name: str = "", seed: int = 1) -> Molecule:
        """Build a 3D starting geometry from a SMILES string (RDKit, ETKDG + MMFF).

        The result is a reasonable guess, not an optimised structure. Charge is
        taken from the SMILES, the multiplicity from the number of radical electrons.
        """
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
        smiles = _smiles_text(smiles)
        parsed = Chem.MolFromSmiles(smiles) if smiles.strip() else None
        if parsed is None:
            raise InvalidSmiles(_invalid_smiles(smiles))
        rd = Chem.AddHs(parsed)
        if rd.GetNumAtoms() == 1:
            coords = np.zeros((1, 3))
        else:
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            if AllChem.EmbedMolecule(rd, params) != 0:
                raise ValueError(f"could not embed {smiles!r} in 3D")
            if AllChem.MMFFHasAllMoleculeParams(rd):
                AllChem.MMFFOptimizeMolecule(rd, maxIters=500)
            coords = rd.GetConformer().GetPositions()
        radicals = sum(a.GetNumRadicalElectrons() for a in rd.GetAtoms())
        return cls(
            tuple(a.GetSymbol() for a in rd.GetAtoms()),
            coords,
            charge=Chem.GetFormalCharge(rd),
            multiplicity=radicals + 1,
            name=name or smiles,
            smiles=smiles,
        )

    # ------------------------------------------------------------ modification

    def with_coords(self, coords) -> Molecule:
        return replace(self, coords=np.array(coords, dtype=float))

    def with_masses(self, changes: dict[str | int, float], name: str | None = None) -> Molecule:
        """Copy with other masses (in u): ``with_masses({"H": 2.014102})``.

        An element symbol changes all atoms of this element, an atom number (counted
        from 0) changes a single atom, as in HDO: ``with_masses({1: 2.014102})``.
        ``name`` gives the copy a new name, for example ``name="D2O"``.
        """
        masses = self.masses.copy()
        for which, mass in changes.items():
            if isinstance(which, str):
                atoms = [i for i, symbol in enumerate(self.symbols) if symbol == which]
                if not atoms:
                    raise InvalidValue(
                        f"{self.name or self.formula} contains no {which!r}; its elements are "
                        f"{', '.join(dict.fromkeys(self.symbols))}."
                    )
                masses[atoms] = mass
            else:
                masses[which] = mass
        return replace(self, masses=masses, name=self.name if name is None else name)

    def with_sigma(self, sigma: int) -> Molecule:
        """Copy with a fixed rotational symmetry number instead of the detected one."""
        return replace(self, sigma=int(sigma))

    # --------------------------------------------------------------- properties

    @property
    def natoms(self) -> int:
        return len(self.symbols)

    @property
    def numbers(self) -> np.ndarray:
        return np.array([atomic_number(s) for s in self.symbols])

    @property
    def mass(self) -> float:
        """Total mass in u."""
        return float(self.masses.sum())

    @property
    def formula(self) -> str:
        counts: dict[str, int] = {}
        for s in self.symbols:
            counts[s] = counts.get(s, 0) + 1
        order = [s for s in ("C", "H") if s in counts] + sorted(set(counts) - {"C", "H"})
        text = "".join(s + (str(counts[s]) if counts[s] > 1 else "") for s in order)
        if self.charge:
            text += ("+" if self.charge > 0 else "-") * abs(self.charge)
        return text

    @property
    def center_of_mass(self) -> np.ndarray:
        return self.masses @ self.coords / self.masses.sum()

    def inertia_tensor(self) -> np.ndarray:
        """Inertia tensor about the centre of mass in kg m^2."""
        r = (self.coords - self.center_of_mass) * ANGSTROM
        m = self.masses * AMU
        return np.einsum("i,ij,ij->", m, r, r) * np.eye(3) - np.einsum("i,ij,ik->jk", m, r, r)

    def moments_of_inertia(self) -> np.ndarray:
        """Principal moments of inertia in kg m^2, ascending; tiny values clipped to 0."""
        moments = np.linalg.eigvalsh(self.inertia_tensor())
        moments[moments < 1e-6 * max(moments.max(), 1e-60)] = 0.0
        return moments

    @property
    def shape(self) -> str:
        """``atom``, ``linear`` or ``nonlinear``."""
        if self.natoms == 1:
            return "atom"
        return "linear" if self.moments_of_inertia()[0] == 0.0 else "nonlinear"

    def _kinds(self) -> list[str]:
        """Element symbols; isotopes break symmetry, so a substituted atom is a kind of its own."""
        labels = []
        for s, m in zip(self.symbols, self.masses):
            element = "H" if s in ("D", "T") else s
            substituted = abs(m - atomic_mass(element)) > 0.05
            labels.append(f"{element}{round(m)}" if substituted else element)
        return labels

    def point_group(self, tolerance: float = 0.05) -> str:
        """Point group label, detected with PySCF within ``tolerance`` (Angstrom).

        Optimised geometries are symmetric only to numerical accuracy, hence the
        generous default. PySCF sometimes misses an axis; a label that contradicts the
        counted rotations is tried again with other
        tolerances.
        """
        from pyscf.symm import geom

        labels = self._kinds()
        expected = self._rotations(tolerance)
        atoms = list(zip(labels, self.coords / (BOHR / ANGSTROM)))
        first = None
        old = geom.TOLERANCE
        try:
            for factor in (1, 2, 4, 8, 0.2):
                geom.TOLERANCE = factor * tolerance / (BOHR / ANGSTROM)
                label = geom.detect_symm(atoms)[0]
                first = first or label
                if expected is None or symmetry_number_of(label) == expected:
                    return label
            return first
        finally:
            geom.TOLERANCE = old

    def _rotations(self, tolerance: float = 0.05) -> int | None:
        """Counted proper rotations of a nonlinear molecule, None for atoms and linear molecules."""
        if self.shape != "nonlinear":
            return None
        return symmetry_operations(self._kinds(), self.coords, tolerance)

    @property
    def is_chiral(self) -> bool:
        """True if this geometry cannot be superimposed on its mirror image."""
        if self.natoms < 4:
            return False
        if self.shape != "nonlinear":
            return False
        return symmetry_operations(self._kinds(), self.coords, improper=True) == 0

    def named(self, name: str) -> Molecule:
        return replace(self, name=name)

    @property
    def symmetry_number(self) -> int:
        """Rotational symmetry number sigma: a fixed value, or the number of rotations that
        map the molecule onto itself."""
        if self.sigma is not None:
            return self.sigma
        if self.natoms == 1:
            return 1
        counted = self._rotations()
        return symmetry_number_of(self.point_group()) if counted is None else counted

    def distance(self, i: int, j: int) -> float:
        """Distance between atoms i and j (0-based) in Angstrom."""
        return float(np.linalg.norm(self.coords[i] - self.coords[j]))

    def angle(self, i: int, j: int, k: int) -> float:
        """Angle i-j-k in degrees."""
        a, b = self.coords[i] - self.coords[j], self.coords[k] - self.coords[j]
        return float(np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))

    # ------------------------------------------------------------------ output

    def to_xyz(self, comment: str = "") -> str:
        lines = [str(self.natoms), comment or self.name]
        symbols = ["H" if s in ("D", "T") else s for s in self.symbols]
        lines += [
            f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}" for s, (x, y, z) in zip(symbols, self.coords)
        ]
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict:
        return {
            "symbols": list(self.symbols),
            "coords": self.coords.tolist(),
            "charge": self.charge,
            "multiplicity": self.multiplicity,
            "masses": self.masses.tolist(),
            "name": self.name,
            "sigma": self.sigma,
            "smiles": self.smiles,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Molecule:
        return cls(
            tuple(data["symbols"]),
            np.array(data["coords"]),
            charge=data.get("charge", 0),
            multiplicity=data.get("multiplicity", 1),
            masses=data.get("masses"),
            name=data.get("name", ""),
            sigma=data.get("sigma"),
            smiles=data.get("smiles"),
        )

    def __repr__(self) -> str:
        label = f"{self.name!r}, " if self.name else ""
        return f"Molecule({label}{self.formula}, {self.natoms} atoms)"
