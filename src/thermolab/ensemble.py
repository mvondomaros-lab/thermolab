"""Conformer ensembles: populations, conformational entropy, ensemble free energy.

A molecule with W conformers c has the partition function q = sum_c q_c, i.e.

    G = -N k_B T ln sum_c exp(-G_c / (N k_B T)).

Equivalently G = sum_c p_c G_c - T S_conf with S_conf = -N k_B sum_c p_c ln p_c.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._options import InvalidInput
from .constants import R, ROOM_TEMPERATURE

_PATTERN = (
    "The pattern is tl.Ensemble([member_1, member_2], [G_1, G_2], T, degeneracies=[1, 2]); "
    "a name that already holds a list is written without extra brackets: "
    "tl.Ensemble(members, free_energies, T)."
)


def populations(free_energies, T: float = ROOM_TEMPERATURE, degeneracies=None) -> np.ndarray:
    """Probabilities p_c from free energies in kJ/mol (any common zero).

    ``degeneracies`` counts symmetry-equivalent copies of a conformer that the
    list contains only once (e.g. 2 for the two gauche forms of butane).
    """
    g = np.asarray(free_energies, dtype=float)
    weights = np.ones_like(g) if degeneracies is None else np.asarray(degeneracies, dtype=float)
    boltzmann = weights * np.exp(-(g - g.min()) * 1e3 / (R * T))
    return boltzmann / boltzmann.sum()


def conformational_entropy(probabilities) -> float:
    """S_conf = -N k_B sum_c p_c ln p_c in J/(mol K)."""
    p = np.asarray(probabilities, dtype=float)
    p = p[p > 0]
    return float(-R * (p * np.log(p)).sum())


def ensemble_free_energy(free_energies, T: float = ROOM_TEMPERATURE, degeneracies=None) -> float:
    """G of the ensemble in kJ/mol: -N k_B T ln sum_c g_c exp(-G_c / (N k_B T))."""
    g = np.asarray(free_energies, dtype=float)
    weights = np.ones_like(g) if degeneracies is None else np.asarray(degeneracies, dtype=float)
    total = (weights * np.exp(-(g - g.min()) * 1e3 / (R * T))).sum()
    return float(g.min() - R * T * np.log(total) / 1e3)


@dataclass(frozen=True)
class Ensemble:
    """Conformers with their free energies (kJ/mol) at temperature T.

    ``members`` can hold anything that describes a conformer (molecules,
    calculation results, labels); only ``free_energies`` enter the statistics.
    """

    members: tuple
    free_energies: np.ndarray
    T: float = ROOM_TEMPERATURE
    degeneracies: np.ndarray | None = None

    def __post_init__(self):
        if self.members is ... or self.free_energies is ... or self.degeneracies is ...:
            raise InvalidInput(
                "tl.Ensemble got ... (Ellipsis, the three dots of an unfinished exercise) "
                f"instead of a list. {_PATTERN}"
            )
        if isinstance(self.members, (str, bytes)) or not hasattr(self.members, "__len__"):
            raise InvalidInput(f"tl.Ensemble needs a list of members first. {_PATTERN}")
        object.__setattr__(self, "members", tuple(self.members))
        try:
            energies = np.asarray(self.free_energies, dtype=float)
        except (TypeError, ValueError):
            raise InvalidInput(
                "tl.Ensemble needs the free energies as a list of numbers in kJ/mol "
                f"(for example thermo.G of each member). {_PATTERN}"
            ) from None
        if energies.ndim != 1 or len(energies) != len(self.members):
            raise InvalidInput(
                f"tl.Ensemble got {len(self.members)} member(s) and free energies of shape "
                f"{energies.shape}; it needs one free energy per member, each list in one pair "
                f"of square brackets. {_PATTERN}"
            )
        object.__setattr__(self, "free_energies", energies)
        if self.degeneracies is not None:
            counts = np.asarray(self.degeneracies)
            if counts.ndim != 1 or len(counts) != len(self.members):
                raise InvalidInput(
                    f"tl.Ensemble got {len(self.members)} member(s) and degeneracies "
                    f"{self.degeneracies}; it needs one count per member. {_PATTERN}"
                )

    def __len__(self) -> int:
        return len(self.members)

    @property
    def lowest(self):
        """The member with the lowest free energy."""
        return self.members[int(np.argmin(self.free_energies))]

    @property
    def relative(self) -> np.ndarray:
        """Free energies relative to the lowest conformer, kJ/mol."""
        return self.free_energies - self.free_energies.min()

    @property
    def populations(self) -> np.ndarray:
        return populations(self.free_energies, self.T, self.degeneracies)

    @property
    def S_conf(self) -> float:
        """Conformational entropy in J/(mol K).

        With degeneracies, equivalent copies count as separate conformers.
        """
        p = self.populations
        if self.degeneracies is not None:
            g = np.asarray(self.degeneracies, dtype=float)
            return float(-R * (p * np.log(p / g)).sum())
        return conformational_entropy(p)

    @property
    def G(self) -> float:
        """Free energy of the ensemble in kJ/mol."""
        return ensemble_free_energy(self.free_energies, self.T, self.degeneracies)

    @property
    def G_average(self) -> float:
        """Plain average sum_c p_c G_c in kJ/mol; lacks the term -T S_conf."""
        return float(self.populations @ self.free_energies)

    @property
    def G_min(self) -> float:
        return float(self.free_energies.min())

    def at(self, T: float, free_energies=None) -> Ensemble:
        """Same ensemble at another temperature (optionally with new G_c)."""
        g = self.free_energies if free_energies is None else free_energies
        return Ensemble(self.members, g, T, self.degeneracies)

    def table(self, digits: int | None = 2):
        """One row per conformer: point group, symmetry number, how often it is
        counted (2 for a conformer with a distinct mirror image), free energy
        relative to the lowest conformer, and population.

        Point group and symmetry number appear when the members carry molecules,
        the count when the ensemble has degeneracies. Values are rounded to
        ``digits`` decimals; ``digits=None`` keeps them unrounded.
        """
        import pandas as pd

        names = [getattr(m, "name", "") or str(i + 1) for i, m in enumerate(self.members)]
        columns = {}
        molecules = [getattr(m, "molecule", m) for m in self.members]
        if all(hasattr(m, "point_group") for m in molecules):
            columns["point group"] = [m.point_group() for m in molecules]
            columns["σ"] = [m.symmetry_number for m in molecules]
        if self.degeneracies is not None:
            columns["counted"] = np.asarray(self.degeneracies, dtype=int)
        columns["dG / kJ/mol"] = self.relative
        columns["p"] = self.populations
        frame = pd.DataFrame(columns, index=pd.Index(names, name="conformer"))
        return frame if digits is None else frame.round(digits)

    def __repr__(self) -> str:
        return (
            f"Ensemble({len(self)} conformers, T = {self.T:g} K: G = {self.G:.2f} kJ/mol, "
            f"G_min = {self.G_min:.2f} kJ/mol, S_conf = {self.S_conf:.2f} J/(mol K))"
        )
