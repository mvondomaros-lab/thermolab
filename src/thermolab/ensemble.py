"""Conformer ensembles: populations, conformational entropy, ensemble free energy.

A molecule with W conformers c has the partition function q = sum_c q_c, i.e.

    G = -N k_B T ln sum_c exp(-G_c / (N k_B T)).

Equivalently G = sum_c p_c G_c - T S_conf with S_conf = -N k_B sum_c p_c ln p_c.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import R, ROOM_TEMPERATURE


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
        object.__setattr__(self, "members", tuple(self.members))
        object.__setattr__(self, "free_energies", np.asarray(self.free_energies, dtype=float))
        if len(self.members) != len(self.free_energies):
            raise ValueError("one free energy per member is required")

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

    def table(self):
        import pandas as pd

        names = [getattr(m, "name", "") or str(i + 1) for i, m in enumerate(self.members)]
        return pd.DataFrame(
            {"dG / kJ/mol": self.relative, "p": self.populations},
            index=pd.Index(names, name="conformer"),
        )

    def __repr__(self) -> str:
        return (
            f"Ensemble({len(self)} conformers, T = {self.T:g} K: G = {self.G:.2f} kJ/mol, "
            f"G_min = {self.G_min:.2f} kJ/mol, S_conf = {self.S_conf:.2f} J/(mol K))"
        )
