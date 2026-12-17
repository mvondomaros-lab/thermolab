"""The Born model as a game: choose the radii of two ions and watch a pKa.

``born(radius)`` is the solvation free energy of a charge at the centre of a sphere
in water. :class:`IonSizeGame` uses it for the two ions of the reaction
HA + H2O -> A- + H3O+; everything else in the thermodynamic cycle is measured.
"""

from __future__ import annotations

import math

import numpy as np

from ._options import InvalidInput
from .constants import ANGSTROM, N_A
from .molecule import Molecule
from .reaction import decade

WATER_PERMITTIVITY = 78.3553
WATER_CONCENTRATION = 55.3  # mol/L


def born(radius: float, charge: int = 1, eps_r: float = WATER_PERMITTIVITY) -> float:
    """Solvation free energy (kJ/mol) of ``charge`` in a sphere of ``radius`` (Angstrom)."""
    from scipy.constants import e, epsilon_0

    if not radius > 0:
        raise InvalidInput(f"The radius must be a positive number of Angstrom, got {radius}.")
    energy = (charge * e) ** 2 / (8 * math.pi * epsilon_0 * radius * ANGSTROM)
    return -energy * (1 - 1 / eps_r) * N_A / 1000


class IonSizeGame:
    """Two sliders for the radii of acetate and H3O+; the goal is the measured pKa.

    ``anion`` and ``cation`` are molecules or results, used for the 3D view only.
    Pairs of radii that give the pKa are remembered, and :meth:`score` draws them.
    """

    GAS = 767.0  # kJ/mol, measured free energy of the reaction in the gas phase
    NEUTRAL = -28.0 - 26.4  # kJ/mol, measured solvation of acetic acid and of water
    ANION, CATION = -324.7, -461.5  # kJ/mol, measured solvation of acetate and of H3O+
    TARGET = 4.76
    WITHIN = 0.5  # pKa units that count as a hit
    APART = 0.1  # Angstrom: hits closer than this in the cation count as one
    LANDMARKS = {"sulfuric acid": -3.0, "acetic acid": 4.76, "ammonium": 9.25, "ethanol": 16.0}
    ANION_RADII, CATION_RADII = (1.6, 2.6, 0.02), (1.2, 2.0, 0.02)

    def __init__(self, anion, cation):
        self.anion = getattr(anion, "molecule", anion)
        self.cation = getattr(cation, "molecule", cation)
        self.hits: list[tuple[float, float, float]] = []  # anion radius, cation radius, pKa

    @classmethod
    def pKa(cls, anion_radius: float, cation_radius: float) -> float:
        dG = cls.GAS - cls.NEUTRAL + born(anion_radius) + born(cation_radius)
        return dG / decade() - math.log10(WATER_CONCENTRATION)

    def play(self):
        from .viz import sliders

        @sliders(acetate=self.ANION_RADII, hydronium=self.CATION_RADII)
        def step(acetate=2.4, hydronium=1.8):
            self._step(acetate, hydronium)

    def _step(self, anion_radius, cation_radius):
        pKa = self.pKa(anion_radius, cation_radius)
        hit = abs(pKa - self.TARGET) <= self.WITHIN
        if hit and all(abs(cation_radius - old[1]) > self.APART - 1e-6 for old in self.hits):
            self.hits.append((anion_radius, cation_radius, pKa))
        verdict = "hit!" if hit else "too strong" if pKa < self.TARGET else "too weak"
        print(f"radii: acetate {anion_radius:.2f} Å, H3O+ {cation_radius:.2f} Å")
        print(f"calculated pKa = {pKa:.1f}, measured {self.TARGET}: {verdict}")
        print(f"different pairs found: {len(self.hits)}")
        self._scale(pKa, hit)
        self._spheres(anion_radius, cation_radius)

    def _scale(self, pKa, hit):
        """The pKa on a line, between known acids."""
        import matplotlib.pyplot as plt

        low, high = -30, 45
        fig, ax = plt.subplots(figsize=(6.4, 1.35), layout="constrained")
        ax.axvspan(self.TARGET - self.WITHIN, self.TARGET + self.WITHIN, color="#228833", alpha=0.3)
        for k, (name, value) in enumerate(self.LANDMARKS.items()):
            ax.plot([value, value], [0, 0.35], color="0.4", lw=1)
            side = ("right", "right", "left", "left")[k]
            ax.text(value, (0.45, 0.8, 0.45, 0.8)[k], name, ha=side, va="bottom", fontsize=9, color="0.3")  # fmt: skip
        shown = min(max(pKa, low + 1), high - 1)
        ax.plot(shown, 0.12, "v", ms=13, color="#228833" if hit else "#EE6677", clip_on=False)
        ax.set_xlim(low, high)
        ax.set_ylim(0, 1.25)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_xlabel(r"p$K_\mathrm{a}$ of acetic acid with your radii")

    def _spheres(self, anion_radius, cation_radius, width: int = 560, height: int = 320):
        """Both ions, each inside a transparent sphere of the chosen radius, at the same scale."""
        import py3Dmol

        from .viz import STYLE, _facing

        viewer = py3Dmol.view(width=width, height=height)
        for molecule, radius, x in (
            (self.anion, anion_radius, -2.8),
            (self.cation, cation_radius, 2.8),
        ):
            coords = np.asarray(molecule.coords, dtype=float) @ _facing(molecule)
            heavy = [i for i, s in enumerate(molecule.symbols) if s != "H"]
            coords = coords - coords[heavy].mean(axis=0) + [x, 0.0, 0.0]
            placed = Molecule(molecule.symbols, coords, charge=molecule.charge)
            viewer.addModel(placed.to_xyz(), "xyz")
            viewer.addSphere(
                {
                    "center": {"x": x, "y": 0.0, "z": 0.0},
                    "radius": float(radius),
                    "color": "#66CCEE",
                    "opacity": 0.45,
                }
            )
        viewer.setStyle(STYLE)
        viewer.zoomTo(
            {"model": [0, 1]}
        )  # the atoms only, so that the scale does not depend on the radii
        viewer.zoom(1.5)
        viewer.show()

    def score(self):
        """Draw the pairs that were found among all pairs that give the pKa."""
        from .estimates import record_best

        if not self.hits:
            print(f"No pair within {self.WITHIN} of {self.TARGET} yet. Go back to the sliders.")
            return
        found = min(len(self.hits), 2)
        points = record_best("pairs of ion radii that give the pKa", found, 2, "pairs", 0.5)
        for anion_radius, cation_radius, pKa in self.hits:
            print(
                f"acetate {anion_radius:.2f} Å, H3O+ {cation_radius:.2f} Å: pKa {pKa:.1f}, "
                f"solvation {born(anion_radius):.0f} and {born(cation_radius):.0f} kJ/mol"
            )
        print(f"measured solvation: {self.ANION:.0f} and {self.CATION:.0f} kJ/mol")
        more = "" if found == 2 else "; find a second pair with a different H3O+ for the third"
        print(f"{points} of 3 points{more}")
        self._map()

    def _map(self):
        import matplotlib.pyplot as plt

        x = np.linspace(*self.CATION_RADII[:2], 120)
        y = np.linspace(*self.ANION_RADII[:2], 120)
        pKa = np.array([[self.pKa(a, c) for c in x] for a in y])
        fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
        levels = [self.TARGET - self.WITHIN, self.TARGET + self.WITHIN]
        ax.contourf(x, y, pKa, levels=levels, colors=["#228833"], alpha=0.3)
        lines = ax.contour(x, y, pKa, levels=[-20, -10, 0, 10, 20, 30], colors="0.6", linewidths=0.8)  # fmt: skip
        ax.clabel(lines, fmt=lambda value: f"p$K_a$ = {value:.0f}", fontsize=8)
        ax.plot([h[1] for h in self.hits], [h[0] for h in self.hits], "o", color="#228833", label="your pairs")  # fmt: skip
        scale = born(1.0)  # kJ/mol at 1 Å; the radius is inversely proportional to the energy
        ax.plot(scale / self.CATION, scale / self.ANION, "*", ms=14, color="#EE6677", label="measured solvation of both ions")  # fmt: skip
        ax.set_xlabel("radius of H$_3$O$^+$ / Å")
        ax.set_ylabel("radius of acetate / Å")
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(loc="outside upper left", frameon=False, ncols=2)
