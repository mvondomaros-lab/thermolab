"""Translation, rotation and electronic contributions of an ideal gas molecule.

Every function returns a :class:`Contribution` holding ``ln q`` together with the
internal energy U, entropy S and heat capacity C_V per molecule (SI units).
Energies count from the minimum of the potential energy surface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .._numbers import NotANumber
from ..constants import AMU, H, K_B, STANDARD_PRESSURE


@dataclass(frozen=True)
class Contribution(NotANumber):
    """One factor of the molecular partition function and what follows from it.

    Attributes
    ----------
    name : label of the degree of freedom.
    lnq : logarithm of the partition function factor (energy zero: see ``U``).
    U : mean energy per molecule in J, including any zero-point energy.
    S : entropy per molecule in J/K.
    Cv : heat capacity per molecule in J/K.
    zpe : zero-point energy contained in ``U``, in J.
    """

    name: str
    lnq: float
    U: float
    S: float
    Cv: float
    zpe: float = 0.0

    _number_hint = (
        "use one of its values, per molecule: .S (entropy in J/K), .U (energy in J) or "
        ".lnq. For example hindered.S * N_A is the entropy in J/(mol K)."
    )


def translation(mass: float, T: float, p: float = STANDARD_PRESSURE) -> Contribution:
    """Particle in a box of volume V = k_B T / p (one molecule of an ideal gas).

    q = V / Lambda^3 with the thermal wavelength Lambda = h / sqrt(2 pi m k_B T).
    The entropy is the Sackur-Tetrode result and already contains the
    indistinguishability term: S = k_B (ln q + 5/2).

    Parameters: ``mass`` in u, ``T`` in K, ``p`` in Pa.
    """
    wavelength = H / math.sqrt(2 * math.pi * mass * AMU * K_B * T)
    lnq = math.log(K_B * T / p / wavelength**3)
    return Contribution("translation", lnq, 1.5 * K_B * T, K_B * (lnq + 2.5), 1.5 * K_B)


def rotation(moments, sigma: int, T: float) -> Contribution:
    """Classical rigid rotor (high-temperature limit, T >> Theta_rot).

    linear:     q = 8 pi^2 I k_B T / (sigma h^2)
    nonlinear:  q = sqrt(pi) / sigma * prod_a sqrt(8 pi^2 I_a k_B T / h^2)

    ``moments`` are the principal moments of inertia in kg m^2; a vanishing
    moment marks a linear molecule, three vanishing moments an atom.
    """
    moments = np.asarray(moments, dtype=float)
    nonzero = moments[moments > 0]
    if len(nonzero) == 0:
        return Contribution("rotation", 0.0, 0.0, 0.0, 0.0)
    factors = 8 * math.pi**2 * nonzero * K_B * T / H**2
    if len(nonzero) == 2:  # linear: two equal moments, two rotational degrees of freedom
        lnq = math.log(factors[-1] / sigma)
        dof = 2
    else:
        lnq = math.log(math.sqrt(math.pi) / sigma) + 0.5 * np.log(factors).sum()
        dof = 3
    return Contribution(
        "rotation", float(lnq), dof / 2 * K_B * T, K_B * (lnq + dof / 2), dof / 2 * K_B
    )


def electronic(degeneracy: int = 1) -> Contribution:
    """Electronic ground state of degeneracy g; excited states are out of reach.

    q = g, so S = k_B ln g and no thermal energy.
    """
    lnq = math.log(degeneracy)
    return Contribution("electronic", lnq, 0.0, K_B * lnq, 0.0)


def rotational_temperatures(moments) -> np.ndarray:
    """Characteristic rotational temperatures Theta_rot = h^2 / (8 pi^2 I k_B) in K."""
    moments = np.asarray(moments, dtype=float)
    return H**2 / (8 * math.pi**2 * moments[moments > 0] * K_B)
