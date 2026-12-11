"""One-dimensional internal rotation: free and hindered rotor.

The hindered rotor moves in V(phi) = V_0 (1 - cos n phi) / 2. Its levels follow
from diagonalising H = -hbar^2 / (2 I) d^2/dphi^2 + V(phi) in plane waves
exp(i m phi); the partition function is the direct sum over those levels.
"""

from __future__ import annotations

import math

import numpy as np

from ..constants import C_CM, H, HBAR, K_B
from .contributions import Contribution


def rotor_levels(barrier: float, inertia: float, fold: int = 3, size: int = 100) -> np.ndarray:
    """Energy levels (J, counted from the potential minimum) of the hindered rotor.

    Parameters
    ----------
    barrier : barrier height V_0 in J per molecule.
    inertia : reduced moment of inertia I_r in kg m^2.
    fold : number n of equivalent minima per full turn.
    size : plane waves m = -size ... size.
    """
    m = np.arange(-size, size + 1)
    hamiltonian = np.diag(HBAR**2 * m**2 / (2 * inertia) + barrier / 2)
    coupling = np.full(len(m) - fold, -barrier / 4)
    hamiltonian += np.diag(coupling, fold) + np.diag(coupling, -fold)
    return np.linalg.eigvalsh(hamiltonian)


def levels_contribution(levels, T: float, sigma: int = 1, name: str = "levels") -> Contribution:
    """Thermodynamics of an explicit level scheme by direct summation.

    ``sigma`` divides the partition function when the levels still contain
    states that differ only by exchanging identical nuclei.
    """
    levels = np.asarray(levels, dtype=float)
    ground = levels.min()
    x = (levels - ground) / (K_B * T)
    boltzmann = np.exp(-x)
    q = boltzmann.sum()
    mean = (x * boltzmann).sum() / q
    variance = (x**2 * boltzmann).sum() / q - mean**2
    lnq = math.log(q / sigma) - ground / (K_B * T)
    U = ground + K_B * T * mean
    S = K_B * (math.log(q / sigma) + mean)
    return Contribution(name, float(lnq), float(U), float(S), float(K_B * variance), float(ground))


def hindered_rotor(barrier, inertia, T, fold: int = 3, sigma: int | None = None, size: int = 100):
    """Hindered rotor contribution; ``sigma`` defaults to ``fold`` (e.g. 3 for methyl)."""
    levels = rotor_levels(barrier, inertia, fold, size)
    return levels_contribution(levels, T, fold if sigma is None else sigma, "hindered rotor")


def free_rotor(inertia, T, sigma: int = 1) -> Contribution:
    """Classical free rotor: q = sqrt(8 pi^3 I k_B T) / (sigma h), U = k_B T / 2."""
    lnq = math.log(math.sqrt(8 * math.pi**3 * inertia * K_B * T) / (sigma * H))
    return Contribution("free rotor", lnq, 0.5 * K_B * T, K_B * (lnq + 0.5), 0.5 * K_B)


def torsion_wavenumber(barrier: float, inertia: float, fold: int = 3) -> float:
    """Harmonic wavenumber (1/cm) at the bottom of the well: k = n^2 V_0 / 2."""
    omega = fold * math.sqrt(barrier / (2 * inertia))
    return omega / (2 * math.pi * C_CM)


def barrier_from_wavenumber(wavenumber: float, inertia: float, fold: int = 3) -> float:
    """Barrier V_0 (J) that reproduces a harmonic torsion wavenumber (1/cm)."""
    omega = 2 * math.pi * C_CM * wavenumber
    return 2 * inertia * (omega / fold) ** 2


def rotor_temperature(inertia: float) -> float:
    """Theta_r = hbar^2 / (2 I_r k_B) in K."""
    return HBAR**2 / (2 * inertia * K_B)
