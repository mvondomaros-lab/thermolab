"""Vibrational contributions: harmonic oscillator and its low-frequency repairs.

Wavenumbers are in 1/cm. All functions are vectorised over modes and return
values per molecule in SI units, so they can be summed or inspected mode by mode.
"""

from __future__ import annotations

import math

import numpy as np

from ..constants import C_CM, H, K_B
from .contributions import Contribution

GRIMME_INERTIA = 1e-44  # kg m^2, limiting "average molecular" moment of inertia B_av
DEFAULT_CUTOFF = 100.0  # 1/cm


def vibrational_temperature(wavenumber):
    """Theta_vib = h c nu / k_B in K."""
    return H * C_CM * np.asarray(wavenumber, dtype=float) / K_B


# ------------------------------------------------------------ harmonic oscillator


def oscillator_lnq(wavenumber, T):
    """ln q of a harmonic oscillator, energy zero at the potential minimum."""
    x = vibrational_temperature(wavenumber) / T
    return -x / 2 - np.log1p(-np.exp(-x))


def oscillator_energy(wavenumber, T):
    """Mean energy h nu (1/2 + 1/(e^x - 1)), zero-point energy included."""
    x = vibrational_temperature(wavenumber) / T
    return K_B * T * x * (0.5 + 1 / np.expm1(np.minimum(x, 700)))


def oscillator_entropy(wavenumber, T):
    """S = k_B [x / (e^x - 1) - ln(1 - e^-x)] with x = Theta_vib / T.

    Diverges logarithmically as the wavenumber goes to zero.
    """
    x = vibrational_temperature(wavenumber) / T
    return K_B * (x / np.expm1(np.minimum(x, 700)) - np.log1p(-np.exp(-x)))


def oscillator_heat_capacity(wavenumber, T):
    x = vibrational_temperature(wavenumber) / T
    return K_B * x**2 * np.exp(-x) / np.expm1(-x) ** 2


# --------------------------------------------------------------------- free rotor


def free_rotor_entropy(inertia, T, sigma: int = 1):
    """Entropy of a free one-dimensional rotor with moment of inertia I (kg m^2).

    q = sqrt(8 pi^3 I k_B T) / (sigma h),  S = k_B (ln q + 1/2).
    """
    q = np.sqrt(8 * math.pi**3 * np.asarray(inertia, dtype=float) * K_B * T) / (sigma * H)
    return K_B * (np.log(q) + 0.5)


def inertia_from_wavenumber(wavenumber):
    """Moment of inertia of the rotor whose quantum h^2 / (8 pi^2 I) equals h c nu."""
    return H / (8 * math.pi**2 * np.asarray(wavenumber, dtype=float) * C_CM)


# -------------------------------------------------------------------- quasi-RRHO


def grimme_weight(wavenumber, cutoff: float = DEFAULT_CUTOFF, alpha: float = 4.0):
    """Switching function w = 1 / (1 + (nu_0 / nu)^alpha): 1 = oscillator, 0 = rotor."""
    return 1 / (1 + (cutoff / np.asarray(wavenumber, dtype=float)) ** alpha)


def grimme_entropy(wavenumber, T, cutoff=DEFAULT_CUTOFF, alpha=4.0, average_inertia=GRIMME_INERTIA):
    """Grimme's interpolation between oscillator and free-rotor entropy (2012).

    Each mode is also read as a free rotor with I = h / (8 pi^2 c nu). To keep
    that moment finite for nu -> 0 it is capped: I' = I B_av / (I + B_av).
    """
    inertia = inertia_from_wavenumber(wavenumber)
    inertia = inertia * average_inertia / (inertia + average_inertia)
    w = grimme_weight(wavenumber, cutoff, alpha)
    return w * oscillator_entropy(wavenumber, T) + (1 - w) * free_rotor_entropy(inertia, T)


def truhlar_entropy(wavenumber, T, cutoff=DEFAULT_CUTOFF):
    """Truhlar's repair: evaluate the oscillator entropy at max(nu, nu_0)."""
    return oscillator_entropy(np.maximum(np.asarray(wavenumber, dtype=float), cutoff), T)


ENTROPY_MODELS = ("harmonic", "grimme", "truhlar")


def mode_entropies(wavenumbers, T, model="harmonic", cutoff=DEFAULT_CUTOFF, **options):
    """Entropy of each mode (J/K per molecule) in the chosen model."""
    if model == "harmonic":
        return oscillator_entropy(wavenumbers, T)
    if model == "grimme":
        return grimme_entropy(wavenumbers, T, cutoff, **options)
    if model == "truhlar":
        return truhlar_entropy(wavenumbers, T, cutoff)
    raise ValueError(f"unknown model {model!r}; choose from {ENTROPY_MODELS}")


def vibration(wavenumbers, T, model="harmonic", cutoff=DEFAULT_CUTOFF, **options) -> Contribution:
    """Sum over the given real modes.

    The energy is always harmonic (zero-point energy counted here, once). The
    quasi-RRHO models change the entropy only, which is where soft modes hurt.
    ``lnq`` is defined through A = -k_B T ln q = U - T S so that all models are
    treated alike.
    """
    nu = np.asarray(wavenumbers, dtype=float)
    if len(nu) == 0:
        return Contribution("vibration", 0.0, 0.0, 0.0, 0.0)
    if (nu <= 0).any():
        raise ValueError("vibration() needs real, positive wavenumbers")
    U = float(oscillator_energy(nu, T).sum())
    S = float(mode_entropies(nu, T, model, cutoff, **options).sum())
    Cv = float(oscillator_heat_capacity(nu, T).sum())
    zpe = float(0.5 * H * C_CM * nu.sum())
    return Contribution("vibration", -(U - T * S) / (K_B * T), U, S, Cv, zpe)
