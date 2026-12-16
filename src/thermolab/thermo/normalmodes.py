"""Harmonic analysis: from the Hessian to wavenumbers and normal modes."""

from __future__ import annotations

import math

import numpy as np

from ..constants import AMU, BOHR, C_CM, HARTREE


def external_motions(masses, coords) -> np.ndarray:
    """Orthonormal mass-weighted vectors of overall translation and rotation.

    Returns an array of shape (k, 3n) with k = 6 (nonlinear), 5 (linear) or 3 (atom).
    """
    masses = np.asarray(masses, dtype=float)
    coords = np.asarray(coords, dtype=float)
    n = len(masses)
    root = np.sqrt(masses)
    r = coords - masses @ coords / masses.sum()
    vectors = []
    for axis in np.eye(3):
        vectors.append((root[:, None] * axis).ravel())
        vectors.append((root[:, None] * np.cross(axis, r)).ravel())
    vectors = np.array(vectors)
    _, _, vt = np.linalg.svd(vectors, full_matrices=False)  # largest singular value first
    if n == 1:
        return vt[:3]
    # A linear molecule has one rotation less. Same criterion as Molecule.shape, so that a
    # bond angle of 179.99 degrees after an optimisation counts as linear in both places.
    gyration = (masses[:, None] * r).T @ r
    moments = np.linalg.eigvalsh(np.trace(gyration) * np.eye(3) - gyration)
    return vt[:5] if moments[0] < 1e-6 * moments[-1] else vt[:6]


def harmonic_analysis(hessian, masses, coords):
    """Wavenumbers and normal modes of the internal motions.

    Parameters
    ----------
    hessian : second derivatives of the energy in Hartree/Bohr^2, shape (3n, 3n).
    masses : atomic masses in u.
    coords : Cartesian coordinates (any length unit; used to remove rotations).

    Returns
    -------
    wavenumbers : 1/cm, ascending; imaginary modes as negative numbers.
    modes : Cartesian displacements of each mode, shape (modes, n, 3), normalised.
    reduced_masses : in u, as 1 / (sum of squared Cartesian displacements) of the
        mode normalised in mass-weighted coordinates (the convention of most programs).

    The mass-weighted Hessian is diagonalised in the subspace orthogonal to
    translations and rotations, which leaves exactly 3n - 6 (3n - 5) modes.
    """
    masses = np.asarray(masses, dtype=float)
    n = len(masses)
    hessian = np.asarray(hessian, dtype=float).reshape(3 * n, 3 * n)
    weights = np.repeat(1 / np.sqrt(masses), 3)
    weighted = hessian * np.outer(weights, weights)
    weighted = (weighted + weighted.T) / 2

    external = external_motions(masses, coords)
    # Basis of the internal subspace: null space of the external vectors.
    _, _, vt = np.linalg.svd(external, full_matrices=True)
    internal = vt[len(external) :]
    if len(internal) == 0:
        return np.array([]), np.zeros((0, n, 3)), np.array([])

    eigenvalues, eigenvectors = np.linalg.eigh(internal @ weighted @ internal.T)
    unit = HARTREE / (BOHR**2 * AMU)  # eigenvalue unit -> 1/s^2
    omega = np.sqrt(np.abs(eigenvalues) * unit)
    wavenumbers = np.sign(eigenvalues) * omega / (2 * math.pi * C_CM)

    cartesian = (eigenvectors.T @ internal) * weights  # mass-weighted -> Cartesian
    norms = np.linalg.norm(cartesian, axis=1)
    modes = (cartesian / norms[:, None]).reshape(-1, n, 3)
    return wavenumbers, modes, 1 / norms**2


__all__ = ["external_motions", "harmonic_analysis"]
