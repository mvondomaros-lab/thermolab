"""Density functional theory with PySCF: the same tasks as xtb, minutes instead of seconds."""

from __future__ import annotations

import contextlib
import io
import logging
import re

import numpy as np

from ..constants import ANGSTROM, BOHR
from ..molecule import Molecule
from ..thermo.normalmodes import harmonic_analysis
from .base import Result

DEFAULT_METHOD = "wb97x-d4/def2-svpd"
DIELECTRIC = {
    "water": 78.3553,
    "methanol": 32.613,
    "acetonitrile": 35.688,
    "dmso": 46.826,
    "toluene": 2.3741,
}
# Extra options for the geomeTRIC optimiser, e.g. tighter convergence thresholds
# (``convergence_grms`` etc.) for flat potential energy surfaces.
OPTIMIZER: dict = {}
# Size of the DFT integration grid (PySCF levels 0-9). Level 3 leaves noise of a few
# 10 1/cm in the softest modes of floppy clusters; level 5 removes it.
GRID = 3


def parse_method(method: str | None):
    """``"b3lyp-d4/def2-tzvp"`` -> (functional, dispersion or None, basis)."""
    functional, _, basis = (method or DEFAULT_METHOD).lower().partition("/")
    match = re.fullmatch(r"(.+?)-(d3bj|d3zero|d4)", functional)
    dispersion = match.group(2) if match else None
    return (match.group(1) if match else functional), dispersion, basis or "def2-svp"


def _mean_field(molecule: Molecule, method: str | None, solvent: str | None):
    from pyscf import dft, gto

    functional, dispersion, basis = parse_method(method)
    mol = gto.M(
        atom=[
            (s if s not in ("D", "T") else "H", tuple(xyz))
            for s, xyz in zip(molecule.symbols, molecule.coords)
        ],
        charge=molecule.charge,
        spin=molecule.multiplicity - 1,
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    mf = (dft.RKS(mol) if molecule.multiplicity == 1 else dft.UKS(mol)).density_fit()
    if solvent:
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = DIELECTRIC[solvent.lower()]
    mf.xc = functional
    if dispersion:
        mf.disp = dispersion
    mf.grids.level = GRID
    mf.conv_tol = 1e-9
    return mf


WAVEFUNCTION = ("hf", "mp2", "ccsd", "ccsd(t)")


def _wavefunction_energy(molecule: Molecule, method: str, basis: str) -> float:
    """Single-point energy with a wave-function method (closed shell, frozen core)."""
    from pyscf import cc, gto, mp, scf

    if molecule.multiplicity != 1:
        raise NotImplementedError("wave-function methods are set up for closed shells only")
    mol = gto.M(
        atom=[(s, tuple(xyz)) for s, xyz in zip(molecule.symbols, molecule.coords)],
        charge=molecule.charge,
        basis=basis,
        unit="Angstrom",
        verbose=0,
    )
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    energy = mf.kernel()
    if method == "mp2":
        energy += mp.MP2(mf, frozen=_core_orbitals(molecule)).kernel()[0]
    elif method in ("ccsd", "ccsd(t)"):
        solver = cc.CCSD(mf, frozen=_core_orbitals(molecule))
        solver.kernel()
        energy += solver.e_corr
        if method == "ccsd(t)":
            energy += solver.ccsd_t()
    return float(energy)


def _core_orbitals(molecule: Molecule) -> int:
    """Number of frozen core orbitals: 1s for Li-Ne, 1s2s2p for Na-Ar."""
    return int(sum(1 if 2 < z <= 10 else 5 if 10 < z <= 18 else 0 for z in molecule.numbers))


def run(
    molecule: Molecule,
    task: str = "optfreq",
    method: str | None = None,
    solvent: str | None = None,
    **_,
) -> Result:
    """Run PySCF. ``task``: ``energy``, ``opt``, ``freq`` or ``optfreq``.

    ``method`` reads ``functional[-dispersion]/basis``; ``solvent`` switches on C-PCM.
    The wave-function methods ``hf``, ``mp2``, ``ccsd`` and ``ccsd(t)`` are
    available for single-point energies in the gas phase.
    """
    functional, dispersion, basis = parse_method(method)
    if functional in WAVEFUNCTION:
        if task != "energy" or solvent:
            raise ValueError(f"{functional} is available for gas-phase single-point energies only")
        energy = _wavefunction_energy(molecule, functional, basis)
        return Result(molecule, energy, None, None, "PySCF", f"{functional}/{basis}")
    mf = _mean_field(molecule, method, solvent)
    final = molecule
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        if task in ("opt", "optfreq"):
            from pyscf.geomopt.geometric_solver import optimize

            logging.getLogger("geometric").setLevel(logging.CRITICAL)
            optimised = optimize(mf, maxsteps=200, **OPTIMIZER)
            final = molecule.with_coords(optimised.atom_coords() * BOHR / ANGSTROM)
            mf = _mean_field(final, method, solvent)
        energy = float(mf.kernel())
        if not mf.converged:
            raise RuntimeError("SCF did not converge")
        frequencies = modes = None
        if task in ("freq", "optfreq"):
            hessian = mf.Hessian().kernel()
            n = final.natoms
            hessian = np.asarray(hessian).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
            frequencies, modes, _ = harmonic_analysis(hessian, final.masses, final.coords)
    functional, dispersion, basis = parse_method(method)
    label = f"{functional}{'-' + dispersion if dispersion else ''}/{basis}"
    return Result(
        final, energy, frequencies, modes, "PySCF", label, f"C-PCM({solvent})" if solvent else None
    )
