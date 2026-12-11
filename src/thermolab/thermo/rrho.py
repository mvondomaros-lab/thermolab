"""Assemble the molecular contributions into U, H, S and G of an ideal gas."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from ..constants import C_CM, H, HARTREE, K_B, KJ_PER_MOL, N_A, ROOM_TEMPERATURE, STANDARD_PRESSURE
from ..molecule import Molecule
from . import vibration as vib_models
from .contributions import Contribution, electronic, rotation, translation


class ThermoWarning(UserWarning):
    """Something in the input limits how far the result can be trusted."""


@dataclass(frozen=True)
class Thermochemistry:
    """Thermodynamic functions of N = N_A molecules of an ideal gas at T and p.

    ``U``, ``H``, ``G`` (kJ/mol) include the electronic energy; ``S`` is in
    J/(mol K). The per-molecule building blocks are in ``contributions``.
    """

    molecule: Molecule
    T: float
    p: float
    energy: float  # electronic energy, J per molecule
    contributions: tuple[Contribution, ...]
    wavenumbers: np.ndarray  # real modes entering the vibrational sum, 1/cm
    imaginary: np.ndarray  # modes left out, 1/cm (negative)
    model: str = "harmonic"
    cutoff: float = vib_models.DEFAULT_CUTOFF
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def name(self) -> str:
        return self.molecule.name or self.molecule.formula

    # ---- molar totals -------------------------------------------------------

    @property
    def E_el(self) -> float:
        """Electronic energy in kJ/mol."""
        return self.energy / KJ_PER_MOL

    @property
    def ZPE(self) -> float:
        """Zero-point energy in kJ/mol (already contained in U, H and G)."""
        return sum(c.zpe for c in self.contributions) / KJ_PER_MOL

    @property
    def U_thermal(self) -> float:
        """U - E_el in kJ/mol: zero-point plus thermal energy of all motions."""
        return sum(c.U for c in self.contributions) / KJ_PER_MOL

    @property
    def pV(self) -> float:
        """p V = N k_B T in kJ/mol, a property of the gas as a whole."""
        return K_B * self.T / KJ_PER_MOL

    @property
    def U(self) -> float:
        return self.E_el + self.U_thermal

    @property
    def H(self) -> float:
        return self.U + self.pV

    @property
    def S(self) -> float:
        """Entropy in J/(mol K)."""
        return sum(c.S for c in self.contributions) * N_A

    @property
    def TS(self) -> float:
        """T S in kJ/mol."""
        return self.T * self.S / 1e3

    @property
    def G(self) -> float:
        return self.H - self.TS

    @property
    def G_thermal(self) -> float:
        """G - E_el in kJ/mol: everything the frequency calculation adds."""
        return self.G - self.E_el

    @property
    def Cv(self) -> float:
        """Heat capacity at constant volume in J/(mol K)."""
        return sum(c.Cv for c in self.contributions) * N_A

    @property
    def Cp(self) -> float:
        return self.Cv + K_B * N_A

    def __getitem__(self, name: str) -> Contribution:
        for c in self.contributions:
            if c.name == name:
                return c
        raise KeyError(name)

    # ---- tables -------------------------------------------------------------

    def table(self):
        """Contributions to U, -TS and G in kJ/mol and to S in J/(mol K)."""
        import pandas as pd

        rows = {"electronic energy": (self.E_el, 0.0, 0.0)}
        for c in self.contributions:
            previous = rows.get(c.name, (0.0, 0.0, 0.0))
            rows[c.name] = (
                previous[0] + c.U / KJ_PER_MOL,
                previous[1] + c.S * N_A,
                previous[2] - self.T * c.S / KJ_PER_MOL,
            )
        rows["pV"] = (self.pV, 0.0, 0.0)
        frame = pd.DataFrame.from_dict(rows, orient="index", columns=["H", "S", "-TS"])
        frame["G"] = frame["H"] + frame["-TS"]
        frame.loc["total"] = frame.sum()
        frame.columns = ["H / kJ/mol", "S / J/(mol K)", "-TS / kJ/mol", "G / kJ/mol"]
        frame.index.name = self.molecule.name or self.molecule.formula
        return frame

    def modes(self):
        """Per-mode view of the vibrational sum (molar units)."""
        import pandas as pd

        nu = self.wavenumbers
        harmonic = vib_models.oscillator_entropy(nu, self.T) * N_A
        used = vib_models.mode_entropies(nu, self.T, self.model, self.cutoff) * N_A
        return pd.DataFrame(
            {
                "wavenumber / 1/cm": nu,
                "Theta_vib / K": vib_models.vibrational_temperature(nu),
                "ZPE / kJ/mol": 0.5 * H * C_CM * nu / KJ_PER_MOL,
                "S harmonic / J/(mol K)": harmonic,
                f"S {self.model} / J/(mol K)": used,
                "-TS / kJ/mol": -self.T * used / 1e3,
            }
        )

    def __repr__(self) -> str:
        label = self.molecule.name or self.molecule.formula
        return (
            f"Thermochemistry({label}, T = {self.T:g} K, p = {self.p / 1e5:g} bar, {self.model}: "
            f"H = {self.H:.2f}, S = {self.S:.2f} J/(mol K), G = {self.G:.2f} kJ/mol)"
        )


def thermochemistry(
    source=None,
    *,
    molecule: Molecule | None = None,
    frequencies=None,
    energy: float | None = None,
    T: float = ROOM_TEMPERATURE,
    p: float = STANDARD_PRESSURE,
    vib: str = "harmonic",
    cutoff: float = vib_models.DEFAULT_CUTOFF,
    sigma: int | None = None,
    scale: float = 1.0,
    replace: dict[int, Contribution] | None = None,
    **options,
) -> Thermochemistry:
    """Ideal gas, rigid rotor, harmonic oscillator, and the usual repairs.

    Parameters
    ----------
    source : a calculation result (anything with ``molecule``, ``frequencies``
        and ``energy``); alternatively give the three pieces as keywords.
    frequencies : wavenumbers in 1/cm; imaginary modes as negative numbers.
    energy : electronic energy in Hartree (default 0: thermal part only).
    T, p : temperature in K and pressure in Pa.
    vib : entropy model for the vibrations, ``harmonic``, ``grimme`` or ``truhlar``.
    cutoff : wavenumber nu_0 of the quasi-RRHO models in 1/cm.
    sigma : rotational symmetry number; default from the point group.
    scale : factor applied to all wavenumbers.
    replace : ``{mode index: Contribution}`` swaps single modes (0-based index
        into ``frequencies``) for another model, e.g. a hindered rotor.
    """
    if source is not None:
        molecule = source.molecule if molecule is None else molecule
        frequencies = source.frequencies if frequencies is None else frequencies
        energy = source.energy if energy is None else energy
    if molecule is None:
        raise ValueError("a molecule is required")
    energy = 0.0 if energy is None else energy
    nu_all = np.array([] if frequencies is None else frequencies, dtype=float) * scale
    replace = dict(replace or {})
    notes = []

    keep = np.ones(len(nu_all), dtype=bool)
    keep[list(replace)] = False
    imaginary = nu_all[keep & (nu_all <= 0)]
    nu = nu_all[keep & (nu_all > 0)]

    expected = {"atom": 0, "linear": 3 * molecule.natoms - 5}.get(
        molecule.shape, 3 * molecule.natoms - 6
    )
    if len(nu_all) != expected:
        notes.append(
            f"{len(nu_all)} modes given, {expected} expected for a {molecule.shape} molecule."
        )
    if len(imaginary):
        listed = ", ".join(f"{abs(x):.0f}i" for x in imaginary)
        notes.append(
            f"{len(imaginary)} imaginary mode(s) ({listed} 1/cm) left out of the vibrational sum: "
            "the structure is not a minimum."
        )
    soft = nu[nu < cutoff]
    if len(soft) and vib == "harmonic":
        notes.append(
            f"{len(soft)} mode(s) below {cutoff:g} 1/cm treated as harmonic oscillators; "
            "their entropy is very sensitive to the wavenumber."
        )
    for note in notes:
        warnings.warn(note, ThermoWarning, stacklevel=2)

    sigma = molecule.symmetry_number if sigma is None else sigma
    parts = [
        translation(molecule.mass, T, p),
        rotation(molecule.moments_of_inertia(), sigma, T),
        vib_models.vibration(nu, T, vib, cutoff, **options),
        *replace.values(),
        electronic(molecule.multiplicity),
    ]
    return Thermochemistry(
        molecule, T, p, energy * HARTREE, tuple(parts), nu, imaginary, vib, cutoff, tuple(notes)
    )
