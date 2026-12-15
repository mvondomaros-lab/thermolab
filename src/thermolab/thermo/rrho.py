"""Assemble the molecular contributions into U, H, S and G of an ideal gas."""

from __future__ import annotations

import numbers
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..constants import C_CM, H, HARTREE, K_B, KJ_PER_MOL, N_A, ROOM_TEMPERATURE, STANDARD_PRESSURE
from .._options import InvalidInput, InvalidValue, checked, suggestion
from ..molecule import Molecule
from . import vibration as vib_models
from .contributions import Contribution, electronic, rotation, translation


# Row names of Thermochemistry.table() that differ from the contribution names.
ROW_NAMES = {"electronic": "electronic degeneracy"}

# Warnings point at the first line outside ThermoLab: the line of the notebook.
PACKAGE = str(Path(__file__).resolve().parents[1])


class ThermoWarning(UserWarning):
    """Something in the input limits how far the result can be trusted."""


_formatwarning = warnings.formatwarning


def _one_line(message, category, filename, lineno, line=None):
    """ThermoLab warnings as one sentence, without the path and the line of code."""
    if isinstance(category, type) and issubclass(category, ThermoWarning):
        return f"Warning: {message}\n"
    return _formatwarning(message, category, filename, lineno, line)


warnings.formatwarning = _one_line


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
        name = {row: c for c, row in ROW_NAMES.items()}.get(name, name)
        for c in self.contributions:
            if c.name == name:
                return c
        names = ", ".join(dict.fromkeys(repr(c.name) for c in self.contributions))
        raise KeyError(f"no contribution {name!r}; the contributions are {names}")

    def __sub__(self, other):
        """``a - b``: the table of differences, subtracted unrounded, then rounded to 2 decimals."""
        if not isinstance(other, Thermochemistry):
            return NotImplemented
        mine, theirs = self.table(digits=None), other.table(digits=None)
        rows = list(dict.fromkeys([*mine.index, *theirs.index]))
        rows.remove("total")
        rows.append("total")
        frame = mine.reindex(rows, fill_value=0.0) - theirs.reindex(rows, fill_value=0.0)
        frame.index.name = f"{self.name} − {other.name}"
        return frame.round(2)

    # ---- tables -------------------------------------------------------------

    def table(self, digits: int | None = 2):
        """Contributions to H, -TS and G in kJ/mol and to S in J/(mol K).

        The zero-point energy has a row of its own; the row of a motion holds only its
        thermal energy. Values are rounded to ``digits`` decimals; ``digits=None`` keeps
        them unrounded.
        """
        import pandas as pd

        rows = {
            "electronic energy": (self.E_el, 0.0, 0.0),
            "zero-point energy": (self.ZPE, 0.0, 0.0),
        }
        for c in self.contributions:
            row = ROW_NAMES.get(c.name, c.name)
            previous = rows.get(row, (0.0, 0.0, 0.0))
            rows[row] = (
                previous[0] + (c.U - c.zpe) / KJ_PER_MOL,
                previous[1] + c.S * N_A,
                previous[2] - self.T * c.S / KJ_PER_MOL,
            )
        rows["pV"] = (self.pV, 0.0, 0.0)
        frame = pd.DataFrame.from_dict(rows, orient="index", columns=["H", "S", "-TS"])
        frame["G"] = frame["H"] + frame["-TS"]
        frame.loc["total"] = frame.sum()
        frame.columns = ["H / kJ/mol", "S / J/(mol K)", "-TS / kJ/mol", "G / kJ/mol"]
        frame.index.name = self.molecule.name or self.molecule.formula
        return frame if digits is None else frame.round(digits)

    def mode_table(self, digits: int | None = 2):
        """One row per vibrational mode (molar units), rounded to ``digits`` decimals."""
        import pandas as pd

        nu = self.wavenumbers
        harmonic = vib_models.oscillator_entropy(nu, self.T) * N_A
        used = vib_models.mode_entropies(nu, self.T, self.model, self.cutoff) * N_A
        frame = pd.DataFrame(
            {
                "wavenumber / 1/cm": nu,
                "Theta_vib / K": vib_models.vibrational_temperature(nu),
                "ZPE / kJ/mol": 0.5 * H * C_CM * nu / KJ_PER_MOL,
                "S harmonic / J/(mol K)": harmonic,
                f"S {self.model} / J/(mol K)": used,
                "-TS / kJ/mol": -self.T * used / 1e3,
            }
        )
        return frame if digits is None else frame.round(digits)

    def __repr__(self) -> str:
        label = self.molecule.name or self.molecule.formula
        return (
            f"Thermochemistry({label}, T = {self.T:g} K, p = {self.p / 1e5:g} bar, {self.model}: "
            f"H = {self.H:.2f}, S = {self.S:.2f} J/(mol K), G = {self.G:.2f} kJ/mol)"
        )


@checked("tl.thermochemistry", example="sigma=1")
def thermochemistry(
    source=None,
    *,
    T: float = ROOM_TEMPERATURE,
    p: float = STANDARD_PRESSURE,
    sigma: int | None = None,
    vib: str = "harmonic",
    cutoff: float = vib_models.DEFAULT_CUTOFF,
    scale: float = 1.0,
    replace: dict[int, Contribution] | None = None,
    alpha: float = 4.0,
    molecule: Molecule | None = None,
    frequencies=None,
    energy: float | None = None,
) -> Thermochemistry:
    """Thermochemistry of an ideal gas: U, H, S and G of one mole of molecules.

    The model: ideal gas, rigid rotor, harmonic oscillator, electronic ground state.
    The first value is the result of a calculation with frequencies; all
    further options are written with their name and have a default::

        water_thermo = tl.thermochemistry(water_result)
        water_hot = tl.thermochemistry(water_result, T=500)

    Options
    -------
    T : temperature in K (298.15).
    p : pressure in Pa (1e5, that is 1 bar).
    sigma : rotational symmetry number (default: from the point group).
    vib : entropy model of the vibrations, "harmonic" (default), "grimme" or "truhlar".
    cutoff : wavenumber nu_0 in 1/cm of the models "grimme" and "truhlar" (100).
    scale : factor for all wavenumbers (1.0).
    replace : {mode index: contribution} replaces single modes (index counted
        from 0) by another model, for example a hindered rotor.
    alpha : exponent of the switching function of the model "grimme" (4).
    molecule, frequencies, energy : the three pieces of a calculation result,
        given separately instead of a result: wavenumbers in 1/cm (imaginary
        modes negative), electronic energy in Hartree (default 0).

    The result has .U, .H, .G (kJ/mol), .S (J/(mol K)), .table() and .mode_table().
    """
    if source is ...:
        raise InvalidInput(
            "tl.thermochemistry got ... (Ellipsis, the three dots of an unfinished "
            "exercise) instead of a calculation result."
        )
    _check_options(T, p, vib, energy, replace)
    if isinstance(source, Molecule) and frequencies is not None:
        source, molecule = None, source if molecule is None else molecule
    if source is not None:
        _check_source(source)
        if source.frequencies is None and frequencies is None and source.molecule.natoms > 1:
            raise InvalidInput(_no_frequencies(source))
        molecule = source.molecule if molecule is None else molecule
        frequencies = source.frequencies if frequencies is None else frequencies
        energy = source.energy if energy is None else energy
    if molecule is None:
        raise InvalidInput(
            "tl.thermochemistry needs a calculation result, for example "
            "tl.thermochemistry(water_result) with water_result = tl.optfreq(water)."
        )
    label = molecule.name or molecule.formula
    energy = 0.0 if energy is None else energy
    nu_all = np.array([] if frequencies is None else frequencies, dtype=float) * scale
    replace = dict(replace or {})
    notes = []

    expected = {"atom": 0, "linear": 3 * molecule.natoms - 5}.get(
        molecule.shape, 3 * molecule.natoms - 6
    )
    if len(nu_all) != expected:
        rule = {"atom": "an atom", "linear": "3n - 5 for a linear molecule"}.get(
            molecule.shape, "3n - 6 for a nonlinear molecule"
        )
        raise InvalidInput(
            f"{label} ({molecule.natoms} atoms) has {expected} vibrational modes ({rule}), "
            f"but {len(nu_all)} wavenumbers were given. The wavenumbers must belong to "
            "this molecule: use the result of its own frequency calculation."
        )
    outside = [index for index in replace if not 0 <= index < expected]
    if outside:
        raise InvalidInput(
            f"replace= names mode {outside[0]}, but {label} has the modes 0 to {expected - 1}."
        )

    keep = np.ones(len(nu_all), dtype=bool)
    keep[list(replace)] = False
    imaginary = nu_all[keep & (nu_all <= 0)]
    nu = nu_all[keep & (nu_all > 0)]

    if len(imaginary):
        listed = ", ".join(f"{abs(x):.0f}i" for x in imaginary)
        notes.append(
            f"{len(imaginary)} imaginary mode(s) ({listed} 1/cm) left out of the vibrational sum: "
            "the structure is not a minimum."
        )
        warnings.warn(f"{label}: {notes[-1]}", ThermoWarning, skip_file_prefixes=(PACKAGE,))
    soft = nu[nu < cutoff]
    if len(soft) and vib == "harmonic":
        listed = ", ".join(f"{x:.0f}" for x in soft[:4]) + (", ..." if len(soft) > 4 else "")
        notes.append(
            f"{len(soft)} mode(s) below {cutoff:g} 1/cm ({listed}) treated as harmonic "
            "oscillators; their entropy is very sensitive to the wavenumber."
        )

    sigma = molecule.symmetry_number if sigma is None else sigma
    parts = [
        translation(molecule.mass, T, p),
        rotation(molecule.moments_of_inertia(), sigma, T),
        vib_models.vibration(nu, T, vib, cutoff, alpha=alpha),
        *replace.values(),
        electronic(molecule.multiplicity),
    ]
    return Thermochemistry(
        molecule, T, p, energy * HARTREE, tuple(parts), nu, imaginary, vib, cutoff, tuple(notes)
    )


def _check_options(T, p, vib, energy, replace) -> None:
    """Short errors for options of the wrong kind, before any calculation."""
    for name, value, unit, example in (("T", T, "K", "T=500.0"), ("p", p, "Pa", "p=101325.0")):
        if not isinstance(value, numbers.Real) or isinstance(value, bool):
            raise InvalidInput(
                f"{name}= needs a number in {unit}, such as {example}; got {value!r}."
            )
        if value <= 0:
            raise InvalidValue(f"{name}= must be positive (in {unit}); got {value!r}.")
    if vib not in vib_models.ENTROPY_MODELS:
        models = ", ".join(f'"{m}"' for m in vib_models.ENTROPY_MODELS)
        close = suggestion(vib, vib_models.ENTROPY_MODELS) if isinstance(vib, str) else None
        hint = f' Did you mean "{close}"?' if close else ""
        raise InvalidValue(
            f"vib= names the vibrational model: one of {models}, written in quotes; "
            f"got {vib!r}.{hint}"
        )
    if energy is not None and (not isinstance(energy, numbers.Real) or isinstance(energy, bool)):
        raise InvalidInput(
            "energy= needs a number, the electronic energy in Hartree, such as "
            f"water_dft.energy; got a value of type {type(energy).__name__}."
        )
    if replace is not None:
        if not isinstance(replace, dict):
            raise InvalidInput(
                "replace= needs a dictionary {mode index: contribution} in curly braces, "
                "such as replace={0: ethane_rotor}; "
                f"got a value of type {type(replace).__name__}."
            )
        for index, value in replace.items():
            if not isinstance(index, numbers.Integral) or not isinstance(value, Contribution):
                raise InvalidInput(
                    "replace= pairs the number of a mode (an integer) with a contribution "
                    "such as thermo.hindered_rotor(...); "
                    f"got {{{index!r}: {type(value).__name__}}}."
                )


def _no_frequencies(source) -> str:
    label = source.molecule.name or source.molecule.formula
    level = getattr(source, "level", "") or "this calculation"
    return (
        f"The result for {label} ({level}) has no frequencies, so its thermochemistry "
        "cannot be evaluated. A structure (from tl.dock, tl.optimize or tl.conformers) "
        "needs tl.optfreq first: pass the result of tl.optfreq. A single-point energy "
        "enters as energy= of the thermochemistry of a frequency calculation: "
        "tl.thermochemistry(water_dft, energy=water_cc.energy)."
    )


def _check_source(source) -> None:
    """Readable errors for the usual wrong first values of tl.thermochemistry."""
    if isinstance(source, Molecule):
        raise InvalidInput(
            "tl.thermochemistry needs the result of a calculation with frequencies, not a "
            "tl.Molecule. Run tl.optfreq on the molecule first and pass its result: "
            "co2_result = tl.optfreq(co2), then tl.thermochemistry(co2_result)."
        )
    if isinstance(source, str):
        raise InvalidInput(
            f"tl.thermochemistry needs a calculation result, not the text {source!r}. "
            f"Run tl.optfreq first: result = tl.optfreq({source!r}), then "
            "tl.thermochemistry(result)."
        )
    if isinstance(source, Thermochemistry):
        raise InvalidInput(
            f"tl.thermochemistry got a thermochemistry result ({source.name}); it needs "
            "the calculation result from tl.optfreq, the value that was passed to "
            "tl.thermochemistry the first time."
        )
    if not all(hasattr(source, name) for name in ("molecule", "frequencies", "energy")):
        raise InvalidInput(
            "tl.thermochemistry needs the result of a calculation with frequencies "
            f"(from tl.optfreq), not a value of type {type(source).__name__}."
        )
