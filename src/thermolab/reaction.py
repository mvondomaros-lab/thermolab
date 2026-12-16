"""Reactions: differences of H, S, G and the equilibrium constant."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ._options import InvalidInput, InvalidValue
from .constants import K_B, R, ROOM_TEMPERATURE, STANDARD_CONCENTRATION, STANDARD_PRESSURE

LN10 = math.log(10)


def _exp(x: float) -> float:
    """exp(x), infinite instead of an error when the number is too large for Python."""
    return math.exp(x) if x < 709 else math.inf


def standard_state_shift(T: float = ROOM_TEMPERATURE, p: float = STANDARD_PRESSURE) -> float:
    """Free energy change in kJ/mol on compressing an ideal gas from p to 1 mol/L.

    N k_B T ln(c / (p / k_B T)); 7.96 kJ/mol at 298.15 K and 1 bar. Add it to
    the gas-phase G of every species whose reference state is 1 mol/L.
    """
    return R * T * math.log(STANDARD_CONCENTRATION * K_B * T / p) / 1e3


def factor_in_K(delta_g: float, T: float = ROOM_TEMPERATURE) -> float:
    """Factor by which K changes when Delta G shifts by ``delta_g`` kJ/mol."""
    return _exp(-delta_g * 1e3 / (R * T))


def decade(T: float = ROOM_TEMPERATURE) -> float:
    """Free energy in kJ/mol that changes K by a factor of 10 (5.7 at 298 K)."""
    return R * T * LN10 / 1e3


_EQUATION_FORM = (
    'Write it as "2 H2O -> H3O+ + OH-": the two sides separated by ->, the species '
    "by + with a space on both sides, a coefficient in front of a name."
)


def parse_equation(equation: str) -> dict[str, float]:
    """``"CO + H2O -> CO2 + H2"`` -> ``{"CO": -1, "H2O": -1, "CO2": 1, "H2": 1}``."""
    sides = re.split(r"\s*(?:->|=>|<=>|=|⇌|→)\s*", equation.strip())
    if len(sides) != 2:
        raise InvalidValue(f"cannot read the reaction {equation!r}. {_EQUATION_FORM}")
    coefficients: dict[str, float] = {}
    for sign, side in zip((-1, 1), sides):
        for term in re.split(r"\s+\+\s+", side.strip()):
            match = re.fullmatch(r"(\d+(?:\.\d+)?)?\s*(\S+)", term.strip())
            if not match or match.group(2) in ("-", "+", ">"):
                raise InvalidValue(
                    f"cannot read {term.strip()!r} in the reaction {equation!r}. {_EQUATION_FORM}"
                )
            name = match.group(2)
            coefficients[name] = coefficients.get(name, 0.0) + sign * float(match.group(1) or 1)
    return coefficients


@dataclass(frozen=True)
class Reaction:
    """A reaction and the thermodynamic functions of its species.

    Parameters
    ----------
    equation : e.g. ``"CO + H2O -> CO2 + H2"``; species names are free labels
        separated by `` + `` (so ``H3O+`` is a valid name).
    species : ``{name: Thermochemistry}`` (or anything with H, S, G in molar
        units and a temperature ``T``).
    shifts : optional ``{name: kJ/mol}`` added to G of a species, e.g. a
        solvation free energy or :func:`standard_state_shift`.
    """

    equation: str
    species: dict
    shifts: dict | None = None

    def __post_init__(self):
        if not isinstance(self.equation, str):
            raise InvalidInput(
                "tl.Reaction needs the equation first, as text in quotes, and then the dictionary "
                'of species: tl.Reaction("A -> B", {"A": a_thermo, "B": b_thermo}).'
            )
        self.coefficients  # noqa: B018 - reports wrong names and values where they are written

    @property
    def name(self) -> str:
        return self.equation

    @property
    def coefficients(self) -> dict[str, float]:
        coefficients = parse_equation(self.equation)
        missing = set(coefficients) - set(self.species)
        if missing:
            raise InvalidValue(
                f"The reaction {self.equation!r} uses the name(s) {', '.join(sorted(missing))}, "
                f"which the dictionary of species does not contain. Its names are: "
                f"{', '.join(map(str, self.species))}. Write the names in the equation "
                "exactly as in the dictionary."
            )
        for name in coefficients:
            value = self.species[name]
            if not all(hasattr(value, attribute) for attribute in ("H", "S", "G")):
                raise InvalidInput(
                    f"tl.Reaction needs a thermochemistry for {name!r}, with H, S and G; it got "
                    f"a value of type {type(value).__name__}. Pass tl.thermochemistry(...) of the "
                    "calculation result."
                )
        self._check_balance(coefficients)
        return coefficients

    def _check_balance(self, coefficients) -> None:
        """Every element and the charge must appear equally often on both sides."""
        molecules = {name: getattr(self.species[name], "molecule", None) for name in coefficients}
        if any(m is None for m in molecules.values()):
            return
        total: dict[str, float] = {}
        for name, nu in coefficients.items():
            for symbol in molecules[name].symbols:
                element = "H" if symbol in ("D", "T") else symbol
                total[element] = total.get(element, 0.0) + nu
            total["charge"] = total.get("charge", 0.0) + nu * molecules[name].charge
        wrong = [name for name, value in total.items() if abs(value) > 1e-9]
        if wrong:
            raise InvalidValue(
                f"The reaction {self.equation!r} is not balanced: {', '.join(wrong)} differs "
                "between the two sides. Check the coefficients, and that each name in the "
                "dictionary belongs to the right molecule."
            )

    @property
    def T(self) -> float:
        temperatures = {round(getattr(s, "T", ROOM_TEMPERATURE), 6) for s in self.species.values()}
        if len(temperatures) != 1:
            listed = ", ".join(
                f"{name} {getattr(s, 'T', ROOM_TEMPERATURE):g} K"
                for name, s in self.species.items()
            )
            raise InvalidValue(
                f"All species of a reaction must be evaluated at the same temperature ({listed}). "
                "Give every tl.thermochemistry the same T=."
            )
        return temperatures.pop()

    def _delta(self, attribute: str) -> float:
        return sum(
            nu * getattr(self.species[name], attribute) for name, nu in self.coefficients.items()
        )

    @property
    def dE(self) -> float:
        """Difference of electronic energies, kJ/mol."""
        return self._delta("E_el")

    @property
    def dH(self) -> float:
        return self._delta("H")

    @property
    def dS(self) -> float:
        """Reaction entropy in J/(mol K)."""
        return self._delta("S")

    @property
    def dG(self) -> float:
        shifts = self.shifts or {}
        extra = sum(nu * shifts.get(name, 0.0) for name, nu in self.coefficients.items())
        return self._delta("G") + extra

    @property
    def dn(self) -> float:
        """Change in the number of molecules."""
        return sum(self.coefficients.values())

    @property
    def lnK(self) -> float:
        return -self.dG * 1e3 / (R * self.T)

    @property
    def K(self) -> float:
        """Equilibrium constant for the reference states of the species' G."""
        return _exp(self.lnK)

    @property
    def pK(self) -> float:
        return -self.lnK / LN10

    def table(self, digits: int | None = 2):
        """Contributions of each kind of motion to the reaction quantities.

        Values are rounded to ``digits`` decimals; ``digits=None`` keeps them unrounded.
        """

        total = None
        for name, nu in self.coefficients.items():
            part = self.species[name].table(digits=None) * nu
            total = part if total is None else total.add(part, fill_value=0.0)
        total.index.name = self.equation
        order = [row for row in total.index if row != "total"] + ["total"]
        total = total.loc[order]
        return total if digits is None else total.round(digits)

    def __repr__(self) -> str:
        return (
            f"Reaction({self.equation}, T = {self.T:g} K: dH = {self.dH:.2f} kJ/mol, "
            f"dS = {self.dS:.2f} J/(mol K), dG = {self.dG:.2f} kJ/mol, K = {self.K:.3g})"
        )


__all__ = ["Reaction", "decade", "factor_in_K", "parse_equation", "standard_state_shift"]
