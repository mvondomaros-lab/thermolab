"""ThermoLab: molecular thermochemistry for a Jupyter workshop.

From a structure and its vibrational wavenumbers to U, H, S and G of an ideal
gas, with exchangeable models for each contribution.
"""

from . import budget, cache, cavity, constants, placement, reference, rotor, thermo, viz
from .calc import (
    conformers,
    dock,
    frequencies,
    microsolvate,
    optfreq,
    optimize,
    refine,
    scan,
    singlepoint,
    to_minimum,
)
from .engines.base import EngineError, Result
from .exercises import hint, install_todo_note, solution
from .io import example, read
from .estimates import estimate, estimates
from .ensemble import Ensemble, conformational_entropy, ensemble_free_energy, populations
from .molecule import Molecule, symmetry_number_of
from .placement import place
from .reaction import Reaction, decade, factor_in_K, standard_state_shift
from .thermo import Thermochemistry, ThermoWarning, thermochemistry

__version__ = "0.3.0"

install_todo_note()


def check() -> None:
    """Check the installation: list the programs, then compute water and butane.

    The output ends with "All good." if everything works.
    """
    from .__main__ import main

    main()


__all__ = [
    "EngineError",
    "Result",
    "budget",
    "check",
    "cache",
    "cavity",
    "viz",
    "conformers",
    "frequencies",
    "microsolvate",
    "optfreq",
    "place",
    "placement",
    "read",
    "reference",
    "rotor",
    "optimize",
    "refine",
    "scan",
    "singlepoint",
    "Ensemble",
    "Molecule",
    "Reaction",
    "ThermoWarning",
    "Thermochemistry",
    "conformational_entropy",
    "constants",
    "dock",
    "estimate",
    "estimates",
    "example",
    "decade",
    "ensemble_free_energy",
    "factor_in_K",
    "populations",
    "standard_state_shift",
    "symmetry_number_of",
    "thermo",
    "thermochemistry",
    "to_minimum",
]
