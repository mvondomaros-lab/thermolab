"""thermolab: transparent computational thermochemistry.

From a structure and its vibrational wavenumbers to U, H, S and G, with every
model assumption visible and exchangeable.
"""

from . import budget, cache, constants, reference, rotor, thermo, viz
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
from .exercises import hint, solution
from .io import example, read
from .ensemble import Ensemble, conformational_entropy, ensemble_free_energy, populations
from .molecule import Molecule, symmetry_number_of
from .reaction import Reaction, decade, factor_in_K, standard_state_shift
from .thermo import Thermochemistry, ThermoWarning, thermochemistry

__version__ = "0.3.0"

__all__ = [
    "EngineError",
    "Result",
    "budget",
    "cache",
    "viz",
    "conformers",
    "frequencies",
    "hint",
    "microsolvate",
    "optfreq",
    "read",
    "reference",
    "rotor",
    "optimize",
    "refine",
    "scan",
    "singlepoint",
    "solution",
    "Ensemble",
    "Molecule",
    "Reaction",
    "ThermoWarning",
    "Thermochemistry",
    "conformational_entropy",
    "constants",
    "dock",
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
