"""Reading foreign outputs: the shipped examples must reproduce the programs' own numbers."""

from pathlib import Path

import pytest

import thermolab as tl
from thermolab.constants import HARTREE_KJ_PER_MOL

EXAMPLES = Path(__file__).parent.parent / "examples"
pytestmark = pytest.mark.filterwarnings("ignore::thermolab.ThermoWarning")


def test_psi4_output_and_its_symmetry_number():
    result = tl.read(EXAMPLES / "ethane_psi4.out")
    program = result.extra["program_thermo"]
    assert result.program == "Psi4" and len(result.frequencies) == 18
    assert program["symmetry number"] == 1 and result.molecule.symmetry_number == 6
    same = tl.thermochemistry(result, p=program["pressure / Pa"], sigma=1)
    assert same.G_thermal == pytest.approx(program["G - E / Eh"] * HARTREE_KJ_PER_MOL, abs=0.02)
    assert same.S == pytest.approx(program["S / J/(mol K)"], abs=0.05)


def test_xtb_output_uses_quasi_rrho_by_default():
    result = tl.read(EXAMPLES / "toluene_xtb.out")
    program = result.extra["program_thermo"]["G - E / Eh"] * HARTREE_KJ_PER_MOL
    harmonic = tl.thermochemistry(result, p=101325.0).G_thermal
    grimme = tl.thermochemistry(result, p=101325.0, vib="grimme", cutoff=50.0).G_thermal
    assert grimme == pytest.approx(program, abs=0.1)
    assert abs(harmonic - program) > 2.0
