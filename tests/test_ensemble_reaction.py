"""Ensembles and reactions against the hand calculations of the exercises."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import thermolab as tl
from thermolab.constants import HARTREE_KJ_PER_MOL, R

T0 = 298.15


def test_two_gauche_one_anti():
    # 1,2-difluoroethane: two gauche conformers 2.4 kJ/mol below anti.
    explicit = tl.Ensemble(("g+", "g-", "anti"), [0.0, 0.0, 2.4])
    compact = tl.Ensemble(("gauche", "anti"), [0.0, 2.4], degeneracies=[2, 1])
    p_anti = math.exp(-2400 / (R * T0)) / (2 + math.exp(-2400 / (R * T0)))
    assert explicit.populations[2] == pytest.approx(p_anti)
    assert compact.populations[1] == pytest.approx(p_anti)
    assert compact.S_conf == pytest.approx(explicit.S_conf)
    assert compact.G == pytest.approx(explicit.G)


def test_ensemble_identities_and_bounds():
    rng = np.random.default_rng(1)
    g = rng.uniform(0, 10, size=7)
    ens = tl.Ensemble(tuple(range(7)), g)
    # G = sum p G - T S_conf
    assert ens.G == pytest.approx(ens.G_average - T0 * ens.S_conf / 1e3)
    # G_min - N k_B T ln W <= G <= G_min
    assert ens.G_min - R * T0 * math.log(7) / 1e3 <= ens.G <= ens.G_min
    degenerate = tl.Ensemble(tuple(range(7)), np.zeros(7))
    assert degenerate.S_conf == pytest.approx(R * math.log(7))
    assert degenerate.G == pytest.approx(-R * T0 * math.log(7) / 1e3)
    assert ens.lowest == int(np.argmin(g))
    assert ens.at(1e6).populations == pytest.approx(np.full(7, 1 / 7), rel=1e-3)


def test_standard_state_and_yardstick():
    assert tl.standard_state_shift() == pytest.approx(7.96, abs=0.005)
    assert tl.decade() == pytest.approx(5.708, abs=0.001)
    assert tl.factor_in_K(-tl.decade()) == pytest.approx(10.0)


def gas(e_el, h_corr, s):
    """Species from tabulated values: E_el in Hartree, H - E_el in kJ/mol, S in J/(mol K)."""
    e = e_el * HARTREE_KJ_PER_MOL
    return SimpleNamespace(E_el=e, H=e + h_corr, S=s, G=e + h_corr - T0 * s / 1e3, T=T0)


def test_reaction_bookkeeping():
    species = {
        "A": gas(-1.00, 10.0, 200.0),
        "B": gas(-2.00, 20.0, 190.0),
        "C": gas(-3.01, 35.0, 250.0),
    }
    rxn = tl.Reaction("A + B -> C", species)
    assert rxn.coefficients == {"A": -1, "B": -1, "C": 1}
    assert rxn.dn == -1
    assert rxn.dH == pytest.approx(-0.01 * HARTREE_KJ_PER_MOL + 5.0)
    assert rxn.dS == pytest.approx(-140.0)
    assert rxn.dG == pytest.approx(rxn.dH - T0 * rxn.dS / 1e3)
    assert rxn.K == pytest.approx(math.exp(-rxn.dG * 1e3 / (R * T0)))
    # Reference state 1 mol/L for all three species: one net standard-state shift.
    shift = tl.standard_state_shift()
    solution = tl.Reaction("A + B -> C", species, shifts=dict.fromkeys("ABC", shift))
    assert solution.dG == pytest.approx(rxn.dG - shift)


def test_equation_parser():
    from thermolab.reaction import parse_equation

    assert parse_equation("2 H2O -> H3O+ + OH-") == {"H2O": -2, "H3O+": 1, "OH-": 1}
    assert parse_equation("CO + H2O ⇌ CO2 + H2")["CO2"] == 1
    with pytest.raises(ValueError):
        parse_equation("A + B")
