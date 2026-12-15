"""Thermochemistry core against independent numbers and analytic limits."""

import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

import thermolab as tl
from thermolab import thermo
from thermolab.constants import AMU, BOHR, HARTREE_KJ_PER_MOL, K_B, KJ_PER_MOL, N_A, R

DATA = json.loads((Path(__file__).parent / "data" / "rrho_reference.json").read_text())["species"]
METHYL = 3 * 1.008 * AMU * (1.03e-10) ** 2  # reduced moment of inertia of a methyl rotor
T0 = 298.15


def species(name):
    entry = DATA[name]
    molecule = tl.Molecule(
        entry["symbols"],
        np.array(entry["coords_bohr"]) * BOHR * 1e10,
        charge=entry["charge"],
        masses=entry["masses"],
        name=name,
    )
    return entry, molecule


@pytest.mark.parametrize("name", ["H2O", "H3O+", "OH-"])
def test_rrho_matches_independent_script(name):
    entry, molecule = species(name)
    ref = entry["reference"]
    th = tl.thermochemistry(
        molecule=molecule, frequencies=entry["freqs_cm"], energy=entry["energy"]
    )
    assert molecule.symmetry_number == entry["sigma"]
    assert th.ZPE == pytest.approx(ref["zpe"] * HARTREE_KJ_PER_MOL, rel=1e-9)
    assert th.H - th.E_el == pytest.approx(ref["H_minus_Eel"] * HARTREE_KJ_PER_MOL, rel=1e-9)
    assert th.S == pytest.approx(ref["S_JmolK"], rel=1e-9)
    assert th.G_thermal == pytest.approx(ref["G_minus_Eel"] * HARTREE_KJ_PER_MOL, rel=1e-9)
    assert th.E_el == pytest.approx(entry["energy"] * HARTREE_KJ_PER_MOL)
    assert T0 * th["vibration"].S / KJ_PER_MOL == pytest.approx(
        ref["TS_vib"] * HARTREE_KJ_PER_MOL, rel=1e-9
    )


def test_table_adds_up():
    entry, molecule = species("H2O")
    th = tl.thermochemistry(
        molecule=molecule, frequencies=entry["freqs_cm"], energy=entry["energy"]
    )
    total = th.table(digits=None).loc["total"]
    assert total["H / kJ/mol"] == pytest.approx(th.H)
    assert total["G / kJ/mol"] == pytest.approx(th.G)
    assert total["S / J/(mol K)"] == pytest.approx(th.S)
    assert len(th.mode_table()) == 3


def test_tables_round_to_two_digits_by_default():
    entry, molecule = species("H2O")
    th = tl.thermochemistry(
        molecule=molecule, frequencies=entry["freqs_cm"], energy=entry["energy"]
    )
    rounded, exact = th.table(), th.table(digits=None)
    assert (rounded == exact.round(2)).all().all()
    assert (exact != exact.round(2)).any().any()
    assert (th.table(digits=4) == exact.round(4)).all().all()
    assert (th.mode_table() == th.mode_table(digits=None).round(2)).all().all()


def test_sackur_tetrode_argon():
    argon = tl.Molecule(("Ar",), [[0, 0, 0]])
    th = tl.thermochemistry(molecule=argon)
    assert th.S == pytest.approx(154.85, abs=0.02)  # measured: 154.85 J/(mol K) at 1 bar
    assert th.H == pytest.approx(2.5 * R * T0 / 1e3)


def test_pressure_dependence_is_ideal():
    entry, molecule = species("H2O")
    low = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"], p=1e5)
    high = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"], p=1e6)
    assert high.G - low.G == pytest.approx(R * T0 * math.log(10) / 1e3)
    assert high.H == pytest.approx(low.H)


def test_symmetry_number_shifts_entropy_only():
    entry, molecule = species("H2O")
    two = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"])
    one = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"], sigma=1)
    assert one.S - two.S == pytest.approx(R * math.log(2))
    assert one.H == pytest.approx(two.H)


def test_linear_molecule_has_two_rotations():
    entry, molecule = species("OH-")
    assert molecule.shape == "linear"
    th = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"])
    assert th["rotation"].U == pytest.approx(K_B * T0)


def test_imaginary_mode_is_reported_and_left_out():
    entry, molecule = species("H2O")
    freqs = [-500.0, *entry["freqs_cm"][1:]]
    with pytest.warns(tl.ThermoWarning, match="imaginary"):
        th = tl.thermochemistry(molecule=molecule, frequencies=freqs)
    assert len(th.wavenumbers) == 2 and th.imaginary[0] == -500.0


def test_soft_modes_are_noted_without_a_warning():
    entry, molecule = species("H2O")
    freqs = [30.0, *entry["freqs_cm"][1:]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        harmonic = tl.thermochemistry(molecule=molecule, frequencies=freqs)
        grimme = tl.thermochemistry(molecule=molecule, frequencies=freqs, vib="grimme")
    assert "below" in harmonic.notes[0] and not grimme.notes


def test_zero_point_energy_has_its_own_row():
    entry, molecule = species("H2O")
    result = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"])
    table = result.table(digits=None)
    assert table.loc["zero-point energy", "H / kJ/mol"] == pytest.approx(result.ZPE)
    assert table.loc["vibration", "H / kJ/mol"] < 0.1  # thermal part only
    assert table.loc["total", "G / kJ/mol"] == pytest.approx(result.G)


def test_masses_by_element_symbol():
    water = species("H2O")[1]
    heavy = water.with_masses({"H": 2.014102}, name="D2O")
    hydrogens = [i for i, symbol in enumerate(heavy.symbols) if symbol == "H"]
    assert len(hydrogens) == 2 and all(heavy.masses[hydrogens] == 2.014102)
    with pytest.raises(ValueError, match="contains no 'D'"):
        water.with_masses({"D": 2.0})


# ------------------------------------------------------------------ vibrations


def test_oscillator_limits():
    # High temperature: S -> k_B (1 + ln(T / Theta)), U -> k_B T (plus corrections).
    nu, T = 10.0, 3000.0
    theta = thermo.vibrational_temperature(nu)
    assert thermo.oscillator_entropy(nu, T) / K_B == pytest.approx(
        1 + math.log(T / theta), rel=1e-4
    )
    assert thermo.oscillator_energy(nu, T) == pytest.approx(K_B * T, rel=1e-4)
    assert thermo.oscillator_heat_capacity(3000.0, 10.0) == pytest.approx(0.0, abs=1e-30)
    # A = U - TS must equal -k_B T ln q.
    a = thermo.oscillator_energy(500.0, T0) - T0 * thermo.oscillator_entropy(500.0, T0)
    assert a == pytest.approx(-K_B * T0 * thermo.oscillator_lnq(500.0, T0))


def test_halving_a_soft_mode_lowers_g_by_kt_ln2():
    # Exercise 8: for h nu << k_B T, halving nu lowers G by N k_B T ln 2.
    def g(nu):
        return thermo.oscillator_energy(nu, T0) - T0 * thermo.oscillator_entropy(nu, T0)

    assert (g(20.0) - g(10.0)) / (K_B * T0) == pytest.approx(math.log(2), rel=2e-3)


def test_quasi_rrho_models():
    stiff, soft = 1500.0, 5.0
    harmonic = thermo.oscillator_entropy(stiff, T0)
    assert thermo.grimme_entropy(stiff, T0) == pytest.approx(harmonic, rel=1e-4)
    assert thermo.truhlar_entropy(stiff, T0) == pytest.approx(harmonic)
    assert thermo.truhlar_entropy(soft, T0) == pytest.approx(thermo.oscillator_entropy(100.0, T0))
    # Grimme: at the cutoff the two models enter with equal weight; far below it
    # the entropy stays finite and below the diverging oscillator value.
    assert thermo.grimme_weight(100.0) == pytest.approx(0.5)
    assert thermo.grimme_entropy(soft, T0) < thermo.oscillator_entropy(soft, T0)
    assert thermo.grimme_entropy(1e-3, T0) == pytest.approx(
        thermo.free_rotor_entropy(1e-44, T0), rel=1e-3
    )
    # About 20 J/(mol K) per mode at 50 1/cm (lecture 8).
    assert thermo.oscillator_entropy(50.0, T0) * N_A == pytest.approx(20.0, abs=1.0)


# --------------------------------------------------------------------- rotors


def test_hindered_rotor_free_limit():
    free = thermo.free_rotor(METHYL, T0, sigma=3)
    hindered = thermo.hindered_rotor(0.0, METHYL, T0, fold=3)
    assert hindered.S == pytest.approx(free.S, rel=2e-3)
    assert hindered.U == pytest.approx(free.U, rel=2e-3)


def test_hindered_rotor_oscillator_limit():
    barrier = 60 * K_B * T0
    nu = thermo.torsion_wavenumber(barrier, METHYL, fold=3)
    hindered = thermo.hindered_rotor(barrier, METHYL, T0, fold=3)
    assert hindered.S == pytest.approx(thermo.oscillator_entropy(nu, T0), rel=0.03)
    assert hindered.zpe == pytest.approx(0.5 * 6.62607015e-34 * 2.99792458e10 * nu, rel=0.02)
    assert thermo.barrier_from_wavenumber(nu, METHYL) == pytest.approx(barrier)


def test_hindered_rotor_lies_between_the_limits():
    barrier = 12e3 / N_A  # ethane-like, 12 kJ/mol
    nu = thermo.torsion_wavenumber(barrier, METHYL)
    s = thermo.hindered_rotor(barrier, METHYL, T0).S
    assert thermo.oscillator_entropy(nu, T0) < s * 1.05
    assert s < thermo.free_rotor(METHYL, T0, sigma=3).S
    assert thermo.rotor_temperature(METHYL) == pytest.approx(7.6, abs=0.3)  # lecture 8


def test_replacing_a_mode():
    entry, molecule = species("H3O+")
    rotor = thermo.free_rotor(METHYL, T0, sigma=3)
    base = tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"])
    swapped = tl.thermochemistry(
        molecule=molecule, frequencies=entry["freqs_cm"], replace={0: rotor}
    )
    mode = entry["freqs_cm"][0]
    expected = base.S + (rotor.S - thermo.oscillator_entropy(mode, T0)) * N_A
    assert swapped.S == pytest.approx(expected)
    assert "free rotor" in swapped.table().index


# ------------------------------------------------------------- refused input


def test_results_without_matching_frequencies_are_refused():
    from thermolab.engines.base import Result

    entry, molecule = species("H2O")
    with pytest.raises(TypeError, match="has no frequencies"):
        tl.thermochemistry(Result(molecule, -76.0))
    with pytest.raises(TypeError, match="has 3 vibrational modes .* but 6 wavenumbers"):
        tl.thermochemistry(molecule=molecule, frequencies=[*entry["freqs_cm"]] * 2)
    with pytest.raises(TypeError, match="energy= needs a number"):
        tl.thermochemistry(
            molecule=molecule, frequencies=entry["freqs_cm"], energy=Result(molecule, -76.0)
        )
    with pytest.raises(TypeError, match="replace= needs a dictionary"):
        tl.thermochemistry(
            molecule=molecule, frequencies=entry["freqs_cm"], replace=thermo.free_rotor(METHYL, T0)
        )
    with pytest.raises(TypeError, match="number in Pa"):
        tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"], p="1 atm")
    for wrong, close in (("Grimme", "grimme"), (298.15, None)):
        with pytest.raises(ValueError, match="vib= names the vibrational model") as error:
            tl.thermochemistry(molecule=molecule, frequencies=entry["freqs_cm"], vib=wrong)
        assert (f'Did you mean "{close}"' in str(error.value)) == (close is not None)


def test_warnings_name_the_molecule_and_point_at_the_caller():
    entry, molecule = species("H2O")
    with pytest.warns(tl.ThermoWarning, match=r"^H2O: 1 imaginary mode\(s\) \(30i") as record:
        tl.thermochemistry(molecule=molecule, frequencies=[-30.0, *entry["freqs_cm"][1:]])
    assert record[0].filename == __file__


def test_barrier_in_the_wrong_unit_is_refused():
    with pytest.raises(ValueError, match="J per molecule .* looks like kJ/mol"):
        thermo.hindered_rotor(10.6, METHYL, T0)
    with pytest.raises(ValueError, match="J per molecule"):
        thermo.torsion_wavenumber(10.6, METHYL)
    with pytest.raises(ValueError, match="kg m²"):
        thermo.free_rotor(1.6, T0, sigma=3)
    assert thermo.hindered_rotor(10.6e3 / N_A, METHYL, T0).S > 0


@pytest.mark.parametrize(
    "symbols, coords, sigma, chiral",
    [
        ("CBrBrBrI", [(0, 0, 0), (1.87, 0, 0.66), (-0.935, 1.6195, 0.66), (-0.935, -1.6195, 0.66), (0, 0, -2.1)], 3, False),
        ("CFClBrI", [(0, 0, 0), (0.8, 0.8, 0.8), (-1, -1, 1), (-1.1, 1.1, -1.1), (1.2, -1.2, -1.2)], 1, True),
        ("CFFFF", [(0, 0, 0), (0.8, 0.8, 0.8), (-0.8, -0.8, 0.8), (-0.8, 0.8, -0.8), (0.8, -0.8, -0.8)], 12, False),
        ("OHH", [(0, 0, 0), (0.76, 0.59, 0), (-0.76, 0.59, 0)], 2, False),
    ],
)  # fmt: skip
def test_symmetry_number_does_not_depend_on_the_order_of_atoms(symbols, coords, sigma, chiral):
    import itertools
    import re

    symbols = re.findall("[A-Z][a-z]?", symbols)
    for order in itertools.permutations(range(len(symbols))):
        molecule = tl.Molecule(
            tuple(symbols[i] for i in order), np.array([coords[i] for i in order], float)
        )
        assert molecule.symmetry_number == sigma
        assert molecule.is_chiral == chiral
