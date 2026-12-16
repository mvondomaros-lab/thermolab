"""External programs: xtb, the conformer search and the normal-mode analysis."""

import shutil

import numpy as np
import pytest

import thermolab as tl
from thermolab.constants import HARTREE_KJ_PER_MOL
from thermolab.thermo.normalmodes import harmonic_analysis

pytestmark = [
    pytest.mark.engine,
    pytest.mark.skipif(shutil.which("xtb") is None, reason="xtb not installed"),
    pytest.mark.filterwarnings("ignore::thermolab.ThermoWarning"),
]


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("THERMOLAB_CACHE", str(tmp_path))


def test_water_matches_xtb_thermochemistry():
    result = tl.optfreq("O")
    assert len(result.frequencies) == 3 and (result.frequencies > 0).all()
    assert result.molecule.point_group() == "C2v"
    # xtb reports at 1 atm with Grimme's interpolation and a 50 1/cm cutoff.
    th = tl.thermochemistry(result, p=101325.0, vib="grimme", cutoff=50.0)
    program = result.extra["program_thermo"]
    assert th.G_thermal == pytest.approx(program["G - E / Eh"] * HARTREE_KJ_PER_MOL, abs=0.05)
    assert th.H - th.E_el == pytest.approx(program["H - E / Eh"] * HARTREE_KJ_PER_MOL, abs=0.05)


def test_result_roundtrip_and_cache(tmp_path):
    first = tl.optfreq("O")
    again = tl.optfreq("O")
    assert again.energy == first.energy
    loaded = tl.Result.load(first.save(tmp_path / "water.json"))
    assert np.allclose(loaded.frequencies, first.frequencies)
    assert loaded.molecule.smiles == "O"


def test_linear_molecule_modes():
    result = tl.optfreq("O=C=O")
    assert result.molecule.shape == "linear"
    assert len(result.frequencies) == 4
    assert result.frequencies[0] == pytest.approx(result.frequencies[1], abs=1.0)  # degenerate bend


def test_isotope_shifts_frequencies():
    water = tl.optfreq("O")
    heavy = water.molecule.with_masses({1: 2.014102, 2: 2.014102})
    hessian_result = tl.frequencies(heavy)
    assert hessian_result.frequencies.max() < 0.75 * water.frequencies.max()


def test_single_atom():
    chloride = tl.optfreq(tl.Molecule.from_smiles("[Cl-]", name="chloride"))
    assert len(chloride.frequencies) == 0
    assert tl.optimize(chloride).energy == pytest.approx(chloride.energy)
    thermo = tl.thermochemistry(chloride)
    assert thermo.ZPE == 0 and thermo.S == pytest.approx(153.4, abs=0.2)
    assert tl.microsolvate(chloride, 1, solvent="water").molecule.natoms == 4


def test_almost_linear_molecule_counts_as_linear():
    """HCN optimised with DFT ends at 179.989 degrees: 4 modes, as Molecule.shape expects."""
    molecule = tl.Molecule(
        ["C", "N", "H"], [[0.0, 0.0, 0.0], [1.157, 0.0, 0.0], [-1.0790, 2.1e-4, 0.0]]
    )
    assert molecule.shape == "linear"
    nu, modes, _ = harmonic_analysis(np.eye(9), molecule.masses, molecule.coords)
    assert len(nu) == 4 and modes.shape == (4, 3, 3)
    bent = [[0.0, 0.0, 0.0], [1.157, 0.0, 0.0], [-1.0, 0.1, 0.0]]
    assert len(harmonic_analysis(np.eye(9), molecule.masses, bent)[0]) == 3


def test_harmonic_analysis_of_a_diatomic():
    # k = 1 Eh/Bohr^2 along z between two atoms of mass 1 u and 3 u.
    k = 1.0
    hessian = np.zeros((6, 6))
    hessian[np.ix_([2, 5], [2, 5])] = [[k, -k], [-k, k]]
    nu, modes, reduced = harmonic_analysis(hessian, [1.0, 3.0], [[0, 0, 0], [0, 0, 1]])
    assert len(nu) == 1 and reduced[0] == pytest.approx(
        1.2
    )  # convention: 1 / sum of squared displacements
    assert nu[0] == pytest.approx(5140.487 / np.sqrt(0.75), rel=1e-4)  # 5140.49 1/cm for 1 u


def test_butane_conformers_and_scan():
    ensemble = tl.conformers("CCCC")
    assert len(ensemble) == 2
    anti, gauche = ensemble.members
    assert anti.molecule.point_group() == "C2h" and not anti.molecule.is_chiral
    assert gauche.molecule.is_chiral and list(ensemble.degeneracies) == [1, 2]
    refined = tl.refine(ensemble)
    assert 1.5 < refined.relative[1] < 4.5  # gauche above anti; lecture: 2.8 kJ/mol
    table = refined.table()
    assert table["point group"].tolist() == ["C2h", "C2"] and table["counted"].tolist() == [1, 2]
    # The cache key ignores names: a second search under another name keeps that name.
    named = tl.conformers(tl.Molecule.from_smiles("CCCC", name="butane"))
    assert [m.name for m in named.members] == ["butane #1", "butane #2"]
    assert tl.refine(named).table().index.tolist() == ["butane #1", "butane #2"]
    assert refined.G < refined.G_min

    angles, energies, structures = tl.scan(anti, (0, 1, 2, 3), steps=13)
    assert len(structures) == 13 and energies.min() == 0.0
    assert energies.max() == pytest.approx(energies[6], abs=1e-6)  # syn barrier at 0 degrees
    assert 15 < energies.max() < 30


def test_docking_finds_the_cyclic_formic_acid_dimer():
    acid = tl.optfreq("OC=O")
    dimer = tl.optfreq(tl.dock(acid, acid))
    binding = (dimer.energy - 2 * acid.energy) * HARTREE_KJ_PER_MOL
    assert binding < -60  # two hydrogen bonds
    assert dimer.molecule.natoms == 10 and (dimer.frequencies[:6] > 50).all()


def test_docking_seed_selects_other_placements():
    from thermolab.engines import conformers as searcher

    acid = tl.optfreq("OC=O")
    for seed in (1, 3):
        cached = tl.dock(acid, acid, number=1, seed=seed)
        direct = searcher.dock(acid.molecule, acid.molecule, number=1, seed=seed)[0]
        assert cached.energy == pytest.approx(direct.energy, abs=1e-8)
    assert tl.dock(acid, acid, number=1, seed=3).energy == pytest.approx(
        cached.energy
    )  # from the cache


def test_scan_starting_at_180_degrees_moves():
    # The OH torsion of phenol: H-O-C-C is 180 degrees for one ring carbon, 0 for the other.
    phenol = tl.optfreq("Oc1ccccc1")
    _, trans, _ = tl.scan(phenol, (7, 0, 1, 2), steps=7, span=180)
    _, cis, _ = tl.scan(phenol, (7, 0, 1, 6), steps=7, span=180)
    assert 15 < trans.max() < 35
    assert trans.max() == pytest.approx(cis.max(), abs=0.5)
