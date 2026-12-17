"""Ensembles and reactions against the hand calculations of the exercises."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

import thermolab as tl
from thermolab import thermo
from thermolab._options import InvalidInput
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


def test_ensemble_table_columns():
    # Labels as members: no point group; degeneracies give the column "counted".
    compact = tl.Ensemble(("gauche", "anti"), [0.0, 2.4], degeneracies=[2, 1])
    table = compact.table()
    assert list(table.columns) == ["counted", "dG / kJ/mol", "p"]
    assert list(table["counted"]) == [2, 1]
    assert list(tl.Ensemble(("a", "b"), [0.0, 1.0]).table().columns) == ["dG / kJ/mol", "p"]
    # Molecules as members: point group and symmetry number are added.
    water = tl.Molecule(("O", "H", "H"), [[0, 0, 0.117], [0, 0.757, -0.469], [0, -0.757, -0.469]])
    with_molecules = tl.Ensemble((water,), [0.0])
    assert with_molecules.table()[["point group", "σ"]].iloc[0].tolist() == ["C2v", 2]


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


def test_standard_state_and_decade():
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


def test_readable_input_errors():
    # Nested lists, mismatched counts and unfinished exercises name the pattern.
    members = ["anti", "gauche"]
    with pytest.raises(TypeError, match="pattern is tl.Ensemble"):
        tl.Ensemble([members], [[0.0, 2.4]], T0, degeneracies=[1, 2])
    with pytest.raises(TypeError, match="one count per member"):
        tl.Ensemble(members, [0.0, 2.4], T0, degeneracies=[1])
    with pytest.raises(TypeError, match="Ellipsis"):
        tl.Ensemble(members, ..., T0)
    with pytest.raises(TypeError, match="conformer search"):
        tl.refine(members)
    # Equations: names not in the dictionary and malformed arrows.
    species = {"A": SimpleNamespace(G=0.0, H=0.0, S=0.0, T=T0)}
    with pytest.raises(ValueError, match="Its names are: A"):
        tl.Reaction("A -> B", species).dG
    with pytest.raises(ValueError, match="Write it as"):
        tl.Reaction("2 H2O --> H3O+ + OH-", species).dG
    # Results and contributions are not numbers.
    with pytest.raises(TypeError, match=r"\.energy"):
        tl.reference.load("water") - tl.reference.load("water")
    with pytest.raises(TypeError, match=r"\.S"):
        thermo.free_rotor(5e-47, T0, sigma=3) * 6e23


def test_huge_equilibrium_constant_is_infinite():
    """A forgotten factor 1000 gives T = 1 K: K is inf, no OverflowError."""
    assert tl.factor_in_K(-2000.0, T=1.0) == float("inf")


def test_unbalanced_reaction_is_reported():
    water = SimpleNamespace(H=0.0, S=0.0, G=0.0, molecule=tl.Molecule.from_smiles("O"))
    hydrogen = SimpleNamespace(H=0.0, S=0.0, G=0.0, molecule=tl.Molecule.from_smiles("[HH]"))
    oxygen = SimpleNamespace(H=0.0, S=0.0, G=0.0, molecule=tl.Molecule.from_smiles("O=O"))
    species = {"H2O": water, "H2": hydrogen, "O2": oxygen}
    assert tl.Reaction("2 H2 + O2 -> 2 H2O", species).dG == 0
    with pytest.raises(Exception, match="not balanced: O differs"):
        tl.Reaction("H2 + O2 -> H2O", species)
    with pytest.raises(Exception, match="equation first"):
        tl.Reaction(species, "H2 + O2 -> H2O")


def test_hydrogen_bonds_of_a_water_dimer():
    coords = [
        [0, 0, 0],
        [0.96, 0, 0],
        [-0.24, 0.93, 0],
        [2.9, 0, 0],
        [3.3, 0.6, 0.6],
        [3.3, 0.6, -0.6],
    ]
    dimer = tl.Molecule(["O", "H", "H", "O", "H", "H"], coords)
    assert tl.viz.hydrogen_bonds(dimer) == [(1, 3)]
    assert tl.viz.hydrogen_bonds(tl.Molecule.from_smiles("O")) == []


def test_pictures_show_the_broad_side_without_mirroring():
    molecule = tl.Molecule.from_smiles("C[C@H](N)C(=O)O")
    rotation = tl.viz._facing(molecule)
    assert np.linalg.det(rotation) == pytest.approx(1)
    spread = np.std(molecule.coords @ rotation, axis=0)
    assert spread[0] >= spread[1] >= spread[2]


def _butane_like_scan():
    """A scan with anti at 180 degrees and two gauche wells of different depth, as for butane."""
    angles = np.linspace(-180, 180, 37)
    phi = np.radians(angles)
    energies = 7.7 + 4.0 * np.cos(phi) + 2.2 * np.cos(2 * phi) + 6.1 * np.cos(3 * phi)
    return angles, energies - energies.min()


def test_cosine_fit_follows_a_symmetric_scan_without_sines():
    angles, energies = _butane_like_scan()
    fit = tl.viz.fit_cosines(angles, energies, terms=3)
    assert fit.terms == 3 and fit.rms < 1e-9 and fit.largest < 1e-9
    assert fit(angles) == pytest.approx(energies)
    assert fit.coefficients[1:] == pytest.approx([4.0, 2.2, 6.1])
    # with sines added, their coefficients vanish: V(phi) = V(-phi)
    phi = np.radians(angles)
    design = np.column_stack(
        [np.cos(k * phi) for k in range(4)] + [np.sin(k * phi) for k in (1, 2, 3)]
    )
    assert np.linalg.lstsq(design, energies, rcond=None)[0][4:] == pytest.approx(0, abs=1e-9)
    # one cosine cannot describe wells of different depth
    assert tl.viz.fit_cosines(angles, energies, terms=1).largest > 5
    with pytest.raises(InvalidInput):
        tl.viz.fit_cosines(angles, energies, terms=0)


def test_scan_view_links_slider_curve_and_frames(monkeypatch):
    import json
    import re

    import IPython.display
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    angles, energies = _butane_like_scan()
    molecule = tl.Molecule.from_smiles("CCCC")
    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    before = plt.get_fignums()
    tl.viz.scan(angles, energies, [molecule] * len(angles), terms=3)
    tl.viz.scan(angles, energies, [molecule] * len(angles))
    assert plt.get_fignums() == before  # no figure is left to appear a second time
    first, second = (s.data for s in shown)
    data = json.loads(re.search(r"var data = (\{.*?\}), tries", first).group(1))
    assert len(data["x"]) == len(data["angles"]) == 37
    assert all(0 < x < 1 for x in data["x"]) and all(0 < y < 1 for y in data["y"])
    assert data["x"] == sorted(data["x"])  # the marker moves to the right with the angle
    lowest, highest = int(np.argmin(energies)), int(np.argmax(energies))
    assert data["y"][lowest] > data["y"][highest]  # higher energy: higher on the picture
    assert f'id="tlscan_{data["id"]}"' in first and f"viewer_{data['viewer']}" in first
    assert 'max="36"' in first and "addModelsAsFrames" in first and "setFrame" in first
    other = json.loads(re.search(r"var data = (\{.*?\}), tries", second).group(1))
    assert other["id"] != data["id"] and other["viewer"] != data["viewer"]
    with pytest.raises(InvalidInput, match="as many angles"):
        tl.viz.scan(angles, energies, [molecule])


def test_rotor_models_draw_levels_and_three_entropies():
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    inertia = 2.6e-47
    left, right = tl.viz.rotor_models(2.2, inertia, fold=3, V_max=16)
    assert left.get_ylim() == (0, 16)
    free = thermo.free_rotor(inertia, T0, sigma=3).S * tl.constants.N_A
    lines = [line for line in right.get_lines() if line.get_ydata()[0] == pytest.approx(free)]
    assert len(lines) == 1
    labels = [t.get_text() for t in right.get_xticklabels()]
    assert labels[0].startswith("oscillator") and labels[1].startswith("hindered rotor")
    plt.close("all")


def test_host_guest_binding_energies_of_part_3():
    def binding(level):
        host, guest, pair = (
            tl.reference.load(name, level=level, solvent="water")
            for name in ("CBPQT", "bromobenzene", "bromobenzene@CBPQT")
        )
        return (pair.energy - host.energy - guest.energy) * HARTREE_KJ_PER_MOL

    assert binding("gfn2-xtb") == pytest.approx(-58.5, abs=0.1)
    assert binding("r2scan-3c/smd") == pytest.approx(-79.3, abs=0.1)
    assert binding("r2scan-3c/cosmo-rs") == pytest.approx(-73.0, abs=0.1)


def test_only_dft_prefers_the_guest_inside_the_ring():
    def cost_of_leaving(level):
        outside, inside = (
            tl.reference.load(name, level=level, solvent="water")
            for name in ("bromobenzene outside CBPQT", "bromobenzene@CBPQT")
        )
        return (outside.energy - inside.energy) * HARTREE_KJ_PER_MOL

    assert cost_of_leaving("gfn2-xtb") == pytest.approx(-0.3, abs=0.1)
    assert cost_of_leaving("r2scan-3c/smd//gfn2-xtb") == pytest.approx(75.7, abs=0.1)
