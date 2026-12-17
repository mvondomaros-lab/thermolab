"""tl.place: a water molecule next to an ion, set by a distance and two angles."""

import shutil

import numpy as np
import pytest

import thermolab as tl
from thermolab import placement
from thermolab.placement import PlacementError, interaction, ion_frame, rigid_optimum

# Shapes of H3O+, OH- and water after an optimisation with GFN2-xTB/ALPB(water).
H3O = tl.Molecule(
    ("O", "H", "H", "H"),
    [[0.00366, 0.00204, 0.22132], [0.84079, -0.40804, -0.08361],
     [-0.06959, 0.93204, -0.08140], [-0.77486, -0.52605, -0.05631]],
    charge=1, name="H3O+",
)  # fmt: skip
OH = tl.Molecule(("O", "H"), [[0.0, 0.0, 0.0], [0.3, 0.4, 0.86]], charge=-1, name="OH-")
WATER = tl.Molecule(
    ("O", "H", "H"),
    [[-0.00032, 0.38114, 0.0], [-0.77421, -0.19123, 0.0], [0.77453, -0.18991, 0.0]],
    name="H2O",
)


def unit(v):
    return v / np.linalg.norm(v)


def parts(pair, ion):
    """Centre of the ion, the water atoms O, H, H."""
    n = ion.natoms
    return pair.coords[0], pair.coords[n], pair.coords[n + 1], pair.coords[n + 2]


def bisector_of(oxygen, h1, h2):
    return unit(unit(h1 - oxygen) + unit(h2 - oxygen))


def internal_distances(coords):
    return np.linalg.norm(coords[:, None] - coords[None], axis=2)


@pytest.mark.parametrize("ion", [H3O, OH])
def test_shapes_are_kept_and_the_ion_does_not_move(ion):
    pair = tl.place(ion, WATER, distance=2.7, direction=75, turn=-40)
    n = ion.natoms
    assert pair.natoms == n + 3 and pair.charge == ion.charge
    assert np.allclose(pair.coords[:n], ion.coords)
    assert np.allclose(internal_distances(pair.coords[n:]), internal_distances(WATER.coords))


@pytest.mark.parametrize("ion", [H3O, OH])
def test_direction_zero_lies_along_the_first_bond(ion):
    centre, bond = ion.coords[0], unit(ion.coords[1] - ion.coords[0])
    _, oxygen, _, _ = parts(tl.place(ion, WATER, 2.6, direction=0, turn=0), ion)
    assert np.allclose(oxygen, centre + 2.6 * bond)
    _, oxygen, _, _ = parts(tl.place(ion, WATER, 2.6, direction=180, turn=0), ion)
    assert np.allclose(oxygen, centre - 2.6 * bond)


def test_direction_turns_towards_the_lone_pair_of_h3o():
    centre, u, v = ion_frame(H3O)
    lone_pair = -sum(unit(H3O.coords[i] - centre) for i in (1, 2, 3))
    assert v @ lone_pair > 0 and abs(u @ v) < 1e-12
    # 0 to 360 degrees stay in one plane, which contains the threefold axis
    assert abs(np.cross(u, v) @ lone_pair) < 1e-9


@pytest.mark.parametrize("ion", [H3O, OH])
def test_turn_zero_and_180(ion):
    centre, oxygen, h1, h2 = parts(tl.place(ion, WATER, 3.0, direction=40, turn=0), ion)
    assert all(np.linalg.norm(h - centre) > 3.0 for h in (h1, h2))  # oxygen atom faces the ion
    assert np.allclose(bisector_of(oxygen, h1, h2), unit(oxygen - centre))
    for turn in (180, -180):
        centre, oxygen, h1, h2 = parts(tl.place(ion, WATER, 3.0, direction=40, turn=turn), ion)
        assert all(np.linalg.norm(h - centre) < 3.0 for h in (h1, h2))


def test_one_bond_points_at_the_ion():
    half_angle = WATER.angle(1, 0, 2) / 2
    for turn in (180 - half_angle, half_angle - 180):
        centre, oxygen, h1, h2 = parts(tl.place(H3O, WATER, 3.0, direction=0, turn=turn), H3O)
        towards = unit(centre - oxygen)
        assert max(unit(h1 - oxygen) @ towards, unit(h2 - oxygen) @ towards) == pytest.approx(1.0)


def test_water_lies_in_the_plane_and_positive_turns_follow_positive_directions():
    centre, u, v = ion_frame(H3O)
    normal = np.cross(u, v)
    pair = tl.place(H3O, WATER, 2.8, direction=30, turn=50)
    assert np.allclose((pair.coords[4:] - centre) @ normal, 0, atol=1e-9)
    _, oxygen, h1, h2 = parts(pair, H3O)
    bisector = bisector_of(oxygen, h1, h2)
    outward = unit(oxygen - centre)
    sideways = np.cos(np.radians(30)) * v - np.sin(np.radians(30)) * u
    assert bisector @ outward == pytest.approx(np.cos(np.radians(50)))
    assert bisector @ sideways == pytest.approx(np.sin(np.radians(50)))


def test_wrong_inputs_give_short_messages():
    with pytest.raises(tl.placement.InvalidInput, match="O, H, H"):
        tl.place(H3O, tl.Molecule(("H", "O", "H"), WATER.coords), 3.0)
    with pytest.raises(tl.placement.InvalidInput, match="positive"):
        tl.place(H3O, WATER, distance=0)


def test_overlap_is_refused_before_any_calculation():
    # direction 0, turn 180: a hydrogen atom of water lands on the hydrogen atom of the ion
    with pytest.raises(PlacementError, match="overlap"):
        interaction(H3O, WATER, distance=2.3, direction=0, turn=150)


@pytest.mark.engine
@pytest.mark.skipif(shutil.which("xtb") is None, reason="xtb not installed")
def test_energies_and_the_rigid_optimum(tmp_path, monkeypatch):
    monkeypatch.setenv("THERMOLAB_CACHE", str(tmp_path))
    ion = tl.optimize(H3O, solvent="water").molecule
    water = tl.optimize(WATER, solvent="water").molecule
    _, donor = interaction(ion, water, 2.6, direction=0, turn=0)
    _, wrong_way = interaction(ion, water, 2.6, direction=0, turn=60)
    _, far = interaction(ion, water, 4.0, direction=0, turn=0)
    assert donor < far < 0 and donor < wrong_way
    pair, best = rigid_optimum(ion, water)
    assert best <= donor + 0.5
    assert np.allclose(internal_distances(pair.coords[4:]), internal_distances(water.coords))


def test_game_remembers_the_lowest_energy_and_counts_the_best_attempt(
    tmp_path, monkeypatch, capsys
):
    import json

    monkeypatch.setenv("THERMOLAB_ESTIMATES", str(tmp_path / "estimates.json"))
    game = placement.DockingGame([H3O], WATER)
    name = next(iter(game.ions))
    energies = iter([5.0, -20.0, -10.0])
    monkeypatch.setattr(placement, "interaction", lambda *a, **k: (H3O, next(energies)))
    monkeypatch.setattr(placement, "show", lambda *a, **k: None)
    monkeypatch.setattr(placement, "rigid_optimum", lambda *a, **k: (H3O, -27.0))
    game._step(name, 3.5, 180, 90)
    game.score()
    assert "no position" in capsys.readouterr().out
    game._step(name, 2.6, 0, 0)
    game._step(name, 2.8, 0, 0)
    assert game.lowest[name][0] == -20.0
    game.score()
    assert "2 of 3 points" in capsys.readouterr().out
    game.lowest[name] = (-26.0, 2.6, 0, 0)
    game.score()
    game.lowest[name] = (-1.0, 2.6, 0, 0)
    game.score()
    stored = json.loads((tmp_path / "estimates.json").read_text())
    assert [entry["points"] for entry in stored.values()] == [3]
