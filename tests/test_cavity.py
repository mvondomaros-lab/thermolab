import json

import pytest

import thermolab as tl
from thermolab.cavity import IonSizeGame, born

GAME = IonSizeGame


def test_born_energies():
    assert born(1.50) == pytest.approx(-457, abs=1)
    assert born(1.50, eps_r=10) == pytest.approx(-417, abs=1)
    assert born(1.50, charge=-2) == pytest.approx(4 * born(1.50))
    with pytest.raises(tl._options.InvalidInput):
        born(0)


def test_measured_solvation_gives_nearly_the_measured_pKa():
    scale = born(1.0)
    assert GAME.pKa(scale / GAME.ANION, scale / GAME.CATION) == pytest.approx(4.4, abs=0.1)


def test_score_wants_two_different_pairs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THERMOLAB_ESTIMATES", str(tmp_path / "estimates.json"))
    ion = tl.Molecule(("O", "H"), [[0, 0, 0], [0, 0, 1.0]], charge=-1)
    game = IonSizeGame(ion, ion)
    for part in ("_scale", "_spheres", "_map"):
        monkeypatch.setattr(game, part, lambda *a: None)
    game._step(2.4, 1.8)
    assert "too weak" in capsys.readouterr().out
    game.score()
    assert "No pair" in capsys.readouterr().out
    game._step(2.10, 1.50)
    game._step(2.12, 1.50)  # nearly the same pair: not counted again
    assert len(game.hits) == 1
    game.score()
    assert "2 of 3 points" in capsys.readouterr().out
    wide = next(a / 100 for a in range(160, 260, 2) if abs(game.pKa(a / 100, 1.70) - 4.76) < 0.5)
    game._step(wide, 1.70)
    game.score()
    assert "3 of 3 points" in capsys.readouterr().out
    stored = json.loads((tmp_path / "estimates.json").read_text())
    assert [entry["points"] for entry in stored.values()] == [3]
