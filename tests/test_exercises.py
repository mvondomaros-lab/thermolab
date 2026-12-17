"""Exercise help, error budget, table rounding and the notebook build."""

import json
import sys
from pathlib import Path

import pytest

import thermolab as tl
from thermolab import budget, exercises

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_notebooks  # noqa: E402


# ---- help for exercises ----------------------------------------------------


def test_every_exercise_has_title_hints_and_solution():
    entries = json.loads(exercises.DATA.read_text())
    assert "0.1" in entries and "1.3" in entries
    for key, entry in entries.items():
        assert entry["title"] and entry["hints"] and entry["solution"], key
        assert "# TODO" not in entry["solution"] and "# HINT" not in entry["solution"], key


def test_hint_and_solution_print(capsys):
    tl.hint("1.3")
    first = capsys.readouterr().out
    assert "Hint 1 of 2 for exercise 1.3, A wrong symmetry number" in first
    assert 'tl.hint("1.3", 2)' in first
    tl.hint("1.3", 2)
    assert 'tl.solution("1.3")' in capsys.readouterr().out
    tl.solution("1.3")
    assert "benzene_wrong = tl.thermochemistry(benzene_result, sigma=1)" in capsys.readouterr().out


def test_unknown_exercise_lists_the_part(capsys):
    tl.hint("1.99")
    out = capsys.readouterr().out
    assert 'no exercise "1.99"' in out and "1.3  A wrong symmetry number" in out


# ---- error budget ----------------------------------------------------------


@pytest.fixture
def empty_budget(tmp_path, monkeypatch):
    """An empty budget, and no file written anywhere."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("THERMOLAB_CACHE", str(tmp_path / "cache"))
    budget.reset()
    yield
    budget.reset()
    assert not (tmp_path / "cache").exists() and list(tmp_path.iterdir()) == []


def test_budget_keeps_the_order_of_adding_and_no_duplicates(empty_budget):
    assert budget.table().empty
    budget.add("b", 2.0)
    budget.add("a", 1.234567, "an example")
    budget.add("b", 2.5)  # running a cell again replaces the entry and keeps its place
    frame = budget.table()
    assert list(frame.index) == ["b", "a"]
    assert list(frame.columns) == ["effect on G / kJ/mol", "factor in K", "example", "note"]
    assert frame.loc["a", "effect on G / kJ/mol"] == 1.23
    assert frame.loc["b", "effect on G / kJ/mol"] == 2.5
    assert frame.loc["a", "example"] == "an example"
    budget.reset()
    assert budget.table().empty


def test_budget_ignores_the_part_of_older_notebooks(empty_budget):
    budget.add("a", 1.0, "example", part=4)
    assert "part" not in budget.table().columns


def test_budget_refuses_values_from_unfinished_exercises(empty_budget):
    with pytest.raises(ValueError, match="unfinished"):
        budget.add("mean of an empty table", float("nan"))
    with pytest.raises(TypeError):
        budget.add("an unfinished line", ...)
    assert budget.table().empty


def _texts(ax):
    return [t.get_text() for t in ax.texts]


@pytest.mark.parametrize(
    "effects",
    [[1.6], [3.4, 8.0, 0.3], [1.6, 0.9, 3.4, -8.0], [-230.0, -36.0, 1.0], []],
)
def test_budget_plot_signed_bars_inside_the_axes(empty_budget, effects):
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    from thermolab.reaction import decade

    for k, effect in enumerate(effects):
        budget.add(f"assumption number {k} with a rather long name, X instead of Y", effect, "ex")
    ax = budget.plot(title="Part 4")
    figure = ax.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    bars = list(ax.containers[0])
    assert [b.get_width() for b in bars] == effects  # signed, in the order of adding
    assert ax.yaxis_inverted() and all(b.get_y() < c.get_y() for b, c in zip(bars, bars[1:]))
    beyond = [b.get_facecolor() != bars[0].get_facecolor() for b in bars] if bars else []
    if len(effects) == 4:  # only the last one lies outside the band
        assert beyond == [False, False, False, True]
    assert ("factor 10 in K" in " ".join(_texts(ax))) and len(effects) == len(ax.texts) - 1
    values = [t for t in ax.texts if t.get_text()[0] in "+\u2212"]
    assert sorted(t.get_text() for t in values) == sorted(budget._value_text(e) for e in effects)
    # nothing leaves the axes or the figure, and no two texts overlap
    inside = ax.get_window_extent(renderer)
    boxes = [t.get_window_extent(renderer) for t in ax.texts]
    for box in boxes:
        assert inside.x0 <= box.x0 and box.x1 <= inside.x1
    for i, a in enumerate(boxes):
        assert not any(a.overlaps(b) for b in boxes[i + 1 :])
    whole = figure.bbox
    for item in [*ax.get_yticklabels(), ax.title, ax.xaxis.label]:
        box = item.get_window_extent(renderer)
        assert whole.x0 <= box.x0 and box.x1 <= whole.x1 and box.y1 <= whole.y1
    assert ax.get_xlim()[0] <= -decade() and ax.get_xlim()[1] >= decade()
    plt.close(figure)


def test_budget_plot_upper_axis_in_powers_of_ten_or_pKa(empty_budget):
    import matplotlib

    matplotlib.use("agg")
    import matplotlib.pyplot as plt

    from thermolab.reaction import decade

    budget.add("a", -2 * decade())
    for pKa, label, sign in [(False, "factor in K", -1), (True, "error in pKa units", 1)]:
        ax = budget.plot(pKa=pKa)
        ax.figure.canvas.draw()
        top = ax.child_axes[0]
        assert top.get_xlabel() == label
        # a higher Delta G lowers K by powers of ten and raises the pKa
        expected = sorted(sign * x / decade() for x in ax.get_xlim())
        assert sorted(top.get_xlim()) == pytest.approx(expected)
    assert budget._power_of_ten(2.0) == "$10^{2}$" and budget._power_of_ten(0.5) == ""
    plt.close("all")


# ---- build tool ------------------------------------------------------------


def build(tmp_path, monkeypatch, source):
    (tmp_path / "notebook-sources").mkdir()
    path = tmp_path / "notebook-sources" / "07_test.py"
    path.write_text(source)
    monkeypatch.setattr(build_notebooks, "ROOT", tmp_path)
    return build_notebooks.build(path)


GOOD = """# %% [markdown]
# # Part 7
#
# ### Exercise: Squares

# %%
import thermolab as tl

x = 3
# HINT: first hint
# HINT: second hint
square = x**2  # BLANK
print(f"{square:.1f}")

# %% [markdown] answer
# Nine, with $x^2$.
"""


def test_build_numbers_exercises_and_adds_hints(tmp_path, monkeypatch):
    entries = build(tmp_path, monkeypatch, GOOD)
    assert entries["7.1"]["hints"] == ["first hint", "second hint"]
    assert "square = x**2" in entries["7.1"]["solution"]
    import nbformat

    student = nbformat.read(tmp_path / "notebooks" / "07_test.ipynb", 4).cells
    assert "### Exercise 7.1: Squares" in student[0].source
    assert "square = ...  # TODO" in student[1].source
    assert student[2].cell_type == "markdown"
    assert student[3].source.startswith(":::{dropdown} Answer\n")
    solved = nbformat.read(tmp_path / "build" / "solutions" / "07_test.ipynb", 4).cells
    assert len(solved) == 3 and ":open:" in solved[2].source
    assert all("Hint" not in cell.source for cell in solved)


def test_hints_and_solution_are_nested_dropdowns(tmp_path, monkeypatch):
    build(
        tmp_path,
        monkeypatch,
        GOOD.replace("x = 3\n", 'x = 3\nnote = """\n:::: a line that looks like a fence\n"""\n'),
    )
    import nbformat

    text = nbformat.read(tmp_path / "notebooks" / "07_test.ipynb", 4).cells[2].source
    lines = text.splitlines()
    titles = [line for line in lines if "{dropdown}" in line]
    assert [t.split("} ")[1] for t in titles] == [
        "Hint 1 for exercise 7.1",
        "Hint 2 for exercise 7.1",
        "Solution of exercise 7.1",
    ]
    # each fence is longer than the one inside it and closes in reverse order
    opening = [len(t) - len(t.lstrip(":")) for t in titles]
    assert opening == [7, 6, 5]  # the solution contains a line '::::'
    closing = [len(line) for line in lines if line and set(line) == {":"}][-3:]
    assert closing == opening[::-1]
    assert "```python\nimport thermolab as tl" in text and "square = x**2" in text
    assert "# HINT" not in text and "# BLANK" not in text


@pytest.mark.parametrize(
    "change, message",
    [
        (("### Exercise: Squares", "### Squares"), "outside an exercise"),
        (("### Exercise: Squares", "### Exercise 7.2: Squares"), "should carry the number 7.1"),
        (("### Exercise: Squares", "### 6.1 Squares"), "starts with a number"),
        (("### Exercise: Squares", "### Exercise · Squares"), "centre dot"),
        (("# HINT: first hint\n# HINT: second hint\n", ""), "no '# HINT:' line"),
    ],
)
def test_build_rejects_inconsistent_sources(tmp_path, monkeypatch, change, message):
    with pytest.raises(build_notebooks.BuildError, match=message):
        build(tmp_path, monkeypatch, GOOD.replace(*change))


def test_build_rejects_exercise_without_cell(tmp_path, monkeypatch):
    source = GOOD.replace(
        "# ### Exercise: Squares", "# ### Exercise: Empty\n#\n# ### Exercise: Squares"
    )
    with pytest.raises(build_notebooks.BuildError, match="7.1 .Empty. has no exercise cell"):
        build(tmp_path, monkeypatch, source)


@pytest.fixture(scope="module")
def shell():
    pytest.importorskip("IPython")
    from IPython.testing.globalipapp import start_ipython

    shell = start_ipython()
    exercises.install_todo_note()
    shell.run_cell(
        "import numpy as np\nimport thermolab as tl\nfrom thermolab.constants import K_B, N_A"
    )
    return shell


def run(shell, capsys, code: str) -> str:
    shell.run_cell(code)
    captured = capsys.readouterr()
    return captured.out + captured.err


def test_todo_note_only_for_the_three_dots(shell, capsys):
    out = run(shell, capsys, "x = ...  # TODO\nprint(f'{x:.2f}')")
    assert "unfinished exercise: a line with" in out
    out = run(shell, capsys, "x.table()")
    assert "still holds ..." in out
    # a wrong name in a cell that still has a TODO line: the name is to blame, not the dots
    out = run(shell, capsys, "a = k_B * 2\nb = ...  # TODO\nprint(f'{b:.2f}')")
    assert "unfinished" not in out
    assert "Did you mean K_B?" in out


def test_name_note_puts_spelling_first(shell, capsys):
    out = run(shell, capsys, "undefined_name_123")
    assert "Python does not know the name 'undefined_name_123'" in out
    assert out.index("spelling") < out.index("Restart Kernel and Run up to Selected Cell")
    assert "Did you mean np.sqrt?" in run(shell, capsys, "sqrt(2.0)")
    assert "Did you mean np.log?" in run(shell, capsys, "ln(2.0)")
    assert "Did you mean N_A?" in run(shell, capsys, "N * K_B")
    assert 'written in quotes: "C"' in run(shell, capsys, "my_smiles = C=C")


def test_syntax_error_looks_as_in_plain_ipython(shell, capsys):
    out = run(shell, capsys, "x = 3 4")
    assert "interactiveshell.py" not in out and "compilerop.py" not in out
    assert "SyntaxError" in out and "Python could not read this line" in out
    out = run(shell, capsys, "NkT = ... N_A * K_B  # TODO")
    assert "Delete them" in out


@pytest.mark.parametrize(
    "code, note",
    [
        ("10.0^3", "written with ** in Python"),
        ("T = 298,15\nN_A * K_B * T", "with a point in Python"),
        ("R = 8.314\nR (2.0 + 1.0)", "Write * between a"),
        ("np.prod * 2.0", "without calling it"),
        ("print(f'{np.ones(3):.2f}')", "array of several numbers"),
        ("np.ln(2.0)", "Did you mean .log?"),
        ("tl.molecule.from_smiles('O')", "Did you mean Molecule?"),
    ],
)
def test_notes_for_common_slips(shell, capsys, code, note):
    assert note in run(shell, capsys, code)


def test_input_errors_are_shown_without_package_frames(shell, capsys):
    out = run(shell, capsys, "tl.thermochemistry(tl.Molecule.from_smiles('O'), Sigma=1)")
    assert "Did you mean sigma?" in out
    assert "_options.py" not in out and "rrho.py" not in out
    out = run(shell, capsys, "tl.Molecule.from_smiles('CO2')")
    assert "is not a valid SMILES string" in out and "molecule.py" not in out


def test_no_note_where_none_fits(shell, capsys):
    out = run(shell, capsys, "1 / 0")
    assert "ZeroDivisionError" in out
    assert "unfinished" not in out and "Restart" not in out and "Python could not" not in out


def test_help_button_is_gone():
    assert not hasattr(tl, "help")


def test_unknown_options_are_named(capsys):
    from thermolab.engines.base import Result

    water = tl.Molecule.from_xyz("O 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0", name="water")
    result = Result(water, -5.0, [1600.0, 3650.0, 3750.0])
    for wrong in ("symmetry_number", "Sigma", "σ"):
        with pytest.raises(TypeError, match=f"no option '{wrong}'. Did you mean sigma"):
            tl.thermochemistry(result, **{wrong: 1})
    with pytest.raises(TypeError, match="one value without a name"):
        tl.thermochemistry(result, 1)
    with pytest.raises(TypeError, match="not a tl.Molecule"):
        tl.thermochemistry(water)
    with pytest.raises(TypeError, match="Did you mean solvent"):
        tl.optfreq(water, solvant="water")
    assert tl.thermochemistry(result, sigma=1).S > tl.thermochemistry(result).S


def test_invalid_smiles_is_explained():
    with pytest.raises(ValueError, match="'CO2' is not a valid SMILES string"):
        tl.Molecule.from_smiles("CO2")
    with pytest.raises(ValueError, match="without quotes"):
        tl.Molecule.from_smiles("my_smiles")
    with pytest.raises(ValueError, match="zero"):
        tl.optfreq("0=C=0")


def test_difference_of_two_results_is_rounded_after_subtraction():
    from thermolab.engines.base import Result

    water = tl.Molecule.from_xyz("O 0 0 0\nH 0.76 0.59 0\nH -0.76 0.59 0", name="water")
    heavy = water.with_masses({1: 2.014102, 2: 2.014102}, name="D2O")
    a = tl.thermochemistry(Result(heavy, -5.0, [1178.0, 2671.0, 2788.0]))
    b = tl.thermochemistry(Result(water, -5.0, [1600.0, 3650.0, 3750.0]))
    difference = a - b
    assert difference.index.name == "D2O − water"
    assert list(difference.index) == list(b.table().index)
    assert difference.loc["total", "G / kJ/mol"] == round(a.G - b.G, 2)
    assert a.table().index.name == "D2O"


def test_budget_shows_readable_factors_and_full_notes(empty_budget):
    long_note = "nearly free rotor; ethane and methanol: below 1 kJ/mol each"
    budget.add("small", 0.6, note=long_note)
    budget.add("large", -190.0)
    frame = budget.table()
    assert frame["factor in K"].tolist() == ["1.27", "1.9e33"]
    assert long_note in frame._repr_html_() and long_note in repr(frame)
    assert budget.table(digits=None).loc["small", "factor in K"] == pytest.approx(1.274, abs=1e-3)


@pytest.mark.parametrize(
    "code, note",
    [
        ("def f(x):\nreturn x", "start with four spaces"),
        ("def f(x):\n    y = x\n   return y", "start with four spaces"),
        ("R_unknown = 1\nHARTREE_KJ_PER_MOL * 2", "has not imported yet"),
        ("T0 = 298.15\nT = 1\ndel T\nT * 2", "Did you mean T0?"),
        ("a = np.zeros(3)\nclass R_: modes = a\nR_.modes(0)", "square brackets"),
        ("class R_: frequencies = None\nnp.round(R_.frequencies)", "tl.optfreq"),
        (
            "class Th_:\n    def mode_table(self): pass\nTh_().modes()",
            "Did you mean .mode_table()?",
        ),
    ],
)
def test_notes_for_slips_in_later_parts(shell, capsys, code, note):
    assert note in run(shell, capsys, code)


def test_notes_for_dictionaries_and_conditions(shell, capsys):
    out = run(shell, capsys, 'species = {"H2O": 1, "H3O+": 2}\nspecies["H3O"]')
    assert 'Its entries are: "H2O", "H3O+"' in out
    out = run(shell, capsys, "nu = np.array([-5.0, 50.0, 500.0])\nnp.sum(nu > 0 & nu < 100)")
    assert "(nu > 0) & (nu < 100)" in out
    assert "(nu > 0) & (nu < 100)" in run(shell, capsys, "np.sum(0 < nu < 100)")


# ---- estimates and sliders --------------------------------------------------


def test_estimates_have_their_own_file(tmp_path, monkeypatch):
    import importlib

    estimates = importlib.import_module("thermolab.estimates")

    monkeypatch.delenv("THERMOLAB_ESTIMATES", raising=False)
    monkeypatch.setenv("THERMOLAB_CACHE", str(tmp_path / "cache"))
    assert estimates._path() == tmp_path / "cache" / "estimates.json"
    monkeypatch.setenv("THERMOLAB_ESTIMATES", str(tmp_path / "mine.json"))
    assert estimates._path() == tmp_path / "mine.json"


def test_first_estimate_counts(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("THERMOLAB_ESTIMATES", str(tmp_path / "estimates.json"))
    tl.estimate("barrier", None, 12.0, "kJ/mol")
    out = capsys.readouterr().out
    assert "in place of None" in out and "3 points within 10 % of the result" in out
    assert "12" not in out  # nothing revealed
    tl.estimate("barrier", None, 12.0, "kJ/mol", tolerance=8)
    assert "within 8 kJ/mol of the result, 2 within 16 kJ/mol" in capsys.readouterr().out
    assert tl.estimates().empty
    tl.estimate("barrier", 10, 12.0, "kJ/mol")
    assert "result 12 kJ/mol, your estimate 10 kJ/mol" in capsys.readouterr().out
    tl.estimate("barrier", 12.0, 12.0, "kJ/mol")
    out = capsys.readouterr().out
    assert "your first estimate, 10 kJ/mol, counts" in out and "2 of 3" in out
    tl.estimate("barrier", 12.0, 10.0, "kJ/mol")  # the calculation was corrected
    assert "3 of 3" in capsys.readouterr().out


def test_sliders_replace_the_picture_in_place(shell, capsys):
    shell.run_cell(
        "import matplotlib; matplotlib.use('agg')\n"
        "from thermolab import viz\n"
        "import ipywidgets, IPython.display\n"
        "boxes = []\n"
        "IPython.display.display = boxes.append\n"
        "@viz.sliders(x=(0.0, 3.0, 0.5))\n"
        "def show(x=1.0):\n"
        "    import matplotlib.pyplot as plt\n"
        "    print(f'x = {x}')\n"
        "    plt.subplots()[1].plot([0, x])\n"
    )
    slider, text, picture, other = shell.user_ns["boxes"][0].children
    first = bytes(picture.value)
    assert "x = 1.0" in text.value and first.startswith(b"\x89PNG")
    slider.value = 2.0
    assert "x = 2.0" in text.value and bytes(picture.value) != first
    assert other.outputs == ()


def test_menu_of_structures_and_slider_of_modes(shell, capsys):
    shell.run_cell(
        "import numpy as np, thermolab as tl\n"
        "from types import SimpleNamespace\n"
        "import ipywidgets, IPython.display\n"
        "boxes = []\n"
        "IPython.display.display = boxes.append\n"
        "water = tl.Molecule.from_smiles('O')\n"
        "tl.viz.view({'first': water, 'second': water})\n"
        "result = SimpleNamespace(molecule=water, frequencies=np.array([-50.0, 1600.0]), modes=np.ones((2, 3, 3)))\n"
        "tl.viz.modes(result)\n"
    )
    # showing a structure calls display as well; the two boxes are the widgets
    menu, modes = [b for b in shell.user_ns["boxes"] if hasattr(b, "children")]
    assert menu.children[0].options == ("first", "second")
    slider, text = modes.children[:2]
    assert "50i cm⁻¹ (imaginary)" in text.value
    slider.value = 1
    assert "mode 1: 1600 cm⁻¹" in text.value
    with pytest.raises(Exception, match="needs a result with frequencies"):
        shell.user_ns["tl"].viz.modes(shell.user_ns["water"])
