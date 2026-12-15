"""Help for the workshop exercises: hints first, then one possible solution.

Each exercise has an id ``part.number`` that appears in its heading
("Exercise 1.3 · Symmetry number") and in its ``# TODO`` lines.

* ``tl.help("1.3")`` shows buttons: first the hints, one at a time, then the solution.
* ``tl.hint("1.3")`` prints the first hint, ``tl.hint("1.3", 2)`` the second.
* ``tl.solution("1.3")`` prints the complete solved cell.

The texts are generated from the notebook sources (``tools/build_notebooks.py``)
and stored in ``data/exercises.json``.
"""

from __future__ import annotations

import builtins
import difflib
import json
import linecache
import re
import sys
import textwrap
import traceback
import types
from pathlib import Path

from . import _options

DATA = Path(__file__).parent / "data" / "exercises.json"


def _entries() -> dict:
    return json.loads(DATA.read_text()) if DATA.exists() else {}


def _wrap(text: str) -> str:
    return textwrap.fill(text, width=90)


def _key(exercise) -> str:
    return str(exercise).strip().removeprefix("Exercise").strip()


def _unknown(key: str) -> str:
    entries = _entries()
    part = key.split(".")[0]
    same_part = [f"  {k}  {e['title']}" for k, e in entries.items() if k.split(".")[0] == part]
    lines = [
        f'There is no exercise "{key}". Exercise numbers are written in the exercise '
        'headings, e.g. "Exercise 1.3 · Symmetry number", and in the # TODO lines. '
        'Write the number in quotes: tl.hint("1.3").'
    ]
    if same_part:
        lines += [f"The exercises of part {part}:"] + same_part
    return "\n".join(lines)


def _lookup(exercise):
    key = _key(exercise)
    entry = _entries().get(key)
    if entry is None:
        print(_unknown(key))
    return key, entry


def hint(exercise, number: int = 1) -> None:
    """Print a hint for an exercise: ``tl.hint("1.3")``, the second one with ``tl.hint("1.3", 2)``."""
    key, entry = _lookup(exercise)
    if entry is None:
        return
    hints = entry["hints"]
    if not 1 <= number <= len(hints):
        print(f"Exercise {key} has {len(hints)} hint(s).")
        return
    label = "Hint" if len(hints) == 1 else f"Hint {number} of {len(hints)}"
    print(f"{label} for exercise {key} · {entry['title']}:\n{_wrap(hints[number - 1])}")
    if number < len(hints):
        print(f'\nNext hint: tl.hint("{key}", {number + 1})')
    else:
        print(f'\nThis was the last hint. tl.solution("{key}") shows a complete solution.')


def solution(exercise) -> None:
    """Print one possible solution of an exercise: the complete solved cell."""
    key, entry = _lookup(exercise)
    if entry is None:
        return
    print(f"# Exercise {key} · {entry['title']}: one possible solution (the complete cell).")
    print("# To skip the exercise, copy this code into the exercise cell and run it.\n")
    print(entry["solution"])


USAGE = (
    'tl.help("1.3") shows the hints and then the solution of exercise 1.3; the number '
    "stands in the heading of the exercise and in its # TODO lines. For the description of "
    "a function, write a question mark after its name and run the cell: tl.thermochemistry?"
)


def help(exercise=None) -> None:  # noqa: A001 - tl.help is meant to shadow the builtin
    """Buttons for the hints and the solution of an exercise: ``tl.help("1.3")``.

    Anything else than an exercise number is passed on to Python's ``help``.
    """
    if exercise is None:
        print(_wrap(USAGE))
        return
    if not isinstance(exercise, (str, int, float)) or isinstance(exercise, bool):
        builtins.help(exercise)
        return
    key, entry = _lookup(exercise)
    if entry is None:
        return
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except ImportError:
        hint(key)
        return

    hints = entry["hints"]
    output = widgets.Output()
    button = widgets.Button(description="Show a hint", icon="lightbulb-o")
    button.layout.width = "auto"
    state = {"shown": 0}

    def show(_):
        state["shown"] += 1
        output.clear_output()
        with output:
            for number, text in enumerate(hints[: state["shown"]], 1):
                print(_wrap(("Hint: " if len(hints) == 1 else f"Hint {number}: ") + text) + "\n")
            if state["shown"] > len(hints):
                solution(key)
        if state["shown"] < len(hints):
            button.description = "Show the next hint"
        elif state["shown"] == len(hints):
            button.description = "Show the solution"
        else:
            button.disabled = True
            button.description = "Solution shown"

    button.on_click(show)
    display(widgets.VBox([button, output]))


# ---- notes below error messages in a notebook -------------------------------

TODO_NOTE = (
    "This cell still contains an unfinished exercise: a line with ...  # TODO. "
    "The error above comes from the three dots, which stand in for your code. "
    "Replace them and run the cell again."
)
ELLIPSIS_NOTE = (
    "A name used in this cell still holds ... (the three dots) from an unfinished exercise "
    "above. Finish that exercise, run its cell, then run this cell again."
)
DOTS_SYNTAX_NOTE = (
    "This line still contains the three dots ... next to your code. Delete them: "
    "the line should read  name = your code."
)
SYNTAX_NOTE = (
    "Python could not read this line. Check: * between all factors; parentheses and "
    'quotes in pairs; text such as a SMILES string in quotes ("O=C=O"); a decimal point, '
    "not a comma."
)
INDENT_NOTE = (
    "Python could not read the indentation of this cell. The lines inside a function "
    "(below its def line) start with four spaces, exactly under the line above; all other "
    "lines start at the left margin."
)
POWER_NOTE = "Powers are written with ** in Python: 10**3, not 10^3."
COMMA_NOTE = (
    "Decimal numbers are written with a point in Python: 298.15, not 298,15. "
    "A comma separates two values."
)
CALL_NOTE = (
    "Python read a number followed by ( as a function call. Write * between a "
    "factor and a parenthesis: R * (...), not R (...)."
)
UNCALLED_NOTE = (
    "A function was used without calling it. A call needs parentheses: "
    "d2o_thermo.table(), np.prod(factors)."
)
MODES_CALL_NOTE = (
    ".modes of a calculation result holds the displacements of the atoms in each mode and "
    "is used with square brackets: nh3_saddle.modes[0]. The table of the modes belongs to "
    "a thermochemistry: tl.thermochemistry(nh3_saddle).mode_table()."
)
NO_FREQUENCIES_NOTE = (
    "A value here is None: the calculation result has no frequencies. tl.optimize and "
    "tl.singlepoint compute no frequencies; tl.optfreq optimises and computes them."
)
ARRAY_FORMAT_NOTE = (
    "The value printed here is an array of several numbers, not one number. "
    "Check the line that computes it; np.prod or np.sum may be missing."
)

# Names a student may plausibly write for a name of the notebooks.
NAME_ALIASES = {
    "ln": "np.log",
    "log": "np.log",
    "exp": "np.exp",
    "sqrt": "np.sqrt",
    "pi": "np.pi",
    "π": "np.pi",
    "prod": "np.prod",
    "Λ": "wavelength",
    "σ": "sigma",
    "N": "N_A",
    "T": "T0",
    "T0": "T",
    "from_smiles": "tl.Molecule.from_smiles",
}
HIDDEN = {"In", "Out", "exit", "quit", "get_ipython", "open"}


def _wrap_note(text: str) -> str:
    return "\n" + _wrap(text)


def _cell_source(shell, tb) -> str:
    """Source of the notebook cell in which the error occurred."""
    try:
        cells = getattr(shell.compile, "_filename_map", {})
        for frame in traceback.extract_tb(tb):
            if frame.filename in cells:
                return "".join(linecache.getlines(frame.filename))
        return shell.user_ns.get("In", [""])[-1]
    except Exception:  # noqa: BLE001 - the note is optional
        return ""


def _cell_line(shell, tb) -> str:
    """The last line of a notebook cell in the traceback (the line that failed)."""
    cells = getattr(shell.compile, "_filename_map", {})
    lines = [frame.line or "" for frame in traceback.extract_tb(tb) if frame.filename in cells]
    return lines[-1] if lines else ""


def _available(shell, name: str) -> bool:
    """Whether a dotted name such as ``np.log`` or ``wavelength`` exists in the notebook."""
    head, *rest = name.split(".")
    if head not in shell.user_ns:
        return False
    value = shell.user_ns[head]
    for part in rest:
        if not hasattr(value, part):
            return False
        value = getattr(value, part)
    return True


def _name_suggestion(shell, name: str) -> str | None:
    known = [n for n in shell.user_ns if not n.startswith("_") and n not in HIDDEN]
    for candidate in known:
        if candidate.lower() == name.lower():
            return candidate
    alias = NAME_ALIASES.get(name)
    if alias and _available(shell, alias):
        return alias
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.75)
    if close:
        return close[0]
    module = shell.user_ns.get("np")
    if module is not None and hasattr(module, name):
        return f"np.{name}"
    return None


def _case(name: str, close: str) -> str:
    """A remark on capitalisation if the suggestion differs from the name only in case."""
    if close.rpartition(".")[2].lower() == name.lower():
        return " Python distinguishes capital and small letters."
    return ""


def _constant(name: str) -> str | None:
    """The name of a constant of thermolab.constants that ``name`` means, if any."""
    from . import constants

    known = [n for n in dir(constants) if n.isupper()]
    for candidate in known:
        if candidate.lower() == name.lower():
            return candidate
    return None


def _name_note(shell, value) -> str:
    name = getattr(value, "name", None)
    if not name:
        return ""
    constant = _constant(name)
    if constant and constant not in shell.user_ns:
        return (
            f"Python does not know the name '{name}'. {constant} is a constant of ThermoLab "
            "(table in Part 0) that this notebook has not imported yet. Add it to the line "
            f"from thermolab.constants import ... in the first code cell ({constant} "
            "separated by a comma from the other names), run that cell, then this one."
        )
    close = _name_suggestion(shell, name)
    if close:
        text = f"Python does not know the name '{name}'. Did you mean {close}?" + _case(name, close)
    else:
        text = (
            f"Python does not know the name '{name}'. Check its spelling and "
            f'capitalisation. Text, such as a SMILES string, is written in quotes: "{name}".'
        )
    return text + (
        f" If '{name}' is defined in a cell above, run that cell first, or run all cells "
        "above this one: Kernel → Restart Kernel and Run up to Selected Cell."
    )


def _attribute_note(value) -> str:
    name, obj = getattr(value, "name", None), getattr(value, "obj", None)
    if not name or obj is None:
        return ""
    if name == "modes" and hasattr(obj, "mode_table"):
        return (
            "Did you mean .mode_table()? It returns the table of the modes of a "
            "thermochemistry. .modes, the displacements of the atoms, belongs to a "
            "calculation result."
        )
    if name == "mode_table" and hasattr(obj, "frequencies"):
        return (
            "mode_table() belongs to a thermochemistry, not to a calculation result: "
            "tl.thermochemistry(result).mode_table(). The .modes of a calculation result "
            "are the displacements of the atoms in each mode."
        )
    known = [n for n in dir(obj) if not n.startswith("_")]
    close = _options.suggestion(name, known)
    if name == "ln" and "log" in known:
        close = "log"
    if close is None and isinstance(obj, types.ModuleType) and "." in obj.__name__:
        # tl.molecule (the module) instead of tl.Molecule (the class)
        package = sys.modules.get(obj.__name__.rpartition(".")[0])
        short = obj.__name__.rpartition(".")[2]
        for candidate in dir(package):
            if candidate.lower() == short and candidate != short:
                return f"Did you mean {candidate}? Python distinguishes capital and small letters."
    if close is None:
        return ""
    return f"Did you mean .{close}?" + _case(name, close)


COMPARISON_NOTE = (
    "Two conditions on an array are joined with &, and each condition stands in its own "
    "parentheses: (nu > 0) & (nu < 100). Python reads neither 0 < nu < 100 nor "
    "nu > 0 & nu < 100 as intended."
)


def _key_note(shell, value, line: str) -> str:
    """The keys of the dictionary in the failing line, if it can be found."""
    key = value.args[0] if value.args else None
    if not isinstance(key, str):
        return ""
    for name in re.findall(r"([A-Za-z_]\w*)\s*\[", line):
        table = shell.user_ns.get(name)
        if isinstance(table, dict) and key not in table:
            keys = ", ".join(f'"{k}"' for k in table)
            return (
                f'The dictionary {name} has no entry "{key}". Its entries are: {keys}. '
                "Write the name in square brackets exactly as listed, in quotes."
            )
    return ""


def _note(shell, etype, value, tb) -> str:
    """A short explanation for the errors that novices meet most; empty if none fits."""
    message = str(value)
    if issubclass(etype, IndentationError):
        return INDENT_NOTE
    if issubclass(etype, SyntaxError):
        text = value.text or ""
        return DOTS_SYNTAX_NOTE if "..." in text else SYNTAX_NOTE
    if "ellipsis" in message.lower():
        source = _cell_source(shell, tb)
        return TODO_NOTE if "# TODO" in source and "..." in source else ELLIPSIS_NOTE
    if issubclass(etype, NameError):
        return _name_note(shell, value)
    line = _cell_line(shell, tb)
    if "NoneType" in message and "frequencies" in line:
        return NO_FREQUENCIES_NOTE
    if issubclass(etype, AttributeError):
        return _attribute_note(value)
    if issubclass(etype, KeyError):
        return _key_note(shell, value, line)
    if issubclass(etype, ValueError) and "truth value of an array" in message:
        return COMPARISON_NOTE
    if "bitwise_and" in message or "bitwise_or" in message:
        return COMPARISON_NOTE
    if not issubclass(etype, TypeError):
        return ""
    if "'numpy.ndarray' object is not callable" in message and ".modes(" in line:
        return MODES_CALL_NOTE
    if "for ^" in message or "bitwise_xor" in message:
        return POWER_NOTE
    decimal_comma = re.search(r"\d,\d", line) or re.search(r"=\s*-?\d+,\d", _cell_source(shell, tb))
    if decimal_comma and ("sequence" in message or "tuple" in message):
        return COMMA_NOTE
    if re.search(r"'(int|float|numpy\.float64)' object is not callable", message):
        return CALL_NOTE
    if any(
        word in message for word in ("'method'", "'function'", "builtin_function", "Dispatcher")
    ):
        return UNCALLED_NOTE
    if "numpy.ndarray.__format__" in message:
        return ARRAY_FORMAT_NOTE
    return ""


def _cell_frames(shell, tb):
    """The traceback up to the last frame in a notebook cell (the frames below are cut)."""
    cells = getattr(shell.compile, "_filename_map", {})
    last, current = None, tb
    while current is not None:
        if current.tb_frame.f_code.co_filename in cells:
            last = current
        current = current.tb_next
    if last is not None:
        last.tb_next = None
    return tb


def _is_cell_syntax_error(shell, etype, value) -> bool:
    """A syntax error in the cell itself (rather than in a file the cell imports)."""
    cells = getattr(shell.compile, "_filename_map", {})
    return issubclass(etype, SyntaxError) and getattr(value, "filename", None) in cells


def _note_unfinished(shell, etype, value, tb, tb_offset=None):
    """IPython error handler: the usual error message, plus a note for common mistakes."""
    if _is_cell_syntax_error(shell, etype, value):
        # as IPython shows it, without its own frames
        getattr(shell, "_thermolab_showsyntaxerror", shell.showsyntaxerror)()
    elif isinstance(value, _options.InputError):
        # the message says what to change; the frames inside ThermoLab do not help
        shell.showtraceback(
            (etype, value, _cell_frames(shell, tb)), tb_offset=tb_offset, running_compiled_code=True
        )
    else:
        shell.showtraceback((etype, value, tb), tb_offset=tb_offset, running_compiled_code=True)
    try:
        note = _note(shell, etype, value, tb)
    except Exception:  # noqa: BLE001 - the note is optional; the error is already shown
        note = ""
    if note:
        print(_wrap_note(note))
    return []


def install_todo_note() -> None:
    """In a notebook, explain errors that come from unfinished exercises and common slips."""
    try:
        from IPython import get_ipython
    except ImportError:
        return
    shell = get_ipython()
    if shell is not None:
        shell.set_custom_exc((Exception,), _note_unfinished)
        _note_indentation(shell)


def _note_indentation(shell) -> None:
    """A note below indentation errors that IPython finds before running a cell.

    Such errors (e.g. "unindent does not match any outer indentation level") come
    from IPython's own reading of the cell and bypass the handler above.
    """
    if hasattr(shell, "_thermolab_showsyntaxerror"):
        return
    original = shell.showsyntaxerror
    shell._thermolab_showsyntaxerror = original

    def showsyntaxerror(*args, **kwargs):
        original(*args, **kwargs)
        if isinstance(getattr(sys, "last_value", None), IndentationError):
            print(_wrap_note(INDENT_NOTE))

    shell.showsyntaxerror = showsyntaxerror
