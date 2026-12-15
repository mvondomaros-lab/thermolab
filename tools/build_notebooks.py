"""Build the student notebooks and the solved notebooks from ``notebook-sources/*.py``.

    pixi run build

Student notebooks go to ``notebooks/``. Solved notebooks go to
``build/solutions/`` (not tracked); they exist only for ``pixi run
test-notebooks``. The hints and solutions also go to
``src/thermolab/data/exercises.json`` (read by ``tl.hint`` and ``tl.solution``,
plain-text fallbacks for viewers without MyST).

Source format: Python files with ``# %%`` code cells and ``# %% [markdown]``
text cells (lines prefixed with ``# ``).

Exercises
    A heading ``### Exercise: Title`` opens an exercise. The build numbers the
    exercises of a part in order and writes ``### Exercise 1.3: Title``. The
    next code cell with exercise markers is the exercise cell; each exercise has
    exactly one. In the exercise cell:

    * ``# BEGIN SOLUTION`` ... ``# END SOLUTION``: the student version shows one
      line ``...  # TODO`` instead (and, above it, the names
      that later cells expect from it);
    * ``name = expression  # BLANK``: the student version shows
      ``name = ...  # TODO``;
    * ``# HINT: text``: one hint per line, in the order in which they are shown.
      Hints name the idea, the function or the first step, never the code.
      They are markdown: code in backticks, math in ``$...$``.

    The student version gets one markdown cell directly below the exercise
    cell: nested MyST dropdowns "Hint 1" > "Hint 2" > "Solution", which open
    in this order. The solution is the complete solved exercise cell.

Cell flags (after the cell marker)
    * ``# %% [markdown] answer``: an answer to a question; collapsed for
      students (MyST dropdown "Answer"), open in the solved version.
      ``answer: Title`` sets another title.
    * ``# %% [markdown] solution`` (or a code cell with ``solution``): only in
      the solved version.

The build stops with an error if an exercise has no exercise cell or no hint,
if exercise markers appear outside an exercise, if an explicit number in a
heading is wrong, if a heading starts with a number (section numbers can be
mistaken for exercise numbers) or contains a centre dot.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent

SOLVED = "build/solutions"  # solved notebooks, for tests only (not tracked)
KERNEL = {"display_name": "Python (thermolab)", "language": "python", "name": "thermolab"}

SOLUTION = re.compile(
    r"^([ \t]*)# BEGIN SOLUTION\n(.*?)^[ \t]*# END SOLUTION[ \t]*$\n?", re.MULTILINE | re.DOTALL
)
HINT = re.compile(r"^[ \t]*# HINT: (.*)\n?", re.MULTILINE)
BLANK = re.compile(r"^([ \t]*)(.*?)[ \t]*# BLANK[ \t]*$", re.MULTILINE)
ASSIGNMENT = re.compile(r"^([A-Za-z_][\w.\[\]\"', ]*?)\s*=(?!=)\s*\S")
HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*$", re.MULTILINE)
EXERCISE = re.compile(r"^Exercise(?:\s+(\d+)\.(\d+))?\s*:\s*(.+)$")
MARKERS = ("# BEGIN SOLUTION", "# END SOLUTION", "# HINT:", "# BLANK")


class BuildError(Exception):
    pass


@dataclass
class Cell:
    kind: str  # "code" or "markdown"
    flags: str  # text after the cell marker, without "[markdown]"
    source: str

    @property
    def solution_only(self) -> bool:
        return re.search(r"\bsolution\b", self.flags) is not None

    @property
    def answer(self) -> str | None:
        found = re.search(r"\banswer\b(?:\s*:\s*(.+))?", self.flags)
        return None if found is None else (found.group(1) or "Answer").strip()

    @property
    def is_exercise(self) -> bool:
        return self.kind == "code" and any(marker in self.source for marker in MARKERS)


def cells(text: str) -> list[Cell]:
    """The cells of a percent-format file."""
    parts = re.split(r"^# %%(.*)$", text, flags=re.MULTILINE)
    result = []
    for header, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if not body.strip():
            continue
        markdown = "[markdown]" in header
        if markdown:
            body = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
        flags = header.replace("[markdown]", "").strip()
        result.append(Cell("markdown" if markdown else "code", flags, body))
    return result


@dataclass
class Exercise:
    key: str
    title: str
    hints: list[str] = field(default_factory=list)
    solution: str | None = None


def defined_names(lines: list[str]) -> list[str]:
    names = []
    for line in lines:
        found = re.match(r"(?:def\s+(\w+)|([A-Za-z_][\w, ]*?)\s*=(?!=))", line)
        if found:
            names += [found.group(1)] if found.group(1) else found.group(2).split(",")
    return [n.strip() for n in names]


def solved(source: str) -> str:
    """The solved version of a code cell: markers and hints removed."""
    source = HINT.sub("", source)
    source = BLANK.sub(lambda m: m.group(1) + m.group(2), source)
    return re.sub(r"^[ \t]*# (BEGIN|END) SOLUTION[ \t]*\n?", "", source, flags=re.MULTILINE)


def student(source: str, following: str) -> str:
    """The student version of an exercise cell."""
    todo = "...  # TODO"
    source = HINT.sub("", source)

    def blank(match):
        indent, code = match.group(1), match.group(2)
        assignment = ASSIGNMENT.match(code)
        if assignment is None:
            raise BuildError(f"# BLANK needs a line 'name = expression', not: {code!r}")
        return f"{indent}{assignment.group(1)} = {todo}"

    source = BLANK.sub(blank, source)

    def stub(match):
        indent, body = match.group(1), match.group(2)
        if indent:  # inside a function: its names are local
            return f"{indent}{todo}\n"
        later = source[match.end() :] + "\n" + following
        expected = [n for n in defined_names(body.splitlines()) if re.search(rf"\b{n}\b", later)]
        expected = list(dict.fromkeys(expected))
        if not expected:
            return f"{todo}\n"
        return f"# The cells below expect: {', '.join(expected)}\n{todo}\n"

    return SOLUTION.sub(stub, source).rstrip("\n")


def fence(text: str, character: str, minimum: int = 3) -> str:
    """A fence of ``character`` longer than every run of it at the start of a line of ``text``."""
    runs = re.findall(rf"^[ \t]*({re.escape(character)}+)", text, flags=re.MULTILINE)
    return character * max([minimum] + [len(run) + 1 for run in runs])


def help_markdown(exercise: Exercise) -> str:
    """The markdown cell below an exercise: nested dropdowns hint 1 > hint 2 > solution.

    Each dropdown sits inside the previous one, so they open in order. Colon
    fences grow outwards; the code fence is longer than any backtick run in the
    solution.
    """
    code = fence(exercise.solution, "`")
    body = (
        "One possible solution, the complete cell. To skip the exercise, copy it into "
        f"the exercise cell and run it.\n\n{code}python\n{exercise.solution}\n{code}"
    )
    blocks = [(f"Solution of exercise {exercise.key}", body)]
    hints = exercise.hints
    for number, text in reversed(list(enumerate(hints, 1))):
        label = "Hint" if len(hints) == 1 else f"Hint {number}"
        blocks.append((f"{label} for exercise {exercise.key}", text))
    inner = ""
    for title, text in blocks:
        content = text + ("\n\n" + inner if inner else "")
        colons = fence(content, ":")
        inner = f"{colons}{{dropdown}} {title}\n{content}\n{colons}"
    return inner


def answer_block(title: str, body: str, open_: bool) -> str:
    return f":::{{dropdown}} {title}\n" + (":open:\n" if open_ else "") + f"{body}\n:::"


def build(path: Path) -> dict[str, dict]:
    part = int(path.stem[:2])
    parsed = cells(path.read_text())
    exercises: list[Exercise] = []
    current: Exercise | None = None  # the exercise still waiting for its cell
    student_cells, solved_cells = [], []
    imported = False

    def fail(message: str) -> None:
        raise BuildError(f"{path.name}: {message}")

    def close() -> None:
        if current is not None:
            fail(f"exercise {current.key} ({current.title}) has no exercise cell")

    for position, cell in enumerate(parsed):
        if cell.kind == "markdown":
            source = cell.source

            def heading(match):
                nonlocal current
                hashes, text = match.group(1), match.group(2)
                if "·" in text:
                    fail(f"heading {text!r} contains a centre dot; use a colon")
                exercise = EXERCISE.match(text)
                if exercise is None:
                    if re.match(r"\d", text):
                        fail(f"heading {text!r} starts with a number; only exercises are numbered")
                    close()
                    return match.group(0)
                close()
                key = f"{part}.{len(exercises) + 1}"
                if exercise.group(1) and f"{exercise.group(1)}.{exercise.group(2)}" != key:
                    fail(f"heading {text!r} should carry the number {key}")
                current = Exercise(key, exercise.group(3).strip())
                exercises.append(current)
                return f"{hashes} Exercise {key}: {current.title}"

            source = HEADING.sub(heading, source)
            if cell.answer is not None:
                student_text = answer_block(cell.answer, source, open_=False)
                solved_text = answer_block(cell.answer, source, open_=True)
            else:
                student_text = solved_text = source
            if not cell.solution_only:
                student_cells.append(nbformat.v4.new_markdown_cell(student_text))
            solved_cells.append(nbformat.v4.new_markdown_cell(solved_text))
            continue

        imported = imported or "import thermolab as tl" in cell.source
        if not cell.is_exercise:
            if not cell.solution_only:
                student_cells.append(nbformat.v4.new_code_cell(cell.source))
            solved_cells.append(nbformat.v4.new_code_cell(cell.source))
            continue

        if current is None:
            fail(
                f"exercise markers outside an exercise (no '### Exercise: Title' above):\n{cell.source[:300]}"
            )
        if not imported:
            fail("an exercise comes before 'import thermolab as tl'")
        if cell.source.count("# BEGIN SOLUTION") != cell.source.count("# END SOLUTION"):
            fail(f"unbalanced BEGIN/END SOLUTION in exercise {current.key}")
        current.hints = HINT.findall(cell.source)
        if not current.hints:
            fail(f"exercise {current.key} has no '# HINT:' line")
        if not SOLUTION.search(cell.source) and not BLANK.search(cell.source):
            fail(f"exercise {current.key} has hints but nothing to solve")
        current.solution = solved(cell.source).strip("\n")
        following = "\n".join(c.source for c in parsed[position + 1 :] if c.kind == "code")
        try:
            text = student(cell.source, following)
        except BuildError as error:
            fail(f"exercise {current.key}: {error}")
        leftovers = [m for m in MARKERS if m in text]
        if leftovers:
            fail(f"exercise {current.key}: markers left in the student version: {leftovers}")
        student_cells.append(nbformat.v4.new_code_cell(text))
        student_cells.append(nbformat.v4.new_markdown_cell(help_markdown(current)))
        solved_cells.append(nbformat.v4.new_code_cell(current.solution))
        current = None
    close()

    for folder, content in (("notebooks", student_cells), (SOLVED, solved_cells)):
        notebook = nbformat.v4.new_notebook()
        notebook.metadata["kernelspec"] = KERNEL
        notebook.metadata["language_info"] = {"name": "python"}
        notebook.cells = content
        for index, cell in enumerate(notebook.cells):
            cell["id"] = f"{path.stem[:2]}-{index:03d}"
        target = ROOT / folder / f"{path.stem}.ipynb"
        target.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, target)
    return {e.key: {"title": e.title, "hints": e.hints, "solution": e.solution} for e in exercises}


def main() -> int:
    entries = {}
    try:
        for path in sorted((ROOT / "notebook-sources").glob("*.py")):
            found = build(path)
            entries.update(found)
            print(f"built {path.stem}: {len(found)} exercises")
    except BuildError as error:
        print(f"build failed: {error}", file=sys.stderr)
        return 1
    target = ROOT / "src" / "thermolab" / "data" / "exercises.json"
    target.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
