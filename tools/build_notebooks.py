"""Build the student notebooks and the solved notebooks from ``notebook-sources/*.py``.

    pixi run build

Student notebooks go to ``notebooks/``, solved ones to ``solutions/``.

Source format: Python files with ``# %%`` code cells and ``# %% [markdown]``
text cells (lines prefixed with ``# ``).

* Code between ``# BEGIN SOLUTION`` and ``# END SOLUTION`` is replaced by a
  ``...  # TODO`` line in the student version. ``# HINT: text`` lines inside
  the block become the hint of that exercise. Hints and solutions go to
  ``src/thermolab/data/`` (for ``tl.hint`` and ``tl.solution``).
* A cell whose header carries ``solution`` (``# %% [markdown] solution``)
  appears only in the solved version.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent


KERNEL = {"display_name": "Python (thermolab)", "language": "python", "name": "thermolab"}


def cells(text: str):
    """Yield (kind, solution_only, source) for each cell of a percent-format file."""
    parts = re.split(r"^# %%(.*)$", text, flags=re.MULTILINE)
    for header, body in zip(parts[1::2], parts[2::2]):
        body = body.strip("\n")
        if not body.strip():
            continue
        markdown = "[markdown]" in header
        if markdown:
            body = "\n".join(re.sub(r"^# ?", "", line) for line in body.splitlines())
        yield ("markdown" if markdown else "code"), "solution" in header, body


SOLUTION = re.compile(
    r"^([ \t]*)# BEGIN SOLUTION\n(.*?)^[ \t]*# END SOLUTION$", re.MULTILINE | re.DOTALL
)
HINT = re.compile(r"^[ \t]*# HINT: (.*)\n", re.MULTILINE)


class Exercises:
    """Numbers the exercises of one notebook and collects hints and solutions."""

    def __init__(self, part: int):
        self.part = part
        self.count = 0
        self.entries: dict[str, dict[str, str]] = {}

    def strip(self, source: str, following: str = "") -> str:
        """Student version: each solution becomes a TODO line that names its hint.

        Names that the solution defines at the top level and that later code
        (``following``: the rest of the notebook) uses are listed above the TODO.
        """

        def stub(match):
            self.count += 1
            key = f"{self.part}.{self.count}"
            indent, body = match.group(1), match.group(2)
            hints = HINT.findall(body)
            code = HINT.sub("", body)
            lines = [
                line[len(indent) :] if line.startswith(indent) else line
                for line in code.splitlines()
            ]
            self.entries[key] = {"hint": " ".join(hints), "solution": "\n".join(lines).rstrip()}
            todo = f'{indent}...  # TODO  (exercise {key}; help: tl.hint("{key}"))'
            if indent:  # inside a function: its names are local
                return todo
            later = source[match.end() :] + "\n" + following
            defined = []
            for line in lines:
                found = re.match(r"(?:def\s+(\w+)|([A-Za-z_][\w, ]*?)\s*=(?!=))", line)
                if found:
                    defined += [found.group(1)] if found.group(1) else found.group(2).split(",")
            expected = [n.strip() for n in defined if re.search(rf"\b{n.strip()}\b", later)]
            expected = list(dict.fromkeys(expected))
            if not expected:
                return todo
            return f"# The cells below expect: {', '.join(expected)}\n{todo}"

        return SOLUTION.sub(stub, source)


def unmark(source: str) -> str:
    source = HINT.sub("", source)
    return re.sub(r"^[ \t]*# (BEGIN|END) SOLUTION\n?", "", source, flags=re.MULTILINE)


def build(path: Path) -> dict:
    exercises = Exercises(int(path.stem[:2]))
    parsed = list(cells(path.read_text()))
    for target_folder, student in ((ROOT / "notebooks", True), (ROOT / "solutions", False)):
        notebook = nbformat.v4.new_notebook()
        notebook.metadata["kernelspec"] = KERNEL
        notebook.metadata["language_info"] = {"name": "python"}
        for position, (kind, solution_only, source) in enumerate(parsed):
            if solution_only and student:
                continue
            if kind == "markdown":
                notebook.cells.append(nbformat.v4.new_markdown_cell(source))
            elif student:
                following = "\n".join(s for k, _, s in parsed[position + 1 :] if k == "code")
                notebook.cells.append(nbformat.v4.new_code_cell(exercises.strip(source, following)))
            else:
                notebook.cells.append(nbformat.v4.new_code_cell(unmark(source)))
        for index, cell in enumerate(notebook.cells):
            cell["id"] = f"{path.stem[:2]}-{index:03d}"
        target = target_folder / f"{path.stem}.ipynb"
        target.parent.mkdir(exist_ok=True)
        nbformat.write(notebook, target)
    return exercises.entries


def main() -> None:
    entries = {}
    for path in sorted((ROOT / "notebook-sources").glob("*.py")):
        entries.update(build(path))
        print(f"built {path.stem}")
    data = ROOT / "src" / "thermolab" / "data"
    for name, field in (("hints.json", "hint"), ("solutions.json", "solution")):
        content = {key: entry[field] for key, entry in entries.items()}
        (data / name).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
