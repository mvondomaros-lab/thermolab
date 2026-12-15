"""What every electronic-structure program has to deliver: a :class:`Result`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .._numbers import NotANumber
from ..molecule import Molecule


class EngineError(RuntimeError):
    """An external program failed or is not installed."""


@dataclass(frozen=True)
class Result(NotANumber):
    """Outcome of an electronic-structure calculation.

    Attributes
    ----------
    molecule : the geometry the numbers belong to.
    energy : electronic energy in Hartree (including any solvation model).
    frequencies : wavenumbers in 1/cm, imaginary modes negative; None without Hessian.
    modes : normal-mode displacements, shape (modes, atoms, 3); optional.
    program, method, solvent : provenance.
    extra : further program output, e.g. the program's own thermochemistry.
    """

    molecule: Molecule
    energy: float
    frequencies: np.ndarray | None = None
    modes: np.ndarray | None = None
    program: str = ""
    method: str = ""
    solvent: str | None = None
    extra: dict = field(default_factory=dict)

    _number_hint = (
        "use one of its values: .energy (electronic energy in Hartree), .frequencies or "
        ".molecule. For example (in_water.energy - in_gas.energy) * HARTREE_KJ_PER_MOL."
    )

    @property
    def name(self) -> str:
        return self.molecule.name

    @property
    def level(self) -> str:
        """Short description such as ``GFN2-xTB (xtb), ALPB(water)``."""
        text = f"{self.method} ({self.program})" if self.program else self.method
        return f"{text}, {self.solvent}" if self.solvent else text

    def to_dict(self) -> dict:
        return {
            "molecule": self.molecule.to_dict(),
            "energy": self.energy,
            "frequencies": None
            if self.frequencies is None
            else np.asarray(self.frequencies).tolist(),
            "modes": None if self.modes is None else np.round(self.modes, 6).tolist(),
            "program": self.program,
            "method": self.method,
            "solvent": self.solvent,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Result:
        return cls(
            Molecule.from_dict(data["molecule"]),
            data["energy"],
            None if data.get("frequencies") is None else np.array(data["frequencies"]),
            None if data.get("modes") is None else np.array(data["modes"]),
            data.get("program", ""),
            data.get("method", ""),
            data.get("solvent"),
            data.get("extra", {}),
        )

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict()))
        return path

    @classmethod
    def load(cls, path) -> Result:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        label = self.molecule.name or self.molecule.formula
        freq = "" if self.frequencies is None else f", {len(self.frequencies)} modes"
        return f"Result({label}, {self.level}: E = {self.energy:.6f} Eh{freq})"


def available_cores() -> int:
    """Cores this process may use (respects limits on shared machines where possible)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def find_program(name: str) -> str:
    """Absolute path of an executable, or a helpful error."""
    # Look next to the running Python first: a Jupyter kernel started from the
    # thermolab environment does not necessarily have that environment on its PATH.
    beside = Path(sys.executable).parent / name
    path = str(beside) if beside.exists() else shutil.which(name)
    if path is None:
        raise EngineError(
            f"program {name!r} not found. Start Python from the thermolab environment "
            "(`pixi run lab`) or add the program to your PATH."
        )
    return path


def run_program(
    command: list[str], files: dict[str, str], keep: str | None = None, threads: int | None = None
):
    """Run ``command`` in a fresh directory holding ``files``; return (stdout, directory).

    The directory is temporary unless ``keep`` names a place to copy it to.
    """
    workdir = Path(tempfile.mkdtemp(prefix="thermolab-"))
    for name, text in files.items():
        (workdir / name).write_text(text)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OMP_STACKSIZE", "1G")
    # Parameter files of xtb (needed by CPCM-X) live next to the environment's binaries.
    env.setdefault("XTBPATH", str(Path(sys.executable).parent.parent / "share" / "xtb"))
    if threads:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = str(threads)
    # Program output occasionally contains bytes that are no valid UTF-8; keep the rest readable.
    process = subprocess.run(
        command, cwd=workdir, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )  # fmt: skip
    (workdir / "output.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    if keep:
        shutil.copytree(workdir, keep, dirs_exist_ok=True)
    if process.returncode != 0:
        tail = "\n".join((process.stdout + process.stderr).strip().splitlines()[-15:])
        raise EngineError(f"{command[0]} failed (exit code {process.returncode}):\n{tail}")
    return process.stdout, workdir
