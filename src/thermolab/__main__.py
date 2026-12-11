"""``python -m thermolab``: check that the installation works."""

from __future__ import annotations

import os
import platform
import sys
import time
import warnings


def main() -> int:
    import thermolab as tl
    from thermolab.engines.base import EngineError, available_cores, find_program

    print(
        f"thermolab {tl.__version__}, Python {platform.python_version()}, {platform.system()} {platform.machine()}"
    )
    print(
        f"cores: {available_cores()}, threads per calculation: {os.environ.get('OMP_NUM_THREADS', '2')}"
    )
    ok = True
    for program in ("xtb", "crest"):
        try:
            print(f"  {program:8s} {find_program(program)}")
        except EngineError:
            print(f"  {program:8s} MISSING")
            ok = ok and program != "xtb"
    for module in ("pyscf", "rdkit", "cclib", "py3Dmol", "ipywidgets", "matplotlib", "pandas"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                version = getattr(__import__(module), "__version__", "")
            print(f"  {module:10s} {version}")
        except ImportError:
            print(f"  {module:10s} MISSING")
            ok = False
    if not ok:
        print("Installation incomplete.")
        return 1

    start = time.time()
    result = tl.optfreq("O", cache=False)
    th = tl.thermochemistry(result)
    print(
        f"water with {result.level}: G - E_el = {th.G_thermal:.2f} kJ/mol ({time.time() - start:.1f} s)"
    )
    start = time.time()
    ensemble = tl.conformers("CCCC", cache=False)
    print(f"butane: {len(ensemble)} conformers ({time.time() - start:.1f} s)")
    good = abs(th.G_thermal - 6.6) < 1.0 and len(ensemble) == 2
    print("All good." if good else "Unexpected numbers: please report this output.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
