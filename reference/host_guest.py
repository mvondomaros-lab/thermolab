"""Reference data for the host-guest example: bromobenzene in CBPQT(4+) in water.

    pixi run python reference/host_guest.py

GFN2-xTB with ALPB(water). The guest is placed at the centre of the ring in
several orientations; the lowest optimised complex is kept and its harmonic
wavenumbers are computed. Results go to ``src/thermolab/data/gfn2-xtb-water/``.
"""

from __future__ import annotations

import dataclasses
import time
import warnings

import numpy as np

import thermolab as tl
from thermolab import reference
from thermolab.engines import xtb
from thermolab.engines.conformers import _random_rotation
from thermolab.molecule import Molecule

LEVEL, SOLVENT = "gfn2-xtb", "water"
HOST = "c1cc2cc[n+]1Cc1ccc(cc1)C[n+]1ccc(cc1)-c1cc[n+](cc1)Cc1ccc(cc1)C[n+]1ccc-2cc1"
GUEST = "Brc1ccccc1"


def save(result, name):
    result = dataclasses.replace(result, molecule=result.molecule.named(name))
    file = reference.path(name, LEVEL, SOLVENT)
    file.parent.mkdir(parents=True, exist_ok=True)
    result.save(file)
    print(f"{name}: E = {result.energy:.6f} Eh, lowest modes {np.round(result.frequencies[:6], 1)}")


def main() -> None:
    warnings.simplefilter("ignore")
    start = time.time()
    options = dict(solvent=SOLVENT, cache=False)
    host = tl.to_minimum(tl.optfreq(Molecule.from_smiles(HOST, name="CBPQT"), **options), **options)
    guest = tl.to_minimum(tl.optfreq(Molecule.from_smiles(GUEST, name="bromobenzene"), **options), **options)
    save(host, "CBPQT")
    save(guest, "bromobenzene")
    print(f"monomers done after {time.time() - start:.0f} s", flush=True)

    rng = np.random.default_rng(1)
    a = host.molecule.coords - host.molecule.coords.mean(axis=0)
    b0 = guest.molecule.coords - guest.molecule.coords.mean(axis=0)
    best = None
    for index in range(8):
        b = b0 @ _random_rotation(rng).T
        if np.linalg.norm(a[:, None] - b[None], axis=-1).min() < 1.2:
            continue  # atoms on top of each other
        trial = Molecule(
            host.molecule.symbols + guest.molecule.symbols,
            np.vstack([a, b]),
            charge=host.molecule.charge + guest.molecule.charge,
            masses=np.concatenate([host.molecule.masses, guest.molecule.masses]),
            name="bromobenzene@CBPQT",
        )
        try:
            optimised = xtb.run(trial, "opt", None, SOLVENT, level="normal", threads=2)
        except Exception as error:  # noqa: BLE001
            print(f"orientation {index}: failed ({str(error)[:60]})", flush=True)
            continue
        print(f"orientation {index}: E = {optimised.energy:.6f} Eh", flush=True)
        if best is None or optimised.energy < best.energy:
            best = optimised
    complex_ = tl.to_minimum(tl.optfreq(best.molecule, **options), **options)
    save(complex_, "bromobenzene@CBPQT")
    binding = (complex_.energy - host.energy - guest.energy) * 2625.4996
    print(f"binding energy (with ALPB): {binding:.1f} kJ/mol; total {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
