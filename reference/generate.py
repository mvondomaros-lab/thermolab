"""Generate the reference data shipped with thermolab.

    pixi run python reference/generate.py [name ...]

Results go to ``src/thermolab/data/<level>[-<solvent>]/``. Existing files are
kept, so the script can be rerun after adding entries.

* ``DFT``: optimisation and harmonic wavenumbers, gas phase.
* ``SOLUTION``: the same in the gas phase and in water (C-PCM) with a basis
  set that carries diffuse functions, as anions require.
* ``COUPLED_CLUSTER``: CCSD(T) single-point energies at the DFT geometries.
"""

from __future__ import annotations

import sys
import time
import warnings

import thermolab as tl
from thermolab import reference
from thermolab.engines import pyscf as pyscf_engine

LEVEL = "b3lyp-d4/def2-tzvp"
SOLUTION_LEVEL = "b3lyp-d4/def2-tzvpd"
CC_LEVEL = "ccsd(t)/cc-pvqz"

DFT = {
    "water": "O",
    "carbon monoxide": "[C-]#[O+]",
    "carbon dioxide": "O=C=O",
    "hydrogen": "[HH]",
    "(Z)-2-butene": r"C/C=C\C",
    "(E)-2-butene": "C/C=C/C",
    "anti-1,2-difluoroethane": "FCCF",
    "gauche-1,2-difluoroethane": "FCCF",
    "nitrogen": "N#N",
    "ammonia": "N",
}

SOLUTION = {
    "water": "O",
    "hydronium": "[OH3+]",
    "hydroxide": "[OH-]",
    "formic acid": "OC=O",
    "formate": "[O-]C=O",
    "acetic acid": "CC(=O)O",
    "acetate": "CC(=O)[O-]",
}

# Ions with explicit water molecules, in the continuum only: name -> (SMILES of the ion, waters).
CLUSTERS = {
    "hydronium with 1 water": ("[OH3+]", 1),
    "hydroxide with 1 water": ("[OH-]", 1),
    "hydronium with 3 waters": ("[OH3+]", 3),
    "hydroxide with 3 waters": ("[OH-]", 3),
    "hydronium with 2 waters": ("[OH3+]", 2),
    "hydroxide with 2 waters": ("[OH-]", 2),
}

# Clusters have flat potential energy surfaces: converge the optimisation more
# tightly than the geomeTRIC default (energy in Eh, gradients in Eh/bohr, steps in Angstrom).
TIGHT = {
    "convergence_energy": 1e-7,
    "convergence_grms": 1e-4,
    "convergence_gmax": 1.5e-4,
    "convergence_drms": 4e-4,
    "convergence_dmax": 6e-4,
}

COUPLED_CLUSTER = ["water", "carbon monoxide", "carbon dioxide", "hydrogen"]


def starting_structure(name: str, smiles: str, solvent=None):
    """xtb structure as a start: cheaper and close to the DFT minimum."""
    if name.startswith(("anti-", "gauche-")):
        # Pick the conformer by symmetry: anti is achiral, gauche is chiral.
        members = tl.conformers(smiles).members
        chiral = name.startswith("gauche")
        return next(m.molecule for m in members if m.molecule.is_chiral == chiral).named(name)
    return tl.optimize(tl.Molecule.from_smiles(smiles, name=name), solvent=solvent).molecule


def main() -> None:
    warnings.simplefilter("ignore")
    wanted = sys.argv[1:]
    jobs = [(name, smiles, LEVEL, None) for name, smiles in DFT.items()]
    for name, smiles in SOLUTION.items():
        jobs += [(name, smiles, SOLUTION_LEVEL, None), (name, smiles, SOLUTION_LEVEL, "water")]
    for name, smiles, level, solvent in jobs:
        path = reference.path(name, level, solvent)
        if path.exists() or (wanted and name not in wanted):
            continue
        start = time.time()
        guess = starting_structure(name, smiles, solvent)
        result = tl.optfreq(guess, engine="pyscf", method=level, solvent=solvent, cache=False)
        # A symmetric start can end on a saddle point: follow imaginary modes downhill.
        result = tl.to_minimum(result, engine="pyscf", method=level, solvent=solvent, cache=False)
        if (result.frequencies < 0).any():
            raise RuntimeError(f"{name}: still not a minimum, {result.frequencies[:3]}")
        result.save(path)
        print(f"{name}: {result} in {time.time() - start:.0f} s", flush=True)
    for name, (smiles, waters) in CLUSTERS.items():
        path = reference.path(name, SOLUTION_LEVEL, "water")
        if path.exists() or (wanted and name not in wanted):
            continue
        start = time.time()
        guess = tl.microsolvate(
            tl.Molecule.from_smiles(smiles, name=name), waters, solvent="water"
        ).molecule
        guess = guess.named(name)
        # The softest cluster modes need tight convergence and a fine integration grid:
        # with the default grid they come out imaginary by numerical noise.
        pyscf_engine.OPTIMIZER.update(TIGHT)
        pyscf_engine.GRID = 5
        options = dict(engine="pyscf", method=SOLUTION_LEVEL, solvent="water", cache=False)
        result = tl.to_minimum(tl.optfreq(guess, **options), **options)
        pyscf_engine.OPTIMIZER.clear()
        pyscf_engine.GRID = 3
        if (result.frequencies < 0).any():
            print(f"{name}: still not a minimum, {result.frequencies[:3]}; not saved", flush=True)
            continue
        result.save(path)
        print(f"{name}: {result} in {time.time() - start:.0f} s", flush=True)
    for name in COUPLED_CLUSTER:
        path = reference.path(name, CC_LEVEL)
        if path.exists() or (wanted and name not in wanted):
            continue
        start = time.time()
        geometry = reference.load(name, LEVEL).molecule
        result = tl.singlepoint(geometry, engine="pyscf", method=CC_LEVEL, cache=False)
        result.save(path)
        print(f"{name}: {result} in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
