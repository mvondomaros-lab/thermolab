"""Density functional energies for the host-guest example, computed with ORCA 7.0.0 on MaRC3a.

    pixi run python reference/host_guest_dft.py inputs FOLDER    # write the optimisation inputs
    pixi run python reference/host_guest_dft.py collect FOLDER   # read the results into the package

The GFN2-xTB structures of ``host_guest.py`` are optimised with r2SCAN-3c and SMD(water). At the
new structures follow a single point in the gas phase (``! r2SCAN-3c TightSCF``, NAME_gas2.out) and
a solvation energy with openCOSMO-RS (``! COSMORS(water) TightSCF``, NAME_crs2.out). Altogether
33 core-hours on 16 cores (December 2026).

Both solvation models refer to the same concentration in the gas and in solution, so the energies
do not contain the change from 1 bar to 1 mol/L.

The folder ``r2scan-3c-smd-gfn2-xtb-water`` holds two single points (``! r2SCAN-3c TightSCF
SMD(water)``) at GFN2-xTB structures: the stored complex, and one with the guest outside the ring,
from ``tl.dock(host, guest, solvent="water", seed=1)`` with host and guest from their SMILES.
"""

import re
import sys
from pathlib import Path

import thermolab as tl
from thermolab.engines.base import Result
from thermolab.molecule import Molecule

NAMES = {"host": "CBPQT", "guest": "bromobenzene", "complex": "bromobenzene@CBPQT"}


def xtb(name):
    return tl.reference.load(name, level="gfn2-xtb", solvent="water").molecule


def inputs(folder):
    for tag, name in NAMES.items():
        molecule = xtb(name)
        atoms = "\n".join(
            f"{s} {x:.8f} {y:.8f} {z:.8f}"
            for s, (x, y, z) in zip(molecule.symbols, molecule.coords, strict=True)
        )
        (folder / f"{tag}_opt.inp").write_text(
            "! r2SCAN-3c TightSCF Opt SMD(water)\n%pal nprocs 16 end\n%maxcore 2500\n"
            f"%geom MaxIter 200 end\n* xyz {molecule.charge} 1\n{atoms}\n*\n"
        )


def last(pattern, file):
    return float(re.findall(pattern + r"\s+(-?\d+\.\d+)", file.read_text(errors="replace"))[-1])


def collect(folder):
    for tag, name in NAMES.items():
        start = xtb(name)
        lines = (folder / f"{tag}_opt.xyz").read_text().splitlines()[2:]
        atoms = [line.split() for line in lines if line.strip()]
        assert [a[0] for a in atoms] == list(start.symbols)
        molecule = Molecule(
            start.symbols,
            [[float(x) for x in a[1:4]] for a in atoms],
            charge=start.charge,
            name=name,
        )
        in_smd = last("FINAL SINGLE POINT ENERGY", folder / f"{tag}_opt.out")
        in_gas = last("FINAL SINGLE POINT ENERGY", folder / f"{tag}_gas2.out")
        dG_solv = last(r"\(dGsolv\)\s+:", folder / f"{tag}_crs2.out")
        for model, label, energy in [
            ("smd", "SMD(water)", in_smd),
            ("cosmo-rs", "openCOSMO-RS(water)", in_gas + dG_solv),
        ]:
            Result(
                molecule,
                energy,
                program="ORCA",
                method="r2SCAN-3c",
                solvent=label,
                extra={"gas-phase energy / Eh": in_gas},
            ).save(tl.reference.path(name, level=f"r2scan-3c/{model}", solvent="water"))


if __name__ == "__main__":
    {"inputs": inputs, "collect": collect}[sys.argv[1]](Path(sys.argv[2]))
