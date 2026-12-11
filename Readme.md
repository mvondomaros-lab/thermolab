# thermolab

Transparent computational thermochemistry: from a molecular structure and its
vibrational wavenumbers to U, H, S and G, with every model assumption visible
and exchangeable.

thermolab is two things:

- **a workshop**: guided notebooks with examples, sliders and exercises
  (`notebooks/`);
- **a small Python package** for your own calculations afterwards.

```python
import thermolab as tl

butane = tl.Molecule.from_smiles("CCCC")
result = tl.optfreq(butane)                      # optimise, then frequencies (GFN2-xTB)
thermo = tl.thermochemistry(result, vib="grimme")
thermo.table()                                   # contributions to H, S, G

ensemble = tl.refine(tl.conformers(butane))      # all conformers, each with its G
ensemble.G, ensemble.S_conf
```

## Workshop: first steps

1. **Open a terminal.**
   - JupyterHub (<https://jupyter.uni-marburg.de>): log in, start your server,
     then *File → New → Terminal*.
   - Your own computer (Linux or macOS): any terminal. On Windows, use the
     JupyterHub.
2. **Paste this line** and press Enter:

   ```bash
   curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash
   ```

   It installs [pixi](https://pixi.sh) if necessary, downloads thermolab to
   `~/thermolab`, creates the environment (xtb, PySCF, RDKit, JupyterLab, …),
   registers the Jupyter kernel **Python (thermolab)** and runs a self-test:
   about one minute on the JupyterHub, a few minutes on a laptop (3 GB of disk
   space, internet needed for this step only).
3. **Open the first notebook.**
   - JupyterHub: in the file browser open `thermolab/work/00_start.ipynb` and
     select the kernel *Python (thermolab)*.
   - Your own computer: open a new terminal, then `cd ~/thermolab && pixi run lab`.

Your notebooks live in `~/thermolab/work`; they are yours to edit.

**Updates.** Paste the line from step 2 again. Your work is never overwritten:
notebooks you have not changed are replaced by the new version; for a notebook
you have changed, the new version appears next to yours as `NAME.new.ipynb`.
Results of calculations stay cached. `pixi run check` repeats the self-test.

Stuck on an exercise? `tl.hint("3.2")` gives a hint, `tl.solution("3.2")` shows
one way to do it, and `~/thermolab/solutions` holds the solved notebooks. You
learn most if you use them in this order.

## The workshop

| Part | Topic |
|---|---|
| 0 | Start |
| 1 | From structure to G |
| 2 | Reactions and equilibrium constants |
| 3 | Soft modes and quasi-RRHO |
| 4 | Internal rotation |
| 5 | Conformer ensembles |
| 6 | Free energies in solution |
| 7 | Explicit solvent molecules |
| 8 | When calculations go wrong |
| 9 | Your own project (optional template) |

One question runs through all parts: which model assumption costs how many
kJ/mol in G? Each part adds a line to an error budget (`tl.budget.table()`).

## The package in brief

| Task | Call |
|---|---|
| structure from SMILES or xyz | `tl.Molecule.from_smiles`, `tl.Molecule.from_xyz` |
| optimisation and frequencies | `tl.optfreq(mol, engine="xtb" or "pyscf", solvent="water")` |
| other continuum models (xtb) | `solvent="cpcmx:water"`, `"gbsa:water"`, `"cosmo:water"` |
| explicit solvent molecules | `tl.microsolvate(ion, 3, solvent="water")` |
| thermochemistry | `tl.thermochemistry(result, T=, p=, vib="harmonic"/"grimme"/"truhlar")` |
| replace a mode by a hindered rotor | `tl.thermo.hindered_rotor`, `tl.rotor`, `replace={...}` |
| torsion scan | `tl.scan(mol, (i, j, k, l))` |
| conformers and ensembles | `tl.conformers`, `tl.refine`, `tl.Ensemble` |
| complexes | `tl.dock(a, b)` |
| leave a saddle point | `tl.to_minimum(result)` |
| reactions | `tl.Reaction("A + B -> C", {...})`, `tl.standard_state_shift()` |
| results of other programs | `tl.read("job.out")` (Gaussian, Psi4, xtb, Turbomole directories, …) |

The thermochemistry core (`thermolab.thermo`) is pure NumPy: one visible formula
per function, SI units per molecule inside, kJ/mol and J/(mol K) in the tables.

## Development

```bash
pixi run test             # unit tests
pixi run check            # self-test of the installation
```

Notebooks are generated: edit the sources in `notebook-sources/` (percent
format; code between `# BEGIN SOLUTION` and `# END SOLUTION` becomes a numbered
`# TODO`, `# HINT:` lines become its hint), then run `pixi run build` and
`pixi run test-notebooks`. Do not edit the `.ipynb` files in `notebooks/` and
`solutions/`.
Reference calculations shipped in `src/thermolab/data/` are produced by
`reference/generate.py`.

xtb is pinned to 6.7: the conda-forge build of 6.8.0 fails on Apple silicon.
xtb's own docking mode and CREST are not used by default: both crash in the
current conda-forge builds (Linux and macOS respectively).
