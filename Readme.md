# ThermoLab

ThermoLab is a teaching workshop in computational thermochemistry: ten Jupyter
notebooks that take a molecule from its structure and vibrational wavenumbers
to U, H, S and G, and then to reaction free energies, conformer ensembles and
free energies in solution. Behind the notebooks is a small Python package,
`thermolab`, in which each contribution to the partition function is a short,
readable function. After the workshop, the package can be used on its own for
small molecules.

**Background.** The notebooks assume a course in statistical thermodynamics:
partition functions, the ideal gas and the rigid-rotor harmonic-oscillator
(RRHO) model. No programming experience is needed for the workshop; part 0
introduces the notebooks and the basic Python with a first calculation, and the
later parts explain each new piece of Python where it is first used.

Students of the Marburg lecture: the steps for the university JupyterHub are in
[Marburg: the workshop on the university JupyterHub](#marburg-the-workshop-on-the-university-jupyterhub).

## Requirements

- Linux (x86-64) or macOS on Apple silicon. On Windows, install
  [WSL](https://learn.microsoft.com/windows/wsl/install) with Ubuntu and follow
  the Linux instructions inside the Ubuntu terminal.
- `git`, `curl` and `bash`.
- About 3 GB of disk space.
- An internet connection during installation.

All other software (Python, xtb, PySCF, RDKit, JupyterLab, …) is installed by
[pixi](https://pixi.sh) into a self-contained environment inside the ThermoLab
folder.

## Installation

**One line.** Paste this into a terminal:

```bash
curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash
```

The script installs pixi if necessary, clones the repository to `~/thermolab`,
creates the environment (a few minutes the first time), registers the Jupyter
kernel **Python (thermolab)**, runs a self-test and copies the notebooks to
`~/thermolab/work`. The variable `THERMOLAB_HOME` selects another folder.

**By hand.** With [pixi](https://pixi.sh) installed:

```bash
git clone https://github.com/mvondomaros-lab/thermolab.git ~/thermolab
cd ~/thermolab
pixi install
pixi run check    # self-test
pixi run lab      # copies the notebooks to work/ and opens JupyterLab
```

`pixi run install-kernel` registers the kernel for a JupyterLab outside the
environment; `pixi run lab` does not need it.

## The workshop

Start JupyterLab with

```bash
cd ~/thermolab && pixi run lab
```

(after the one-line installer, open a new terminal first, so that pixi is on
your `PATH`). It opens `work/00_start.ipynb`. The notebooks in `work/` are your
copies; edit them freely.

| Part | Topic |
|---|---|
| 0 | Start: three light gases, notebooks and Python |
| 1 | From structure to G |
| 2 | Reactions and equilibrium constants |
| 3 | Weakly bound complexes (soft modes, quasi-RRHO) |
| 4 | Molecules with methyl groups (internal rotation) |
| 5 | The entropy of hexane (conformer ensembles) |
| 6 | Free energies in solution |
| 7 | Explicit solvent molecules |
| 8 | When calculations go wrong |
| 9 | Your own project (optional template) |

Most parts follow the same pattern: try the obvious calculation, see that it
disagrees with the measurement, test the possible causes, repair the model. The
effects on G that you find go into the error budget of the notebook,
`tl.budget.plot()`, which contains only what you have computed yourself
(`tl.budget.reset()` empties it; a restart of the kernel as well). Now and then you write down an estimate before you
see a result and collect points (`tl.estimates()`). For scale: at 298 K, a change of ΔG by 5.7 kJ/mol changes an equilibrium
constant by a factor of 10.

Calculations are cached in `~/.cache/thermolab`, so a notebook runs again
within seconds.

### Help with the exercises

Every exercise has an id such as 3.2 (part 3, exercise 2). It is shown in the
heading of the exercise ("Exercise 3.2: …"). Below
each exercise, **Hint 1** opens a first hint; inside it, **Hint 2** opens a
second hint, and inside that, **Solution** opens one complete solution. To skip
an exercise, copy the solution into the exercise cell and run it. Questions in
the text have collapsed answers below them.

If a notebook behaves strangely, restart it: *Kernel → Restart Kernel and Run
up to Selected Cell*.

### Updating

Run the one-line installer again:

```bash
curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash
```

It pulls the new version and refreshes `work/` without touching your work:

- a notebook you have not changed is replaced by the new version;
- for a notebook you have changed, the new version appears next to it as
  `NAME.new.ipynb`;
- for a fresh copy of a single notebook, rename or delete yours and run
  `pixi run work`.

Cached results and your estimates are kept.

After a manual installation: `git pull`, then `pixi install` and
`pixi run work`.

### Starting from scratch

To discard the present state and start again with the current version, run the
installer with `--reset`:

```bash
curl -fsSL https://raw.githubusercontent.com/mvondomaros-lab/thermolab/main/install.sh | bash -s -- --reset
```

This

- moves `work/` to `work-backup-DATE` (your notebooks are kept there; delete
  the folder if you do not need them),
- discards every other local change in `~/thermolab` and checks out the
  current version,
- empties the cache of calculations and your estimates
  (`~/.cache/thermolab`),
- and then installs as usual, with fresh notebooks in `work/`.

On a JupyterHub, close the open notebooks and shut down their kernels first
(*Kernel → Shut Down All Kernels*), then reopen the notebooks from `work/`.

## The package on its own

Inside the environment (`pixi run python`, `pixi shell`, or a notebook with
the kernel *Python (thermolab)*):

```python
import thermolab as tl

butane = tl.Molecule.from_smiles("CCCC", name="butane")
butane_result = tl.optfreq(butane)                    # optimisation and frequencies, GFN2-xTB
butane_thermo = tl.thermochemistry(butane_result, vib="grimme")
butane_thermo.table()                                 # contributions to H, S and G

ensemble = tl.refine(tl.conformers(butane))           # conformers, each with its G
ensemble.table()                                      # relative G and populations
ensemble.G, ensemble.S_conf                           # ensemble free energy, conformational entropy
```

Tables round to two decimals; `table(digits=None)` returns unrounded values.
Energies are in kJ/mol, entropies in J/(mol K). Every function has a docstring:
`help(tl.thermochemistry)`, or `tl.thermochemistry?` in a notebook.

| Task | Call |
|---|---|
| structure from SMILES or xyz | `tl.Molecule.from_smiles`, `tl.Molecule.from_xyz` |
| single point, optimisation, frequencies | `tl.singlepoint`, `tl.optimize`, `tl.frequencies`, `tl.optfreq(mol, engine="xtb" or "pyscf", solvent="water")` |
| other continuum models (xtb) | `solvent="gbsa:water"`, `"cosmo:water"`; `"cpcmx:water"` for single points |
| explicit solvent molecules | `tl.microsolvate(ion, 3)` (three water molecules) |
| thermochemistry | `tl.thermochemistry(result, T=, p=, vib="harmonic"/"grimme"/"truhlar")` |
| replace a mode by a hindered rotor | `tl.rotor.torsion_mode`, `tl.thermo.hindered_rotor`, `tl.thermochemistry(..., replace={mode: rotor})` |
| torsion scan | `tl.scan(mol, (i, j, k, l))` |
| conformers and ensembles | `tl.conformers`, `tl.refine`, `tl.Ensemble` |
| complexes | `tl.dock(a, b)` |
| leave a saddle point | `tl.to_minimum(result)` |
| reactions | `tl.Reaction("A + B -> C", {...})`, `tl.standard_state_shift()` |
| results of other programs | `tl.read("job.out")` (Gaussian, Psi4, xtb, Turbomole directories, …) |

## Methods and limitations

- **Thermochemistry.** Ideal gas, rigid rotor and harmonic oscillator, with
  quasi-RRHO treatments of soft modes (Grimme, Truhlar), hindered rotors and
  conformer ensembles. The core (`thermolab.thermo`) is pure NumPy, one formula
  per function, in SI units per molecule.
- **Electronic structure.** GFN2-xTB through the
  [xtb](https://github.com/grimme-lab/xtb) program by default, with ALPB, GBSA,
  COSMO or CPCM-X for implicit solvent. Density functional calculations through
  [PySCF](https://pyscf.org) (`engine="pyscf"`, default ωB97X-D4/def2-SVPD, C-PCM
  for solvent); suited to small molecules on a laptop.
- **Reference data.** Precomputed results for the workshop molecules ship in
  `src/thermolab/data/`: B3LYP-D4/def2-TZVP(D) in the gas phase and in water,
  CCSD(T)/cc-pVQZ single points for a few small molecules, and GFN2-xTB and
  r²SCAN-3c data for a host–guest complex. Load them with `tl.reference.load("water")`.
- The package is written for teaching and for small molecules: isolated
  molecules in the gas phase, in a continuum solvent or with a few explicit
  solvent molecules. Periodic systems and molecular dynamics are outside its
  scope.

## Troubleshooting

- **A notebook behaves strangely** (an error after editing an earlier cell,
  variables with unexpected values): click into the cell you were working on, then
  *Kernel → Restart Kernel and Run up to Selected Cell*. Cached calculations
  make this fast.
- **Is the installation complete?** `cd ~/thermolab && pixi run check` lists
  the programs and modules and runs a short calculation.
- **`pixi: command not found`** right after the one-line installer: open a new
  terminal.
- xtb is pinned to 6.7, because the conda-forge build of 6.8.0 fails on Apple
  silicon. xtb's own docking mode and CREST are not used by default: both crash
  in the current conda-forge builds (on Linux and macOS respectively).
- Calculations use two threads each (`OMP_NUM_THREADS` in `pixi.toml`); raise
  this on your own machine if you like.

## Marburg: the workshop on the university JupyterHub

Participants of the lecture *Statistische Thermodynamik und
Freie-Energie-Berechnung* in Marburg can run the workshop on the university
JupyterHub instead of their own computer.

1. Log in at <https://jupyter.uni-marburg.de> and start your server.
2. Open a terminal: *File → New → Terminal*.
3. Paste the one-line installer from [Installation](#installation) and press
   Enter (about one minute).
4. In the file browser, open `thermolab/work/00_start.ipynb` and select the
   kernel **Python (thermolab)**.

Work in `~/thermolab/work`. To update, paste the installer line into a terminal
again; to start from scratch, see [Starting from scratch](#starting-from-scratch).

## Development

```bash
pixi run test             # unit tests
pixi run check            # self-test of the installation
```

The notebooks are generated. Edit the sources in `notebook-sources/` (percent
format; the syntax for exercises, hints and collapsed answers is described at
the top of `tools/build_notebooks.py`), then run `pixi run build` and
`pixi run test-notebooks`. Do not edit the `.ipynb` files in `notebooks/` by
hand. The build also writes solved notebooks to `build/solutions/` (not
tracked), which `pixi run test-notebooks` executes; their estimates
go to a temporary file (`$THERMOLAB_ESTIMATES`). Hints and solutions are also written to
`src/thermolab/data/exercises.json`. The reference data in `src/thermolab/data/` are produced
by `reference/generate.py`.

## License

MIT License, see [LICENSE](LICENSE). © 2025–2026 Michael von Domaros.
