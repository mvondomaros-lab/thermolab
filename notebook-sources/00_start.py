# %% [markdown]
# # thermolab
#
# **From a molecular structure to a free energy, with every assumption in view.**
#
# In the lectures you derived the thermodynamic functions of an ideal gas from the
# molecular partition function: translation, rotation, vibration, electronic state.
# In this workshop you compute them for real molecules, change the models behind
# them, and measure what each assumption is worth.
#
# One question runs through all parts:
#
# > **Which model assumption costs how many kJ/mol in $G$?**
#
# The yardstick: at room temperature, $5.7\ \mathrm{kJ/mol}$ in $\Delta G$ change an
# equilibrium constant by a factor of 10.
#
# | Part | Topic |
# |---|---|
# | [1](01_structure_to_G.ipynb) | From structure to $G$ |
# | [2](02_reactions.ipynb) | Reactions and equilibrium constants |
# | [3](03_soft_modes.ipynb) | Soft modes and quasi-RRHO |
# | [4](04_internal_rotation.ipynb) | Internal rotation |
# | [5](05_conformers.ipynb) | Conformer ensembles |
# | [6](06_solution.ipynb) | Free energies in solution |
# | [7](07_explicit_solvent.ipynb) | Explicit solvent molecules |
# | [8](08_failures.ipynb) | When calculations go wrong |
# | [9](09_project.ipynb) | Your own project (optional, for afterwards) |
#
# ## How the notebooks work
#
# **Work at your own pace.** Nobody has to finish a part within a session: the
# next time, continue where you stopped. Calculations are cached, so reopening a
# notebook and running it from the top takes seconds.
#
# - Run a cell with `Shift + Enter`. Run the cells in order.
# - Cells marked `# TODO` are yours to complete; each carries a number. If you are stuck, `tl.hint("1.2")` gives a hint for exercise 1.2, and `tl.solution("1.2")` shows one way to do it; solved notebooks are in the folder `solutions`. Try the hint first: you learn most from the exercises you solve yourself. Sliders are there to be moved.
# - Every part has three layers:
#   - the **main line** with its leading example, exercises and questions;
#   - sections marked **optional**, which deepen the main line;
#   - **Going further (open)** at the end: open questions without a prescribed path, for those who are done early or want to continue afterwards.
# - All calculations use the semiempirical method GFN2-xTB unless stated otherwise.
#   It takes seconds, which makes experimenting cheap. Where accuracy matters, the
#   notebooks compare with density functional theory, coupled-cluster theory and
#   measurements.

# %% [markdown]
# ## Check the installation
#
# The next cell must end with `All good.`

# %%
import subprocess, sys

print(subprocess.run([sys.executable, "-m", "thermolab"], capture_output=True, text=True).stdout)

# %% [markdown]
# ## A first calculation
#
# Three lines: build a molecule, optimise its geometry and compute the vibrations,
# evaluate the partition functions.

# %%
import thermolab as tl

water = tl.Molecule.from_smiles("O", name="water")
result = tl.optfreq(water)
thermo = tl.thermochemistry(result)
thermo

# %%
tl.viz.view(result)

# %% [markdown]
# ## Python in ten minutes (skip this if you know Python)
#
# The exercises need only a handful of Python. Run the cells and change the numbers.
#
# **Numbers, names, arithmetic.** `=` gives a value a name, `**` is a power, `1.0e5` means $1.0\times10^{5}$.
# Text after `#` is a comment.

# %%
T = 298.15          # temperature in K
p = 1.0e5           # pressure in Pa
volume = 0.1**3     # a cube of 10 cm edge length, in m³
T / 2, p * volume   # the last line of a cell is shown

# %% [markdown]
# **Functions from NumPy.** Square root, logarithm (natural!), exponential and $\pi$:

# %%
import numpy as np

np.sqrt(2.0), np.log(10.0), np.exp(1.0), np.pi

# %% [markdown]
# **Printing with units.** An f-string inserts values into text; `:.2f` means two decimals, `:.3e` scientific notation.

# %%
print(f"T = {T:.1f} K, p = {p:.3e} Pa")

# %% [markdown]
# **Several values at once.** A NumPy array computes with all its elements; a list in `[...]` is the plain Python version, and `for` walks through it.

# %%
wavenumbers = np.array([1595.0, 3657.0, 3756.0])   # cm⁻¹
print(wavenumbers / 2)                             # every element is halved
print(wavenumbers[0], wavenumbers.sum())           # first element (counting starts at 0), sum

for name in ["water", "ammonia", "methane"]:
    print("molecule:", name)

# %% [markdown]
# **Objects.** Results carry their data with them: a dot reaches a property (`thermo.S`) or calls a function that belongs to the object (`thermo.table()`).

# %%
print(thermo.S, "J/(mol K)")
thermo.table().round(2)

# %% [markdown]
# **Your own function.** `def` names a recipe; the indented lines belong to it.

# %%
def celsius(T):
    """Temperature in °C for a temperature in K."""
    return T - 273.15


celsius(298.15)

# %% [markdown]
# **Help.** `tl.thermochemistry?` in a cell shows the documentation of a function; the Tab key completes names.
#
# ## Constants and units
#
# All formulas of the lecture are evaluated in SI units per molecule. The constants come from `thermolab.constants`:
#
# | Name | Meaning | Value |
# |---|---|---|
# | `K_B` | Boltzmann constant $k_\mathrm{B}$ | $1.380649\times10^{-23}$ J/K |
# | `H` | Planck constant $h$ | $6.62607015\times10^{-34}$ J s |
# | `N_A` | Avogadro constant | $6.02214076\times10^{23}$ mol⁻¹ |
# | `R` | $N_\mathrm{A} k_\mathrm{B}$, for values per mole | 8.314 J/(mol K) |
# | `AMU` | atomic mass unit | $1.66054\times10^{-27}$ kg |
# | `C_CM` | speed of light in cm/s: wavenumber → frequency, $\nu = c\tilde\nu$ | $2.998\times10^{10}$ cm/s |
# | `HARTREE_KJ_PER_MOL` | 1 Hartree in kJ/mol | 2625.5 |
#
# Tables and printed results are per mole: kJ/mol for energies, J/(mol K) for entropies.
#
# ## How an exercise works
#
# A line `...  # TODO` marks code for you to write. Replace the line (the three
# dots included) by your own. A comment above it lists the names that the cells
# below expect from you. Try it: compute $N k_\mathrm{B} T$ at 298.15 K in kJ/mol and call it `RT`.

# %%
from thermolab.constants import K_B, N_A

# BEGIN SOLUTION
# HINT: One line: RT = N_A * K_B * T / 1000. T was defined above; dividing by 1000 turns J/mol into kJ/mol.
RT = N_A * K_B * T / 1000
# END SOLUTION
print(f"N k_B T = {RT:.2f} kJ/mol")

# %% [markdown]
# If you are stuck, ask for help in this order:

# %%
tl.hint("0.1")

# %% [markdown]
# `tl.solution("0.1")` shows one way to do it.
#
# Continue with [Part 1](01_structure_to_G.ipynb).
