# %% [markdown]
# # ThermoLab
#
# In the lectures you derived the thermodynamic functions of an ideal gas from the
# molecular partition function: translation, rotation, vibration, electronic state.
# In this workshop you compute them for real molecules, change the models behind
# them, and determine how much each model changes the result.
#
# One question runs through all parts:
#
# > **How large is the effect of each model assumption on $G$?**
#
# For reference: at 298 K a change of $\Delta G$ by $5.7\ \mathrm{kJ/mol}$ changes an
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
# - Run a cell with `Shift + Enter`. Run the cells in order, from the top.
# - Exercises have a heading with a number, such as **Exercise 1.3 · Symmetry number**. In the exercise cell, each `...  # TODO (exercise 1.3)` marks code for you to write.
# - Directly below each exercise cell, a cell `tl.help("1.3")` shows a button: it gives a hint, then a second hint where there is one, then the solution. Try the exercise first, then the hints: you learn most from the exercises you solve yourself. Solved notebooks are in the folder `solutions`.
# - Questions in the text have their answer directly below them, collapsed: click on **Answer** to open it after you have thought about the question.
# - Sections marked **optional** deepen the main line; **Going further (open)** at the end of each part collects open questions for those who are done early.
# - All calculations use the semiempirical method GFN2-xTB unless stated otherwise;
#   one molecule takes seconds. Where accuracy matters, the notebooks compare with
#   density functional theory, coupled-cluster theory and measurements.
#
# ## If something breaks
#
# Most problems come from cells that ran in a different order than they appear,
# or from a cell that was changed but not run again.
#
# 1. Click on the cell where you want to continue.
# 2. Choose **Kernel → Restart Kernel and Run up to Selected Cell** in the menu.
#
# This starts Python afresh and runs all cells above, in order. Because
# calculations are cached, it takes seconds. The toolbar button ⟳ only restarts;
# after it, run the cells from the top.
#
# Below many error messages, ThermoLab adds a short note on the likely cause. An
# unfinished exercise cell stops with an error, and **Run up to Selected Cell**
# stops there as well. To skip an exercise, run `tl.solution("1.3")` (with its
# number), copy the printed code into the exercise cell and run it.

# %% [markdown]
# ## Check the installation
#
# `import thermolab as tl` loads the ThermoLab package under the short name `tl`;
# `tl.check()` is then its function `check`. It lists the programs that ThermoLab
# uses and computes two small molecules. The output must end with `All good.`; if
# it ends otherwise or with an error, show it to the instructor.

# %%
import thermolab as tl

tl.check()

# %% [markdown]
# ## A first calculation
#
# The next cell runs the complete chain of this workshop for water: build the
# molecule, optimise its geometry and compute its vibrations, evaluate the
# partition functions. It is a preview and a check that everything works. You are
# not expected to understand the code line by line yet: the Python introduction
# below explains the pieces, and Part 1 explains the physics. `"O"` describes water
# as a SMILES string (section *SMILES* below).

# %%
water = tl.Molecule.from_smiles("O", name="water")
water_result = tl.optfreq(water)
water_thermo = tl.thermochemistry(water_result)
water_thermo

# %% [markdown]
# The next cell shows the optimised structure in 3D: drag with the mouse to rotate
# it, scroll to zoom.

# %%
tl.viz.view(water_result)

# %% [markdown]
# ## A short introduction to Python
#
# If you have not used Python before, work through this section: the exercises
# build on it. If you know Python, skim it for the names used in the notebooks.
# Run the cells and change the numbers.
#
# **Numbers, names, arithmetic.** `=` gives a value a name. Decimal numbers have a
# point, not a comma: `298.15`. The multiplication sign `*` is always written
# (`2 * T`, never `2T`); `**` is a power (`10**3`), and `1.0e5` means $1.0\times10^{5}$.
# Text after `#` is a comment. Text that Python should keep as text is written in
# quotes, `"O"`; without quotes, Python reads it as a name.

# %%
T = 298.15          # temperature in K
p = 1.0e5           # pressure in Pa
volume = 0.5**3     # a cube of 50 cm edge length, in m³
T / 2, p * volume   # the last line of a cell is shown

# %% [markdown]
# **Functions from NumPy.** `import numpy as np` loads NumPy, the package for
# numerical calculations, under the short name `np`. It provides the square root,
# the logarithm (natural!), the exponential and $\pi$. `print` shows several values in
# one line:

# %%
import numpy as np

print(np.sqrt(2.0), np.log(10.0), np.exp(1.0), np.pi)

# %% [markdown]
# **Printing with units.** An f-string, `f"..."`, inserts values into text: `{T:.2f}` inserts `T` with two decimals, `{p:.3e}` inserts `p` in scientific notation.
# Everything else between the quotes is printed as written, also labels such as `ΔG`; the exercises give you these labels.

# %%
print(f"T = {T:.2f} K, p = {p:.3e} Pa")

# %% [markdown]
# **Several values at once.** A NumPy array holds several numbers; arithmetic acts on every element. Square brackets select one element; counting starts at 0.

# %%
wavenumbers = np.array([1595.0, 3657.0, 3756.0])   # cm⁻¹
print(wavenumbers / 2)                             # every element is halved
print(wavenumbers[0], wavenumbers.sum())           # first element, sum of all

# %% [markdown]
# **Objects (1): values.** The results of ThermoLab are objects: they carry their
# data with them. A dot followed by a name reaches one of these values:
# `water_thermo.S` is the entropy of the water calculation above, `.G` its free
# energy, both per mole. Square brackets with a name in quotes select one
# contribution: `water_thermo["translation"].S` is the translational entropy of
# *one molecule*, in J/K.

# %%
print(water_thermo.S, "J/(mol K)")
print(water_thermo.G, "kJ/mol")
print(water_thermo["translation"].S, "J/K per molecule")

# %% [markdown]
# **Objects (2): functions.** Objects also carry functions. A function is called with
# parentheses: `water_thermo.table()` returns the table of contributions. Values in
# the parentheses change what the function does: the table is rounded to two
# decimals unless you ask for another number with `digits`.
#
# The same dot reaches the functions of a package: `tl.optfreq` belongs to
# ThermoLab, `np.sqrt` to NumPy.

# %%
water_table = water_thermo.table()
water_table

# %%
water_thermo.table(digits=4)

# %% [markdown]
# **Your own function.** `def` names a recipe; the indented lines belong to it.
# The text in triple quotes directly below the `def` line is the *docstring*: it
# says what the function does, and Python shows it as the function's help.
# `return` hands the result back to the line that called the function.

# %%
def celsius(T):
    """Temperature in °C for a temperature in K."""
    return T - 273.15


celsius(298.15)

# %% [markdown]
# **Help.** A question mark after a name shows its documentation: the docstring and
# the values the function accepts. Run the next cell; then try `celsius?` and
# `tl.optfreq?` in it. The Tab key completes names: type `water_thermo.` and press Tab.

# %%
tl.thermochemistry?

# %% [markdown]
# ## SMILES
#
# A SMILES string writes a molecule as one line of text. ThermoLab builds a
# three-dimensional structure from it. The rules needed in this workshop:
#
# - Atoms are written with their element symbols: `C`, `N`, `O`, `Cl`.
# - Hydrogen atoms are implicit: each atom gets as many as its usual valence requires (`C` is methane, CH₄).
# - Single bonds are implicit; `=` is a double, `#` a triple bond (`C=C` ethene, `C#N` hydrogen cyanide).
# - Branches stand in parentheses: `CC(=O)O` is acetic acid, CH₃–C(=O)–OH.
# - Rings are closed by two equal digits: `C1CCCCC1` is cyclohexane.
# - Lowercase letters are aromatic atoms: `c1ccccc1` is benzene.
# - Charges and unusual valences stand in square brackets: `[OH-]` hydroxide, `[NH4+]` ammonium.
# - In Python, a SMILES string is text and is written in quotes: `"CC(=O)O"`.
#
# | SMILES | Molecule |
# |---|---|
# | `O` | water, H₂O |
# | `N` | ammonia, NH₃ |
# | `C` | methane, CH₄ |
# | `CC` | ethane, C₂H₆ |
# | `C=C` | ethene, C₂H₄ |
# | `C#N` | hydrogen cyanide, HCN |
# | `O=C=O` | carbon dioxide, CO₂ |
# | `c1ccccc1` | benzene, C₆H₆ |
#
# Always look at the structure: the 3D view is the standard check that a SMILES
# string describes the intended molecule. Change the string in the next cell and
# run it again.

# %%
acetic_acid = tl.Molecule.from_smiles("CC(=O)O", name="acetic acid")
tl.viz.view(acetic_acid)

# %% [markdown]
# ## Constants and units
#
# All formulas of the lecture are evaluated in SI units per molecule (as
# `water_thermo["translation"].S`). The constants
# are defined in `thermolab.constants`. In a notebook, a line such as
# `from thermolab.constants import K_B, N_A` makes them available under the names
# in the first column; each part imports the ones it needs in its first code cell.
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
# The name `H` is the Planck constant; `.H` after a result, as in `water_thermo.H`,
# is the enthalpy, and the column `H / kJ/mol` of a table holds enthalpies.

# %% [markdown]
# ## How an exercise works
#
# Replace each `...` (the three dots) by your code and run the cell. Names, print
# lines and labels are given. If you are stuck, run the cell below the exercise.
#
# ### Exercise · Thermal energy
#
# Compute $N k_\mathrm{B} T$ for $N = N_\mathrm{A}$ molecules at 298.15 K, in kJ/mol.
# You should get 2.48 kJ/mol.

# %%
from thermolab.constants import K_B, N_A

T = 298.15  # K

# HINT: N k_B T is a product of three factors. For one mole, N is the Avogadro constant, which the first line imports as N_A.
# HINT: Multiply N_A, K_B and T with *. The product is in J/mol; divide it by 1000 to get kJ/mol.
NkT = N_A * K_B * T / 1000  # BLANK

print(f"N k_B T = {NkT:.2f} kJ/mol")

# %% [markdown]
# Continue with [Part 1](01_structure_to_G.ipynb).
