# %% [markdown]
# # ThermoLab
#
# ## Three light gases
#
# Methane, ammonia and water have nearly the same molecular mass: 16, 17 and 18 u.
# A methane molecule has five atoms, ammonia four, water three.
#
# **Question.** Take one mole of each as an ideal gas at 298.15 K and 1 bar. Which
# gas has the largest entropy, and which the smallest? Write down your order before
# you continue; the next cell and exercise 0.1 give the answer.
#
# In the lecture you derived $S$ from the molecular partition function. It needs the
# mass, the geometry and the vibrational wavenumbers of the molecule. A
# quantum-chemical calculation supplies the last two. The cell below does all of
# this for water.
#
# The grey box is a *code cell*. Click into it, hold `Shift` and press `Enter`. `[*]`
# to the left of the cell means that it is still running; a number appears when it
# has finished. The first cell takes a few seconds.

# %%
import thermolab as tl

water = tl.Molecule.from_smiles("O", name="water")  # which molecule
water_result = tl.optfreq(water)  # geometry and vibrations
water_thermo = tl.thermochemistry(water_result)  # partition functions

print(f"water: S = {water_thermo.S:.1f} J/(mol K)")
tl.viz.view(water_result)

# %% [markdown]
# The tabulated value is 188.8 J/(mol K). No measured entropy went into the
# calculation. Drag the molecule with the mouse to turn it.
#
# The only thing that says "water" to the program is `"O"`: the element symbol, in
# quotes. Missing hydrogen atoms are added automatically. This notation is called
# SMILES.
#
# ### Exercise: The other two gases
#
# Write the SMILES of methane and of ammonia in place of the three dots `...`, then
# run the cell. If you are stuck, open **Hint 1** below the cell; the hints open one
# inside the other and end with the **Solution**.

# %%
# HINT: The SMILES of water is the symbol of its only heavy atom, `"O"`; the hydrogen atoms are added automatically.
# HINT: Methane has one carbon atom, ammonia one nitrogen atom. Write the element symbol as a capital letter, in quotes.
methane_smiles = "C"  # BLANK
ammonia_smiles = "N"  # BLANK

methane = tl.Molecule.from_smiles(methane_smiles, name="methane")
methane_result = tl.optfreq(methane)
methane_thermo = tl.thermochemistry(methane_result)
ammonia = tl.Molecule.from_smiles(ammonia_smiles, name="ammonia")
ammonia_result = tl.optfreq(ammonia)
ammonia_thermo = tl.thermochemistry(ammonia_result)

print(f"methane: S = {methane_thermo.S:.1f} J/(mol K)")
print(f"ammonia: S = {ammonia_thermo.S:.1f} J/(mol K)")
print(f"water:   S = {water_thermo.S:.1f} J/(mol K)")

# %% [markdown]
# Is this the order you wrote down?

# %% [markdown] answer: How good are the three numbers?
# Tabulated are 192.8 (ammonia), 188.8 (water) and 186.3 J/(mol K) (methane): the order is right, and
# no value is off by more than 1 J/(mol K). Methane has the most atoms and the smallest entropy.

# %% [markdown]
# The next cell splits the three entropies into the contributions of the partition function; you do
# not need to understand its code.

# %%
tl.viz.contributions(methane_thermo, ammonia_thermo, water_thermo, quantity="S");

# %% [markdown]
# **Question.** Of the three molecules, methane has the largest moments of inertia.
# Large moments of inertia mean many populated rotational levels. Why does methane
# nevertheless have the smallest rotational entropy?

# %% [markdown] answer
# Because of its symmetry. Methane is a regular tetrahedron: 12 rotations, the
# identity included, turn it into itself; for ammonia there are 3, for water 2.
# Orientations that differ only by such a rotation are indistinguishable and are
# counted once, so the rotational partition function is divided by the symmetry
# number $\sigma$ = 12, 3 or 2. The other contributions differ little: translation
# depends only on the mass and varies by 1.4 J/(mol K) between the three gases, and
# the vibrations are hardly excited at 298 K (less than 0.4 J/(mol K)).

# %% [markdown]
# ## Reading the code
#
# Look at the first code cell again. It contains most of the Python of this workshop:
#
# - `import thermolab as tl` loads the ThermoLab package under the short name `tl`.
# - `water = ...` gives a result the name `water`. Every later cell can use this name.
# - `"O"` in quotes is text. Without quotes, Python looks for something named `O`.
# - `tl.optfreq(water)` calls a function: its name, then its input in parentheses. The dot says that `optfreq` belongs to `tl`.
# - `water_thermo.S` reads one value of a result, here the entropy; `.H` and `.G` are the enthalpy and the free energy.
# - `print(f"... {water_thermo.S:.1f} ...")` prints text with a number in it, rounded to one decimal. These lines are always given.
# - Text after `#` is a comment for the reader.
#
# Python knows only the cells that have been run. After you change a cell, run it
# again, and then the cells below that use its results.
#
# ## Calculating
#
# `import numpy as np` loads NumPy, the package for numerical calculations, under
# the short name `np`; it supplies the natural logarithm `np.log` and the square
# root `np.sqrt`. The second line makes the Boltzmann constant and the Avogadro
# constant available under the names `K_B` and `N_A`, in SI units.

# %%
import numpy as np
from thermolab.constants import K_B, N_A

T = 298.15  # K
print(N_A * K_B)  # N k_B for one mole, in J/(mol K)
print(N_A * K_B * T / 1000)  # N k_B T in kJ/mol
print(N_A * K_B * T * np.log(10) / 1000)  # N k_B T ln 10 in kJ/mol

# %% [markdown]
# The last number is worth remembering: at 298 K, a change of $\Delta G$ by 5.7 kJ/mol
# changes an equilibrium constant by a factor of 10. Change `T` and run the cell again.
#
# Python is strict about spelling:
#
# | Write | Not | Reason |
# |---|---|---|
# | `298.15` | `298,15` | decimal point, not comma |
# | `2 * T` | `2T` | the multiplication sign is always written |
# | `10**3` | `10^3` | `**` is the power; `^` means something else (`10^3` gives 9) |
# | `1.0e5` | `1.0*10e5` | `e5` already means $\times 10^5$ |
# | `K_B` | `k_B` | capital and small letters are different |
#
# An error message does no harm: correct the cell and run it again.
#
# ### Exercise: Entropy and symmetry
#
# The symmetry number $\sigma$ contributes $-N k_\mathrm{B}\ln\sigma$ to the entropy. The
# line for water ($\sigma = 2$) is given. Write the lines for ammonia ($\sigma = 3$) and
# methane ($\sigma = 12$). The cell then prints the entropies without this contribution.

# %%
# HINT: Follow the line for water; only the number in the logarithm changes.
dS_water = -N_A * K_B * np.log(2)  # J/(mol K)
dS_ammonia = -N_A * K_B * np.log(3)  # BLANK
dS_methane = -N_A * K_B * np.log(12)  # BLANK

print(f"methane: S = {methane_thermo.S:.1f} J/(mol K), without the symmetry number {methane_thermo.S - dS_methane:.1f}")
print(f"ammonia: S = {ammonia_thermo.S:.1f} J/(mol K), without the symmetry number {ammonia_thermo.S - dS_ammonia:.1f}")
print(f"water:   S = {water_thermo.S:.1f} J/(mol K), without the symmetry number {water_thermo.S - dS_water:.1f}")

# %% [markdown]
# Without $\sigma$ the order would follow the number of atoms, and the value for
# methane would be too large by 20.7 J/(mol K). At 298 K, leaving out $\sigma$ shifts
# $G$ of methane by 6.2 kJ/mol and changes the equilibrium constant of a reaction that
# forms one methane molecule by a factor of 12.
#
# This is the question of the workshop: **how large is the effect of each model
# assumption on $G$?**
#
# ## If something breaks
#
# Most problems come from cells that ran in a different order than they appear.
#
# 1. Click on the cell where you want to continue.
# 2. Choose **Kernel → Restart Kernel and Run up to Selected Cell** in the menu.
#
# This starts Python afresh and runs all cells above, in order. Finished calculations
# are stored, so it takes seconds. It stops at an unfinished exercise: complete it, or
# copy the code from **Solution** (inside the last hint) into the exercise cell.
#
# A text cell that suddenly shows its raw text, with `#` and `$` signs, was
# double-clicked. `Shift + Enter` shows it formatted again; nothing is lost.
#
# ## Continue
#
# Go to [Part 1: From structure to $G$](01_structure_to_G.ipynb). Work at your own
# pace; nobody has to finish a part within a session.
#
# The boxes below are for looking things up. You do not need to read them now.

# %% [markdown] answer: The parts of the workshop
# | Part | Topic |
# |---|---|
# | [1](01_structure_to_G.ipynb) | From structure to $G$ |
# | [2](02_reactions.ipynb) | Reactions and equilibrium constants |
# | [3](03_soft_modes.ipynb) | Weakly bound complexes |
# | [4](04_internal_rotation.ipynb) | Molecules with methyl groups |
# | [5](05_conformers.ipynb) | The entropy of hexane |
# | [6](06_solution.ipynb) | Free energies in solution |
# | [7](07_explicit_solvent.ipynb) | Explicit solvent molecules |
# | [8](08_failures.ipynb) | When calculations go wrong |
# | [9](09_project.ipynb) | Your own project (optional, for afterwards) |
#
# Sections marked **optional** and **Going further** at the end of a part are for those
# who are done early. Calculations use the semiempirical method GFN2-xTB unless stated
# otherwise.

# %% [markdown] answer: SMILES
# - Atoms are written with their element symbols: `C`, `N`, `O`, `Cl`. No counts: `C` is methane, `CH4` is not a SMILES string.
# - Hydrogen atoms and single bonds are left out; `=` is a double, `#` a triple bond.
# - Branches stand in parentheses: `CC(=O)O` is acetic acid, CH₃–C(=O)–OH.
# - Rings are closed by two equal digits: `C1CCCCC1` is cyclohexane.
# - Lowercase letters are aromatic atoms: `c1ccccc1` is benzene.
# - Charges and explicit hydrogen atoms stand in square brackets: `[OH-]`, `[NH4+]`, `[HH]`.
# - In Python, a SMILES string is written in quotes: `"CC(=O)O"`.
#
# | SMILES | Molecule | SMILES | Molecule |
# |---|---|---|---|
# | `O` | water, H₂O | `C=C` | ethene, C₂H₄ |
# | `N` | ammonia, NH₃ | `C#N` | hydrogen cyanide, HCN |
# | `C` | methane, CH₄ | `O=C=O` | carbon dioxide, CO₂ |
# | `CC` | ethane, C₂H₆ | `c1ccccc1` | benzene, C₆H₆ |
#
# Always look at the 3D view: it shows whether the string describes the intended molecule.

# %% [markdown] answer: Constants and units
# A line such as `from thermolab.constants import K_B, N_A` makes constants available
# in a notebook under the names of the first column; each part does this in its
# first code cell.
#
# | Name | Meaning | Value |
# |---|---|---|
# | `K_B` | Boltzmann constant $k_\mathrm{B}$ | $1.380649\times10^{-23}$ J/K |
# | `H` | Planck constant $h$ | $6.62607015\times10^{-34}$ J s |
# | `N_A` | Avogadro constant $N_\mathrm{A}$ | $6.02214076\times10^{23}$ mol⁻¹ |
# | `C_CM` | speed of light $c$ in cm/s | $2.99792458\times10^{10}$ cm/s |
# | `R` | $N_\mathrm{A} k_\mathrm{B}$ | 8.314 J/(mol K) |
# | `AMU` | atomic mass unit | $1.66054\times10^{-27}$ kg |
# | `ANGSTROM` | 1 Å in m | $10^{-10}$ m |
# | `HARTREE_KJ_PER_MOL` | 1 Hartree in kJ/mol | 2625.5 |
#
# Tables and printed results are per mole: kJ/mol for energies, J/(mol K) for entropies.
# `H` alone is the Planck constant; `.H` after a result, as in `water_thermo.H`, is the
# enthalpy.

# %% [markdown] answer: Notebook and Python, further details
# - **New cell:** the button `+` in the toolbar adds an empty cell below the selected one.
# - **Help:** a name followed by a question mark, as `tl.thermochemistry?`, shows what a function does and which options it has.
# - **Options:** `tl.thermochemistry(water_result, T=500)`: further inputs are written as `name=value`, separated by commas.
# - **Several values:** an array holds several numbers; arithmetic acts on all of them. `values[0]` is the first one (counting starts at 0).
# - **Names with values:** curly braces pair names with values, `{"H": 2.014, "O": 15.995}`; this is called a dictionary.
# - **A function of your own:** `def name(x):`, then indented lines; the text in triple quotes below the `def` line describes the function, and `return` gives the result back.
# - **Check of the installation:** run `tl.check()` in an empty cell. The output must end with `All good.`; otherwise show it to the instructor.
