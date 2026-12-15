# %% [markdown]
# # Part 7: Explicit solvent molecules
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** In Part 6 the continuum under-solvated small ions by 30 to 90 kJ/mol. Here the
# first solvation shell becomes part of the molecule: the ion and a few water molecules
# are calculated together, in the continuum. How many water molecules does an ion need?
# After this part you can
#
# - build a microsolvated ion and embed it in a continuum,
# - account for the solvent molecules that a reaction takes from the liquid,
# - judge whether a result has converged with the number of explicit molecules.
#
# The test case is the autoprotolysis of water,
#
# $$\mathrm{2\,H_2O \rightleftharpoons H_3O^+ + OH^-},\qquad \Delta_\mathrm{r}G = 99.8\ \mathrm{kJ/mol\ (measured,\ all\ species\ at\ 1\ mol/L)}.$$
#
# The first cell loads NumPy, matplotlib, ThermoLab with `viz`, and constants.

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import HARTREE_KJ_PER_MOL, K_B, N_A

T = 298.15  # K

# %% [markdown]
# ## A cluster
#
# `tl.microsolvate(ion, n, solvent="water")` docks $n$ water molecules to the ion, one
# after the other, and optimises the cluster with GFN2-xTB in the continuum ALPB. The
# result has geometry and wavenumbers, like the result of `tl.optfreq`.

# %%
h3o = tl.Molecule.from_smiles("[OH3+]", name="H3O+")
oh = tl.Molecule.from_smiles("[OH-]", name="OH-")

h3o_cluster = tl.microsolvate(h3o, 3, solvent="water")
viz.view(h3o_cluster)

# %% [markdown]
# ## Water from the liquid
#
# With $n$ water molecules per ion the reaction reads
#
# $$\mathrm{(2+2n)\,H_2O \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}.$$
#
# Each species is put at 1 mol/L with the cycle of Part 6. `G_solution` does this; `vib`
# chooses the vibrational model, by default the quasi-RRHO model of Part 3, because the
# clusters have soft modes. Now $2 + 2n$ molecules become two, so the shift of 7.96 kJ/mol
# no longer cancels.

# %%
shift = tl.standard_state_shift()  # 1 bar -> 1 mol/L


def G_solution(result, vib="grimme"):
    """G in kJ/mol of one species at 1 mol/L in water."""
    return tl.thermochemistry(result, vib=vib).G + shift


water = tl.optfreq(tl.Molecule.from_smiles("O", name="H2O"), solvent="water")

# %% [markdown]
# One more correction is needed. The measured 99.8 kJ/mol refers the two reacting water
# molecules to 1 mol/L, like the ions. The $2n$ water molecules in the clusters, however,
# are taken from the liquid, where water is at 55.3 mol/L. At the higher concentration a
# molecule has the higher free energy, by $N k_\mathrm{B}T\ln 55.3$ per mole: taking it from
# the liquid is cheaper by this amount than taking it from a solution at 1 mol/L.
#
# $$\Delta_\mathrm{r}G = G_\text{products} - G_\text{reactants} - 2n\,N k_\mathrm{B}T\ln 55.3$$
#
# ### Exercise: The reaction with explicit water
#
# Compute the correction per water molecule in kJ/mol, and complete the function: the free
# energy of the $2 + 2n$ water molecules of the reactants, and $\Delta_\mathrm{r}G$.

# %%
# HINT: $N k_\mathrm{B} T$ for one mole is `N_A * K_B * T` in J/mol; multiply by `np.log(55.3)` and divide by 1000.
liquid = N_A * K_B * T * np.log(55.3) / 1000  # BLANK


def autoprotolysis(n, vib="grimme"):
    """ΔG in kJ/mol of (2 + 2n) H2O -> H3O+(H2O)n + OH-(H2O)n in water."""
    cation = tl.microsolvate(h3o, n, solvent="water")
    anion = tl.microsolvate(oh, n, solvent="water")
    G_products = G_solution(cation, vib) + G_solution(anion, vib)
    # HINT: The reactants are $2 + 2n$ water molecules, each with the free energy `G_solution(water, vib)`.
    # HINT: $\Delta G$ is products minus reactants, minus $2n$ times `liquid` (the formula above the exercise).
    G_reactants = (2 + 2 * n) * G_solution(water, vib)  # BLANK
    dG = G_products - G_reactants - 2 * n * liquid  # BLANK
    return dG


print(f"correction: {liquid:.2f} kJ/mol per water molecule from the liquid")
print(f"bare ions:            ΔG = {autoprotolysis(0):.1f} kJ/mol")
print(f"one water per ion:    ΔG = {autoprotolysis(1):.1f} kJ/mol, measured 99.8 kJ/mol")

# %% [markdown]
# The first water molecule per ion removes 72 kJ/mol of the error.
#
# ## How many water molecules?
#
# The next cell calculates $\Delta_\mathrm{r}G$ for 0 to 6 water molecules per ion; it takes
# about a minute on the hub. The first new line applies your function to each
# $n = 0, 1, \ldots, 6$ and collects the results in an array; `np.argmin` gives the position
# of the smallest one. With how many water molecules per ion will $\Delta_\mathrm{r}G$ come
# closest to the measured 99.8 kJ/mol?

# %%
dG_explicit = np.array([autoprotolysis(n) for n in range(7)])
closest = int(np.argmin(dG_explicit))

my_estimate = None  # water molecules per ion
tl.estimate("water molecules per ion closest to the measurement", my_estimate, closest, tolerance=0.5)

# %% [markdown]
# If a warning about an imaginary mode appears: an outer water molecule of one cluster turns
# almost freely, and its mode is left out (Part 8). You do not need to understand the code
# of the next cell.

# %%
fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
ax.plot(range(7), dG_explicit, "o-", label="GFN2-xTB / ALPB")
ax.axhline(99.8, color="0.4", ls="--", lw=0.8, label="measured")
ax.set_ylim(0, 300)
ax.set_xlabel("water molecules per ion, n")
ax.set_ylabel(r"$\Delta_\mathrm{r}G$ / kJ mol$^{-1}$")
ax.legend(frameon=False);

# %% [markdown]
# Three water molecules bring $\Delta_\mathrm{r}G$ down from 242 to 142 kJ/mol. After that it
# rises again, to 213 kJ/mol with six. A converged result would stop changing; this one
# does not even settle.
#
# Browse the clusters; you do not need to understand the code.

# %%
@viz.sliders(ion=["H3O+", "OH-"], n=(0, 6))
def show_cluster(ion="H3O+", n=4):
    cluster = tl.microsolvate(h3o if ion == "H3O+" else oh, n, solvent="water")
    print(f"{ion} with {n} water molecule(s): ΔG of the reaction {dG_explicit[n]:.1f} kJ/mol")
    viz.view(cluster)

# %% [markdown]
# **Question.** Where do the fourth to sixth water molecules sit?

# %% [markdown] answer
# In the second shell. The first three molecules bind directly to the ion: each O–H bond of
# H₃O⁺ donates a hydrogen bond, and OH⁻ accepts three. Their O···O distance is 2.6 Å,
# shorter than the 2.8 Å in liquid water, because the charge makes these hydrogen bonds
# strong. Further molecules bind to the first shell, about 4 to 6 Å from the oxygen atom of the
# ion; only OH⁻ takes a fourth close neighbour (2.7 to 2.9 Å, from five molecules on).

# %% [markdown]
# ## Why does $\Delta_\mathrm{r}G$ rise?
#
# From three to six water molecules per ion, every added molecule costs about 12 kJ/mol. Is
# this the fault of the ions? A control experiment tells: do the same without an ion. Take
# one water molecule in water and surround it with $n$ more:
#
# $$\mathrm{H_2O} + n\,\mathrm{H_2O(liquid)} \rightarrow \mathrm{H_2O(H_2O)_n} .$$
#
# **Question.** What should this reaction cost?

# %% [markdown] answer
# About nothing. A water molecule in liquid water is surrounded by water molecules anyway;
# the calculation only describes some of them explicitly instead of by the continuum.

# %% [markdown]
# ### Exercise: The control experiment
#
# Complete the function `control` for the reaction above. It works like `autoprotolysis`, with
# one cluster and $n$ molecules from the liquid.

# %%
h2o = tl.Molecule.from_smiles("O", name="H2O")


def control(n):
    """ΔG in kJ/mol of H2O + n H2O(liquid) -> H2O(H2O)n in water."""
    cluster = tl.microsolvate(h2o, n, solvent="water")
    # HINT: The reactants are $1 + n$ water molecules, each with the free energy `G_solution(water)`.
    # HINT: Product minus reactants, minus $n$ times `liquid`: `G_solution(cluster) - (1 + n) * G_solution(water) - n * liquid`.
    dG = G_solution(cluster) - (1 + n) * G_solution(water) - n * liquid  # BLANK
    return dG


dG_control = np.array([control(n) for n in range(7)])
print("control ΔG / kJ/mol:", np.round(dG_control))

# %% [markdown]
# **Question.** Are the ions to blame?

# %% [markdown] answer
# No. Without any ion, each added water molecule costs about 11 kJ/mol as well. The culprit is
# the description of water itself. A large part of it is the continuum: ALPB gives −38.0 kJ/mol
# for the solvation of one water molecule (Part 6), measured are −26.4. A molecule that leaves
# the continuum for a cluster loses some of this unearned stabilisation.

# %% [markdown]
# ## The repair
#
# You know the trick from Part 6: let the error cancel. If the two reacting water molecules
# get the same environment as the ions, the same number of explicit molecules stands on both
# sides:
#
# $$\mathrm{2\,H_2O(H_2O)_n \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}$$
#
# ### Exercise: Equal surroundings
#
# This reaction is the first one minus twice the control reaction. Compute its
# $\Delta_\mathrm{r}G$ for all $n$ in one line from `dG_explicit` and `dG_control`; arithmetic with
# arrays acts on each element.

# %%
# HINT: "Minus twice the control reaction" holds for the free energies as well.
# HINT: The line starts with `dG_explicit - 2 *`.
dG_equal = dG_explicit - 2 * dG_control  # BLANK

print("equal surroundings, ΔG / kJ/mol:", np.round(dG_equal))

# %% [markdown]
# The next cell draws both series, and for comparison the first reaction with density
# functional theory (B3LYP-D4/def2-TZVPD in C-PCM, reference data for up to three water
# molecules per ion). You do not need to understand the code.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
cations = ["hydronium", "hydronium with 1 water", "hydronium with 2 waters", "hydronium with 3 waters"]
anions = ["hydroxide", "hydroxide with 1 water", "hydroxide with 2 waters", "hydroxide with 3 waters"]
G_water_dft = G_solution(tl.reference.load("water", LEVEL, solvent="water"))
dG_dft = []
for n in range(4):
    G_products = G_solution(tl.reference.load(cations[n], LEVEL, solvent="water")) + G_solution(
        tl.reference.load(anions[n], LEVEL, solvent="water")
    )
    dG_dft.append(G_products - (2 + 2 * n) * G_water_dft - 2 * n * liquid)

fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
ax.plot(range(7), dG_explicit, "o-", color="0.7", label="GFN2-xTB / ALPB, water from the liquid")
ax.plot(range(7), dG_equal, "o-", label="GFN2-xTB / ALPB, equal surroundings")
ax.plot(range(4), dG_dft, "s-", label="B3LYP-D4 / C-PCM, water from the liquid")
ax.axhline(99.8, color="0.4", ls="--", lw=0.8, label="measured")
ax.set_ylim(0, 300)
ax.set_xlabel("water molecules per ion, n")
ax.set_ylabel(r"$\Delta_\mathrm{r}G$ / kJ mol$^{-1}$")
ax.legend(frameon=False, fontsize=8);

# %% [markdown]
# With equal surroundings the rise is gone. The result falls from 242 to 85 kJ/mol with the first
# three water molecules, the first shell, and then levels off near 75 kJ/mol. The error has
# shrunk from 142 to about 25 kJ/mol, and no measured value was needed for the repair.
#
# **Question.** The series has nearly converged. Is the result therefore correct?

# %% [markdown] answer
# No. It is still 25 kJ/mol, four powers of ten in $K$, below the measurement. Adding water
# molecules removes only the error of the first shell. The errors of GFN2-xTB, of the
# continuum around the cluster, and of using a single structure for each cluster remain.

# %%
tl.budget.add("bare ions instead of six explicit waters per ion", dG_equal[0] - dG_equal[6], "autoprotolysis, GFN2-xTB/ALPB", part=7)
tl.budget.plot();

# %% [markdown]
# ## What to take away
#
# - The continuum fails in the first solvation shell of small ions. Explicit water molecules there remove most of the error.
# - A solvent molecule taken from the liquid brings a change of reference state with it, and the error of the continuum for the solvent itself.
# - A control experiment, the same calculation without the ion, shows where an error comes from. With equal surroundings on both sides it largely cancels.
# - Converged is not the same as correct.
#
# **To discuss.** Why not three hundred water molecules, with no continuum at all? What would
# you have to compute then?

# %% [markdown] answer
# With hundreds of water molecules the number of arrangements of similar energy is far too
# large for one minimum or a list of conformers. The free energy has to be sampled, with
# molecular dynamics or Monte Carlo and a force field or a fast electronic-structure method,
# and differences of free energies follow from thermodynamic integration or free energy
# perturbation.

# %% [markdown]
# ## Going further (open)
#
# - **Explicit water for the p$K_\mathrm{a}$.** Microsolvate acetate and acetic acid (three waters each) and recompute the direct p$K_\mathrm{a}$ of Part 6 with H₃O⁺(H₂O)₃ as the product and GFN2-xTB/ALPB throughout. Do not forget the correction for the water molecules.
# - **Another ion.** Microsolvate ammonium (`[NH4+]`) or chloride (`[Cl-]`) and follow $G$ per added water. For which ion does the first shell matter least, and why?
# - **Another continuum.** A second continuum model of xtb, CPCM-X, gives single-point energies: `tl.singlepoint(result.molecule, solvent="cpcmx:water")`. Repeat both series with it. Does $\Delta_\mathrm{r}G$ still rise after three water molecules?

# %% [markdown] answer: Notes on these questions
# p$K_\mathrm{a}$: the direct route improves by many units, because both ions now carry their
# first shell; cluster structures and soft modes limit the accuracy. Other ions: large ions with spread-out
# charge, such as chloride, gain least. With
# CPCM-X, whose error for a single water molecule is smaller (6 kJ/mol) and has the opposite
# sign, the first series hardly rises: it stays between 80 and 93 kJ/mol from one water
# molecule on. With equal surroundings both models level off near 70 kJ/mol.
