# %% [markdown]
# # Part 7: Explicit solvent molecules
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** In Part 6 the continuum gave solvation free energies of small ions that were too
# weak by 30 to 90 kJ/mol. Here the first solvation shell becomes part of the molecule: the
# ion and a few water molecules are calculated together, in the continuum. How many water
# molecules does an ion need? After this part you can
#
# - say where a water molecule binds to a cation and to an anion, and why a continuum misses it,
# - build a microsolvated ion and embed it in a continuum,
# - account for the solvent molecules that a reaction takes from the liquid,
# - judge whether a result has converged with the number of explicit molecules.
#
# The test case is the autoprotolysis of water,
#
# $$\mathrm{2\,H_2O \rightleftharpoons H_3O^+ + OH^-},\qquad \Delta_\mathrm{r}G = 99.8\ \mathrm{kJ/mol\ (measured,\ all\ species\ at\ 1\ mol/L)}.$$
#
# All calculations of this part use GFN2-xTB. Each step says whether it runs in the gas phase
# or in the continuum ALPB of Part 6.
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
# ## Be the docking program
#
# What does a single water molecule add to an ion in the continuum? Find out by hand: place one
# water molecule next to H₃O⁺ or OH⁻ and look for the position of lowest energy.
#
# - `distance`: the O···O distance in Å.
# - `direction`: where the water molecule sits, seen from the oxygen atom of the ion. 0° points
#   along an O–H bond of the ion, 180° straight away from it. In the picture 0° points to the
#   right, along the O–H bond in the plane of the screen, and the angle grows anticlockwise. The
#   water molecule lies in this plane.
# - `turn`: how the water molecule is turned about its own oxygen atom. 0°: its oxygen atom
#   faces the ion, both hydrogen atoms point away. ±180°: both hydrogen atoms point towards the
#   ion.
#
# Both molecules keep the shapes from an optimisation in the continuum. For each position the
# cell computes one GFN2-xTB energy of the pair in the continuum and prints the interaction
# energy: the energy of the pair minus the energies of the two separate molecules, all three in
# the continuum. A negative value means that the pair holds together. Dashed lines are hydrogen
# bonds, and the oxygen atom of the ion is blue.
#
# Find the lowest energy for each ion; the cell remembers the lowest one so far. Each step takes a
# fraction of a second.

# %%
h3o = tl.Molecule.from_smiles("[OH3+]", name="H3O+")
oh = tl.Molecule.from_smiles("[OH-]", name="OH-")
h2o = tl.Molecule.from_smiles("O", name="H2O")
alone = {m.name: tl.optimize(m, solvent="water") for m in (h3o, oh, h2o)}  # in the continuum

game = tl.placement.DockingGame([alone["H3O+"], alone["OH-"]], alone["H2O"])
game.play()

# %% [markdown]
# **Your score.** The next cell compares your lowest energies with the lowest that the two molecules
# can reach with their shapes held fixed. The program is free to move the water molecule out of the
# plane of the sliders, but the sliders come within 5 kJ/mol of it, which is enough for 3 points.
# Your best attempt counts: go back, improve, and run the cell again.

# %%
game.score()

# %% [markdown]
# **Question.** Where does the water molecule sit at the lowest energy next to the cation, and
# where next to the anion? What does the continuum know about these positions?

# %% [markdown] answer
# H₃O⁺ donates a hydrogen bond: one of its O–H bonds points at the oxygen atom of the water
# molecule (direction 0°, turn 0°), with O···O = 2.6 Å. Between two O–H bonds (direction 240°) the
# energy is only about half as negative. OH⁻ accepts a hydrogen bond: the water molecule points one of
# its O–H bonds at the oxygen atom of the ion, from the side (direction 90° with turn 120°, or the
# mirror image, 270° with −120°), with O···O = 2.5 Å. Both bonds are short and strong, worth about
# 40 kJ/mol on top of the continuum. The continuum knows the charges of the atoms and the shape of
# the cavity, and ALPB adds an average correction for hydrogen bonds to each atom. But there is no
# partner molecule at a definite distance and in a definite direction.

# %% [markdown]
# ## What a program finds
#
# `tl.microsolvate(ion, n, solvent="water")` does this search for you, and lets all atoms move.
# It adds $n$ water molecules one after the other: each one is placed 32 times at random around
# the ion, every placement is optimised in the gas phase, and the lowest structure is kept. The
# final cluster is optimised once more in the continuum, where its wavenumbers are also computed.
# The result has geometry and wavenumbers, like the result of `tl.optfreq`.
#
# The next cell compares, for one water molecule, your rigid pairs with the relaxed clusters. The
# interaction energy of a relaxed cluster is its energy minus those of the separately optimised
# molecules, all in the continuum. You do not need to understand the code of this cell.

# %%
rigid = {ion: tl.placement.rigid_optimum(alone[ion], alone["H2O"]) for ion in ("H3O+", "OH-")}
relaxed = {ion: tl.microsolvate(m, 1, solvent="water") for ion, m in (("H3O+", h3o), ("OH-", oh))}
structures = {}
for ion, cluster in relaxed.items():
    energy = (cluster.energy - alone[ion].energy - alone["H2O"].energy) * HARTREE_KJ_PER_MOL
    oxygens = [i for i, s in enumerate(cluster.molecule.symbols) if s == "O"]
    shared = min(
        (i for i, s in enumerate(cluster.molecule.symbols) if s == "H"),
        key=lambda h: max(cluster.molecule.distance(h, o) for o in oxygens),
    )  # the hydrogen atom between the two oxygen atoms
    apart = sorted(cluster.molecule.distance(shared, o) for o in oxygens)
    print(f"{ion}·H2O: rigid {rigid[ion][1]:6.1f} kJ/mol, relaxed {energy:6.1f} kJ/mol; "
          f"H between the oxygen atoms {apart[0]:.2f} and {apart[1]:.2f} Å from them")  # fmt: skip
    structures[f"{ion}·H2O, rigid"] = rigid[ion][0]
    structures[f"{ion}·H2O, relaxed"] = cluster
viz.view(structures)

# %% [markdown]
# The relaxed energies are lower because atoms can move that the sliders held fixed, above all the
# proton between the two oxygen atoms. In OH⁻·H₂O it sits in the middle: the two molecules share
# it. This detail depends on the method. With density functional theory (B3LYP-D4/C-PCM) it is
# the other way round: H₃O⁺·H₂O shares its proton equally, 1.20 and 1.22 Å from the two oxygen atoms
# (the *Zundel ion*, H₅O₂⁺), and OH⁻·H₂O does not (1.06 and 1.46 Å).
#
# ## Water from the liquid
#
# With $n$ water molecules per ion the reaction reads
#
# $$\mathrm{(2+2n)\,H_2O \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}.$$
#
# Two of the water molecules on the left react; the other $2n$ only move into the clusters.
# Two corrections put the calculated free energies on the scale of the measured 99.8 kJ/mol.
#
# **1. Every species at 1 mol/L.** The calculation gives $G$ at 1 bar; the shift of Part 6,
# 7.96 kJ/mol, converts it to 1 mol/L. The function `G_solution` below adds it. Now $2 + 2n$
# molecules become two, so the shifts no longer cancel. Every species is optimised and its
# wavenumbers are computed in the continuum; `tl.thermochemistry` adds the thermal contributions
# from them, with the quasi-RRHO model of Part 3 for the vibrations, because the clusters have
# soft modes.
#
# **2. The $2n$ extra water molecules come from the liquid.** The measured value refers the
# two reacting water molecules to 1 mol/L, like the ions. The $2n$ others are taken from
# liquid water, where the concentration of water is 55.3 mol/L. The free energy of a
# dissolved species rises with its concentration, so a mole of water in the liquid has a free
# energy higher by $N k_\mathrm{B}T\ln 55.3$ than at 1 mol/L.

# %%
shift = tl.standard_state_shift()  # 1 bar -> 1 mol/L


def G_solution(result):
    """G in kJ/mol of one species at 1 mol/L in water."""
    return tl.thermochemistry(result, vib="grimme").G + shift


water = tl.optfreq(h2o, solvent="water")  # in the continuum

# %% [markdown]
# ### Exercise: The reaction with explicit water
#
# How much does one water molecule per ion change $\Delta_\mathrm{r}G$? For $n = 1$ the reaction is
#
# $$\mathrm{4\,H_2O \rightleftharpoons H_3O^+(H_2O) + OH^-(H_2O)} :$$
#
# two of the four water molecules react, two come from the liquid. The function `autoprotolysis(n)`
# does this for any $n$; the clusters and `G_products` are given. Complete
#
# 1. `liquid`: the extra free energy of one mole of water in the liquid, $N k_\mathrm{B}T\ln 55.3$, in kJ/mol;
# 2. `G_reactants`: $2 + 2n$ water molecules, each `G_solution(water)`, plus `liquid` for each of the $2n$ molecules from the liquid;
# 3. `dG`: products minus reactants.

# %%
# HINT: $N k_\mathrm{B} T$ for one mole is `N_A * K_B * T` in J/mol. The natural logarithm is `np.log`; divide by 1000 for kJ/mol.
liquid = N_A * K_B * T * np.log(55.3) / 1000  # BLANK


def autoprotolysis(n):
    """ΔG in kJ/mol of (2 + 2n) H2O -> H3O+(H2O)n + OH-(H2O)n in water."""
    cation = tl.microsolvate(h3o, n, solvent="water")
    anion = tl.microsolvate(oh, n, solvent="water")
    G_products = G_solution(cation) + G_solution(anion)
    # HINT: The number of water molecules times the free energy of one, `(2 + 2 * n) * G_solution(water)`, and then the extra free energy of those from the liquid.
    # HINT: The second term is `2 * n * liquid`, with a plus sign: water in the liquid lies higher than at 1 mol/L. If $\Delta G$ for one water per ion is 210 kJ/mol, the sign is wrong.
    G_reactants = (2 + 2 * n) * G_solution(water) + 2 * n * liquid  # BLANK
    dG = G_products - G_reactants  # BLANK
    return dG


print(f"correction: {liquid:.2f} kJ/mol per water molecule from the liquid")
print(f"bare ions:            ΔG = {autoprotolysis(0):.1f} kJ/mol")
print(f"one water per ion:    ΔG = {autoprotolysis(1):.1f} kJ/mol, measured 99.8 kJ/mol")

# %% [markdown]
# The first water molecule per ion removes 72 kJ/mol of the error.
#
# ## How many water molecules?
#
# Do more water molecules always help? Think of the hydrogen bonds that each ion can form, and where
# further water molecules would have to go.
#
# **With how many water molecules per ion, $n$ from 0 to 6, will $\Delta_\mathrm{r}G$ come
# closest to the measured 99.8 kJ/mol?** Write a whole number in place of `None`.
#
# The cell applies your function to each $n = 0, 1, \ldots, 6$ and collects the results in an
# array. It takes about a minute on the hub: as long as `[*]` stands to the left of the cell,
# it is running. Start it and read *Under the hood* below meanwhile.

# %%
my_estimate = None  # water molecules per ion

dG_explicit = np.array([autoprotolysis(n) for n in range(7)])
closest = int(np.argmin(np.abs(dG_explicit - 99.8)))  # position of the value closest to 99.8
tl.estimate("water molecules per ion closest to the measurement", my_estimate, closest, tolerance=0.5)

# %% [markdown] answer: Under the hood: what tl.microsolvate does
# ThermoLab uses xtb in two stages. Take H₃O⁺ with one water molecule. After a gas-phase optimisation
# of the ion and of the water molecule, the first stage places a water molecule
# 32 times at random around the ion and optimises each placement in the gas phase; for each one
# the command is
#
# ```
# xtb start.xyz --opt normal --gfn 2 --chrg 1 --uhf 0
# ```
#
# `--chrg 1` is the charge of the cluster, `--uhf 0` the number of unpaired electrons. The
# lowest of the 32 structures is kept, and the next water molecule is placed around it. The final
# cluster is optimised in the continuum and its Hessian computed:
#
# ```
# xtb cluster.xyz --ohess tight --gfn 2 --chrg 1 --uhf 0 --alpb water
# ```
#
# If this ends at a saddle point, ThermoLab steps along the imaginary mode and optimises again
# (`tl.to_minimum`, Part 8). The result is one low-lying cluster from a limited search, not a
# proof that no lower one exists.

# %% [markdown]
# The next cell draws $\Delta_\mathrm{r}G$ against $n$ and shows the cluster of the marked point;
# the menu selects the ion, the slider $n$. Dashed lines are hydrogen bonds. You do not need to
# understand the code. (If a warning about a small imaginary mode appeared above: it changes
# $\Delta_\mathrm{r}G$ by about 1 kJ/mol here. Part 8 returns to such modes.)

# %%
@viz.sliders(ion=["H3O+", "OH-"], n=(0, 6))
def show_series(ion="H3O+", n=3):
    fig, ax = plt.subplots(figsize=(5.5, 2.6), layout="constrained")
    ax.plot(range(7), dG_explicit, "o-", label="GFN2-xTB / ALPB")
    ax.plot(n, dG_explicit[n], "o", ms=13, mfc="none", mec="C3", mew=2, label=f"n = {n}")
    ax.axhline(99.8, color="0.4", ls="--", lw=0.8, label="measured")
    ax.set_ylim(0, 300)
    ax.set_xlabel("water molecules per ion, n")
    ax.set_ylabel(r"$\Delta_\mathrm{r}G$ / kJ mol$^{-1}$")
    ax.legend(frameon=False)
    print(f"{ion} with {n} water molecule(s), in the continuum")
    viz.view(tl.microsolvate(h3o if ion == "H3O+" else oh, n, solvent="water"), height=280)

# %% [markdown]
# **Question.** A converged result stops changing when more water molecules are added. Has this
# one converged?

# %% [markdown] answer
# No. Three water molecules per ion bring $\Delta_\mathrm{r}G$ down from 242 to 142 kJ/mol. After
# that it rises again, to 213 kJ/mol with six. The series does not even settle.

# %% [markdown]
# **Question.** How many water molecules bind directly to each ion, and where do the others sit?

# %% [markdown] answer
# Three bind directly: each O–H bond of H₃O⁺ donates a hydrogen bond, and OH⁻ accepts three. Their
# O···O distance is 2.6 Å, shorter than the 2.8 Å in liquid water, because the charge makes these
# hydrogen bonds strong. The fourth to sixth molecules bind to the first shell, 3.5 to 6 Å
# from the oxygen atom of the ion; only OH⁻ takes a fourth close neighbour (2.7 to 2.9 Å, from
# five molecules on).

# %% [markdown]
# ## A control experiment
#
# Is the behaviour of the series the fault of the ions? A control experiment tells: do the same
# without an ion. Take one water molecule in water and surround it with $n$ more from the liquid:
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
# Complete the function `control` for the reaction above. It follows `autoprotolysis`, with one
# cluster as the product and $1 + n$ water molecules as the reactants, $n$ of them from the
# liquid. The last line applies it to $n = 0$ to 6 and takes about half a minute on the hub
# (`[*]`).

# %%
def control(n):
    """ΔG in kJ/mol of H2O + n H2O(liquid) -> H2O(H2O)n in water."""
    cluster = tl.microsolvate(h2o, n, solvent="water")
    # HINT: As in `autoprotolysis`, with $1 + n$ water molecules instead of $2 + 2n$, and $n$ of them from the liquid.
    # HINT: The product is the cluster: `G_solution(cluster)`, minus the reactants.
    G_reactants = (1 + n) * G_solution(water) + n * liquid  # BLANK
    dG = G_solution(cluster) - G_reactants  # BLANK
    return dG


dG_control = np.array([control(n) for n in range(7)])
print("control ΔG / kJ/mol:", np.round(dG_control))

# %% [markdown]
# The clusters of the control experiment, each optimised in the continuum. You do not need to
# understand the code.

# %%
@viz.sliders(n=(0, 6))
def show_control(n=3):
    print(f"H2O with {n} more water molecule(s): ΔG = {dG_control[n]:.1f} kJ/mol")
    viz.view(tl.microsolvate(h2o, n, solvent="water"))

# %% [markdown]
# **Question.** Are the ions to blame?

# %% [markdown] answer
# No. Without any ion, each added water molecule costs about 11 kJ/mol, as in the first series from
# three to six water molecules. The culprit is
# the description of water itself. A large part of it is the continuum: ALPB gives −38.0 kJ/mol
# for the solvation free energy of one water molecule (Part 6), measured are −26.4 kJ/mol. A
# molecule that moves from the continuum into a cluster has less surface in contact with the
# continuum and loses part of this excess of 11.6 kJ/mol.

# %% [markdown]
# ## Equal surroundings
#
# The control reaction measures what it costs in this model to move water molecules from the
# continuum into a cluster. If the two reacting water molecules get the same surroundings as
# the ions, this cost stands on both sides of the reaction:
#
# $$\mathrm{2\,H_2O(H_2O)_n \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}$$
#
# The menu shows the species of this reaction for $n = 3$, all optimised in the continuum. You do
# not need to understand the code.

# %%
viz.view({
    "reactant (twice): H2O(H2O)3": tl.microsolvate(h2o, 3, solvent="water"),
    "product: H3O+(H2O)3": tl.microsolvate(h3o, 3, solvent="water"),
    "product: OH-(H2O)3": tl.microsolvate(oh, 3, solvent="water"),
})

# %% [markdown]
# ### Exercise: Equal surroundings
#
# Does the series converge when both sides have the same number of explicit water molecules?
# You need no new calculation: the new reaction is a sum of two you have computed.
#
# $$\begin{aligned}
# 2\,\mathrm{H_2O(H_2O)_n} &\rightarrow 2\,\mathrm{H_2O} + 2n\,\mathrm{H_2O(liquid)} && \text{the control reaction, backwards and twice}\\
# 2\,\mathrm{H_2O} + 2n\,\mathrm{H_2O(liquid)} &\rightarrow \mathrm{H_3O^+(H_2O)_n + OH^-(H_2O)_n} && \text{the first reaction}
# \end{aligned}$$
#
# Free energies add like the reactions. Compute $\Delta_\mathrm{r}G$ of the new reaction for all
# $n$ in one line from `dG_explicit` and `dG_control`; arithmetic with arrays acts on each element.

# %%
# HINT: A reaction run backwards has $-\Delta_\mathrm{r}G$; twice the reaction has twice its $\Delta_\mathrm{r}G$.
# HINT: The line starts with `dG_explicit - 2 *`.
dG_equal = dG_explicit - 2 * dG_control  # BLANK

print("equal surroundings, ΔG / kJ/mol:", np.round(dG_equal))

# %% [markdown]
# The next cell draws both series. You do not need to understand the code.

# %%
fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
ax.plot(range(7), dG_explicit, "o-", color="0.7", label="water from the liquid")
ax.plot(range(7), dG_equal, "o-", label="equal surroundings")
ax.axhline(99.8, color="0.4", ls="--", lw=0.8, label="measured")
ax.set_ylim(0, 300)
ax.set_xlabel("water molecules per ion, n")
ax.set_ylabel(r"$\Delta_\mathrm{r}G$ / kJ mol$^{-1}$")
ax.legend(frameon=False);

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

# %% [markdown]
# The error budget of this part collects three effects on $\Delta_\mathrm{r}G$ of the
# autoprotolysis. Each entry "X instead of Y" gives $\Delta_\mathrm{r}G$ with X minus
# $\Delta_\mathrm{r}G$ with Y; the upper axis shows the factor in $K$.

# %%
tl.budget.add("bare ions instead of six waters per ion", dG_equal[0] - dG_equal[6], "equal surroundings")
tl.budget.add("waters from the liquid instead of equal surroundings", dG_explicit[6] - dG_equal[6], "six waters per ion")
tl.budget.add("GFN2-xTB/ALPB instead of measured", dG_equal[6] - 99.8, "six waters per ion, equal surroundings")
tl.budget.plot();

# %% [markdown]
# ## What to take away
#
# - A cation donates hydrogen bonds to water, an anion accepts them, each in a definite direction and at an O···O distance near 2.5 Å. A continuum has no such directions.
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
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### Explicit water for the p$K_\mathrm{a}$
#
# The direct route of Part 6, $\mathrm{HA + H_2O \rightarrow A^- + H_3O^+}$, failed because the
# continuum describes the ions poorly. Give acetic acid, acetate and H₃O⁺ three water molecules
# each and compute the p$K_\mathrm{a}$ with GFN2-xTB/ALPB throughout. Which water molecules come
# from the liquid? Compare with the bare molecules and with the measured 4.76.

# %% [markdown] answer: Notes: Explicit water for the pKa
# **Start.** `acid = tl.microsolvate(tl.Molecule.from_smiles("CC(=O)O"), 3, solvent="water")`, the
# same for acetate (`CC(=O)[O-]`) and H₃O⁺. The reaction is
# $\mathrm{HA(H_2O)_3 + 4\,H_2O \rightarrow A^-(H_2O)_3 + H_3O^+(H_2O)_3}$: one of the four water
# molecules reacts, three come from the liquid. Then
#
# ```python
# dG = G_solution(base) + G_solution(h3o_3) - G_solution(acid) - 4 * G_solution(water) - 3 * liquid
# pKa = dG / tl.decade() - np.log10(55.3)
# ```
#
# The last term refers the reacting water molecule to the pure liquid, as in Part 6.
#
# **Result.**
#
# | | $\Delta_\mathrm{r}G$ / kJ/mol | p$K_\mathrm{a}$ |
# |---|---|---|
# | bare molecules | 84.9 | 13.1 |
# | three water molecules each | 38.4 | 5.0 |
# | measured | | 4.76 |
#
# **Explanation.** Both ions now carry their first shell, and the error of 8 p$K$ units almost
# vanishes. Part of the agreement is luck: each cluster is a single structure from a limited
# search, H₃O⁺(H₂O)₃ has a mode of only 7 cm⁻¹, and the series for autoprotolysis showed how
# much a result can still move with the number of water molecules.

# %% [markdown]
# ### Another ion
#
# Does every ion need its first shell? Add one water molecule from the liquid at a time,
# $\mathrm{X(H_2O)_{n-1} + H_2O(liquid) \rightarrow X(H_2O)_n}$, for $n = 1$ to 3, to ammonium
# (`[NH4+]`) and to tetramethylammonium (`C[N+](C)(C)C`), and compare with H₃O⁺ and OH⁻. For which
# ion does the first shell matter least, and why?

# %% [markdown] answer: Notes: Another ion
# **Start.** With `G = [G_solution(tl.microsolvate(ion, n, solvent="water")) for n in range(4)]`, the
# free energy of step $n$ is `G[n] - G[n - 1] - G_solution(water) - liquid`.
#
# **Result** in kJ/mol:
#
# | step | OH⁻ | H₃O⁺ | NH₄⁺ | N(CH₃)₄⁺ | H₂O (control) |
# |---|---|---|---|---|---|
# | 1st water | −43.7 | −28.1 | −24.5 | about −9 | +5.4 |
# | 2nd water | −6.9 | −11.1 | −11.4 | −4 to +4 | +14.7 |
# | 3rd water | −1.6 | −8.6 | −5.5 | +3 to +16 | +8.2 |
#
# **Explanation.** The gain from an explicit water molecule is largest where the charge sits on
# one small atom that forms strong hydrogen bonds: OH⁻, then H₃O⁺ and NH₄⁺. Tetramethylammonium has
# no N–H bond to donate a hydrogen bond, and its charge is spread over a large ion; the
# continuum describes it well, and from the second water molecule on the steps cost a few kJ/mol,
# as in the control.

# %% [markdown]
# ### Another continuum
#
# A second continuum model of xtb, CPCM-X, gives single-point energies:
# `tl.singlepoint(result.molecule, solvent="cpcmx:water")`. Repeat both series and the control
# with CPCM-X energies at the ALPB structures. Does $\Delta_\mathrm{r}G$ still rise after three
# water molecules?

# %% [markdown] answer: Notes: Another continuum
# **Start.** The option `energy=` of `tl.thermochemistry` (Part 2) replaces the electronic energy:
#
# ```python
# def G_cpcmx(result):
#     energy = tl.singlepoint(result.molecule, solvent="cpcmx:water").energy
#     return tl.thermochemistry(result, vib="grimme", energy=energy).G + shift
# ```
#
# Then follow `autoprotolysis` and `control` with `G_cpcmx` in place of `G_solution`.
#
# **Result** in kJ/mol:
#
# | $n$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
# |---|---|---|---|---|---|---|---|
# | water from the liquid | 174 | 88 | 85 | 80 | 88 | 93 | 90 |
# | control | 0 | −2 | 5 | 2 | 8 | 13 | 11 |
# | equal surroundings | 174 | 93 | 75 | 76 | 72 | 66 | 69 |
#
# **Explanation.** CPCM-X gives −20.4 kJ/mol for the solvation free energy of one water molecule:
# 6 kJ/mol too weak, where ALPB is 11.6 kJ/mol too strong. Moving water molecules into a cluster
# therefore costs much less, the control stays near zero for the first shell, and the first
# series hardly rises: from one water molecule on it stays between 80 and 93 kJ/mol. With equal
# surroundings both continuum models level off near 70 kJ/mol, about 30 kJ/mol below the
# measurement: the remaining error lies elsewhere than in the continuum for water.
