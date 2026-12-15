# %% [markdown]
# # Part 7 · Explicit solvent molecules
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Reduce the largest error of Part 6 by making the first solvation shell
# part of the molecule. After this part you can
#
# - build a microsolvated ion and embed it in a continuum,
# - set up the reaction and the reference state of the solvent molecules correctly,
# - judge how fast the result converges with the number of explicit molecules,
# - name the new sources of error that explicit molecules bring.
#
# In Part 6 the autoprotolysis of water,
#
# $$\mathrm{2\,H_2O \rightleftharpoons H_3O^+ + OH^-},\qquad \Delta_\mathrm{r}G = 99.8\ \mathrm{kJ/mol\ (measured)},$$
#
# came out at 276 kJ/mol with density functional theory in a dielectric continuum:
# both ions were under-solvated by 90 kJ/mol.
#
# The first cell loads NumPy, pandas for tables, `interact` for sliders, ThermoLab
# with its module `viz`, and the gas constant `R`. `shift` is the change of
# reference state from 1 bar to 1 mol/L (Part 6).

# %%
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import viz
from thermolab.constants import R

T = 298.15  # K
shift = tl.standard_state_shift()  # 1 bar -> 1 mol/L, kJ/mol per species

# %% [markdown]
# ## Building a cluster
#
# The continuum fails where the solvent is least like a continuum: in the first
# solvation shell of a small ion. The remedy is to make that shell part of the
# molecule: surround the ion with a few explicit water molecules and embed the
# cluster in the continuum (*microsolvation*, or the cluster-continuum approach).
#
# `tl.microsolvate(ion, n, solvent="water")` docks $n$ water molecules one after
# the other and optimises the cluster in the continuum. With GFN2-xTB this takes
# seconds.

# %%
h3o = tl.Molecule.from_smiles("[OH3+]", name="H3O+")
oh = tl.Molecule.from_smiles("[OH-]", name="OH-")

h3o_cluster = tl.microsolvate(h3o, 3, solvent="water")
oh_cluster = tl.microsolvate(oh, 3, solvent="water")
print(h3o_cluster)
print("lowest modes / cm⁻¹:", np.round(h3o_cluster.frequencies[:6]))
viz.view(h3o_cluster)

# %%
viz.view(oh_cluster)

# %% [markdown]
# Browse the clusters with 0 to 3 water molecules; you do not need to understand
# the code of this cell. It counts the modes below 100 cm⁻¹ of each cluster.

# %%
@interact(ion=["H3O+", "OH-"], n=(0, 3))
def show_cluster(ion="H3O+", n=3):
    if ion == "H3O+":
        cluster = tl.microsolvate(h3o, n, solvent="water")
    else:
        cluster = tl.microsolvate(oh, n, solvent="water")
    soft = (cluster.frequencies < 100).sum()
    print(f"{ion} with {n} water molecule(s): {soft} mode(s) below 100 cm⁻¹, lowest {cluster.frequencies[0]:.0f} cm⁻¹")
    viz.view(cluster)

# %% [markdown]
# **Question.** Where do the water molecules bind, and which hydrogen bonds are
# short?

# %% [markdown] answer
# In H₃O⁺(H₂O)₃ each O–H bond of the hydronium ion donates a hydrogen bond to one
# water molecule; in OH⁻(H₂O)₃ three water molecules donate a hydrogen bond to the
# oxygen atom of the hydroxide ion. These bonds are short, H···O about 1.6 Å, against
# 1.9 Å in the water dimer with the same method. During the optimisation the excess
# proton (or the missing one) can move to another oxygen atom; the cluster has the
# same structure afterwards.

# %% [markdown]
# ## The reaction with explicit water molecules
#
# The reaction now reads
#
# $$\mathrm{(2+2n)\,H_2O \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}.$$
#
# One more reference state needs care. The $2n$ water molecules that end up in the
# clusters are taken from liquid water, which is 55.3 mol/L, while the bookkeeping
# puts every species at 1 mol/L. A water molecule in the liquid has a free energy
# higher by $N k_\mathrm{B}T\ln 55.3 = 9.9$ kJ/mol (`liquid` below) than at
# 1 mol/L. The reactants therefore lie higher by $2n$ × `liquid`, and
# $\Delta_\mathrm{r}G$ is lower by the same amount:
#
# $$\Delta_\mathrm{r}G = G_\text{products} - G_\text{reactants} - 2n\,N k_\mathrm{B}T\ln 55.3 ,$$
#
# with every $G$ at 1 mol/L. The clusters have soft modes, so the vibrations are
# evaluated with the quasi-RRHO model of Part 3.
#
# `G_solution` returns $G$ of one species at 1 mol/L in water. `True` and `False`
# are Python's values for yes and no: with `cpcmx=True`, the line under
# `if cpcmx:` runs and replaces the electronic energy by a CPCM-X single point
# (Part 6); with `cpcmx=False` it is skipped.

# %%
liquid = R * T * np.log(55.3) / 1000  # kJ/mol per water taken from the liquid


def G_solution(result, cpcmx):
    """G in kJ/mol at 1 mol/L in water, with quasi-RRHO vibrations."""
    energy = result.energy
    if cpcmx:
        energy = tl.singlepoint(result, solvent="cpcmx:water").energy
    species_thermo = tl.thermochemistry(result, vib="grimme", energy=energy)
    return species_thermo.G + shift


water_xtb = tl.optfreq(tl.Molecule.from_smiles("O", name="H2O"), solvent="water")

# %% [markdown]
# ### Exercise · The reaction with explicit water molecules
#
# Complete the function `autoprotolysis`: the free energy of the $2 + 2n$ water
# molecules of the reactants, and $\Delta_\mathrm{r}G$ with the formula above.
# The free energies of the products and of one water molecule are written out.
# The last lines test the function with ALPB, for the bare ions ($n = 0$, no
# correction) and for the clusters built above ($n = 3$). You should get
# 241.8 kJ/mol and 141.8 kJ/mol.

# %%
def autoprotolysis(cation, anion, water, n, cpcmx):
    """ΔG in kJ/mol of (2 + 2n) H2O -> H3O+(H2O)n + OH-(H2O)n; the 2n cluster waters come from the liquid."""
    G_products = G_solution(cation, cpcmx) + G_solution(anion, cpcmx)
    G_water = G_solution(water, cpcmx)  # one water molecule
    # HINT: The reactants are $2 + 2n$ water molecules, each with the free energy `G_water`.
    # HINT: $\Delta G$ is products minus reactants, minus $2n$ times liquid (the formula above the exercise).
    G_reactants = (2 + 2 * n) * G_water  # BLANK
    dG = G_products - G_reactants - 2 * n * liquid  # BLANK
    return dG


h3o_bare = tl.microsolvate(h3o, 0, solvent="water")
oh_bare = tl.microsolvate(oh, 0, solvent="water")
dG_0_alpb = autoprotolysis(h3o_bare, oh_bare, water_xtb, 0, cpcmx=False)
dG_3_alpb = autoprotolysis(h3o_cluster, oh_cluster, water_xtb, 3, cpcmx=False)
print(f"bare ions, ALPB: ΔG = {dG_0_alpb:.1f} kJ/mol")
print(f"three water molecules per ion, ALPB: ΔG = {dG_3_alpb:.1f} kJ/mol")
print("measured: 99.8 kJ/mol")

# %% [markdown]
# The next cell repeats the calculation for $n = 0$ to 3, with ALPB and with
# CPCM-X. The `for` loop runs the indented lines once for each $n$: it prints the
# two values, and `.append` adds each of them at the end of a list. After the loop,
# `pd.DataFrame` turns the lists into the columns of a table; `.round(1)` shows it
# with one decimal.

# %%
dG_alpb_values = []
dG_cpcmx_values = []
for n in [0, 1, 2, 3]:
    cation_xtb = tl.microsolvate(h3o, n, solvent="water")
    anion_xtb = tl.microsolvate(oh, n, solvent="water")
    dG_alpb = autoprotolysis(cation_xtb, anion_xtb, water_xtb, n, cpcmx=False)
    dG_cpcmx = autoprotolysis(cation_xtb, anion_xtb, water_xtb, n, cpcmx=True)
    print(f"n = {n}: ALPB {dG_alpb:.1f} kJ/mol, CPCM-X {dG_cpcmx:.1f} kJ/mol")
    dG_alpb_values.append(dG_alpb)
    dG_cpcmx_values.append(dG_cpcmx)

explicit_table = pd.DataFrame({"ALPB": dG_alpb_values, "CPCM-X": dG_cpcmx_values})
explicit_table.index.name = "explicit waters per ion"
explicit_table.round(1)

# %% [markdown]
# `explicit_table.plot` draws each column of the table against its index; the
# dashed line is the measured value.

# %%
ax = explicit_table.plot(marker="o", figsize=(5.5, 3.6))
ax.axhline(99.8, color="0.4", ls="--", lw=0.8)
ax.set_ylabel("Δ$_r$G / kJ mol$^{-1}$");

# %% [markdown]
# **Questions.**
#
# 1. How much of the error of the bare continuum does the first water molecule remove, and how much the second and third? What does that say about where the continuum fails?
# 2. With CPCM-X the result overshoots: it ends *below* the measured value. Is a result that is closer to the measurement by cancellation of errors a better result?
# 3. The slider above shows the modes below 100 cm⁻¹ of each cluster. Which problems of Parts 3 and 5 came back, and which of your numbers would change if `microsolvate` had found a different arrangement of the water molecules?

# %% [markdown] answer
# 1. The first water molecule removes about 70 (ALPB) to 85 kJ/mol (CPCM-X), the
#    next two together 30 kJ/mol or less: the error sits in the strongest hydrogen
#    bonds directly at the ion.
# 2. No. The gas-phase part of this calculation comes from GFN2-xTB, which gives
#    972 kJ/mol for the bare gas-phase reaction (not computed in this notebook),
#    about 25 kJ/mol above the coupled-cluster value of the lecture (948 kJ/mol);
#    the continuum part is too low. The agreement shifts with either. A converged
#    trend with a known remaining error is more informative than a number that
#    agrees by chance.
# 3. Each cluster has several soft intermolecular modes (three or four below
#    100 cm⁻¹ for $n = 3$; the quasi-RRHO model shifts $G$ by several kJ/mol), many
#    arrangements of similar energy (an ensemble, of which the calculation holds one
#    member), and a structure that depends on the docking search. $G$ of both
#    clusters, and with it $\Delta_\mathrm{r}G$, would change. The reference state of
#    liquid water enters with 9.9 kJ/mol per molecule.

# %% [markdown]
# ## The same with density functional theory
#
# The same idea with the method of Part 6 (B3LYP-D4/def2-TZVPD in the purely
# electrostatic C-PCM): the reference data contain the ions with one, two and three
# water molecules, optimised in the continuum. The lists hold the names of the
# reference data; `hydronium_names[n]` is the cluster with $n$ water molecules. The
# loop follows the one above; the last line adds the values as a new column.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
water_dft = tl.reference.load("water", LEVEL, solvent="water")
hydronium_names = ["hydronium", "hydronium with 1 water", "hydronium with 2 waters", "hydronium with 3 waters"]
hydroxide_names = ["hydroxide", "hydroxide with 1 water", "hydroxide with 2 waters", "hydroxide with 3 waters"]

dG_dft_values = []
for n in [0, 1, 2, 3]:
    cation_dft = tl.reference.load(hydronium_names[n], LEVEL, solvent="water")
    anion_dft = tl.reference.load(hydroxide_names[n], LEVEL, solvent="water")
    dG_dft = autoprotolysis(cation_dft, anion_dft, water_dft, n, cpcmx=False)
    print(f"n = {n}: B3LYP-D4 / C-PCM {dG_dft:.1f} kJ/mol")
    dG_dft_values.append(dG_dft)
explicit_table["B3LYP-D4 / C-PCM"] = dG_dft_values

ax = explicit_table.plot(marker="o", figsize=(5.5, 3.6))
ax.axhline(99.8, color="0.4", ls="--", lw=0.8)
ax.set_ylabel("Δ$_r$G / kJ mol$^{-1}$")
explicit_table.round(1)

# %% [markdown]
# The purely electrostatic continuum starts further from the measurement
# (276 kJ/mol), and the explicit water molecules remove more of the error than with
# the parametrised models: about 85 kJ/mol for the first, 34 and 23 kJ/mol for the
# next two. With three water molecules per ion, 34 kJ/mol remain, and the series has
# not yet converged.
#
# The **error budget** receives the effect of leaving out the three explicit water
# molecules per ion, with ALPB:

# %%
tl.budget.add(
    "continuum only instead of three explicit waters per ion", explicit_table.loc[0, "ALPB"] - explicit_table.loc[3, "ALPB"],
    "autoprotolysis, ALPB", "remaining error depends on model and cluster",
    part=7,
)
tl.budget.table()

# %% [markdown]
# ## What to take away
#
# - The continuum fails in the first solvation shell of small ions. A few explicit water molecules there remove most of the error; the first one contributes most.
# - Every solvent molecule moved into the cluster is taken from the liquid: its reference state (55.3 mol/L for water) enters with 9.9 kJ/mol per molecule.
# - Clusters bring back the problems of Parts 3 and 5: soft modes, many arrangements of similar energy, and a structure that depends on the search.
# - Agreement with a measurement is not convergence. Follow the trend with the number of molecules and with the model.
#
# **To discuss.** Three explicit water molecules per ion helped. Why not three
# hundred, with no continuum at all? What would you have to compute then, and with
# which methods of this course?

# %% [markdown] answer
# With hundreds of water molecules the number of arrangements of similar energy is
# far too large to be described by one minimum or a list of conformers. The free
# energy then has to be obtained by sampling, with molecular dynamics or Monte Carlo
# and a force field or a fast electronic-structure method, and differences of free
# energies with the methods of the lecture (thermodynamic integration, free energy
# perturbation).

# %% [markdown]
# ## Going further (open)
#
# - **Explicit water for the p$K_\mathrm{a}$.** Microsolvate acetate and acetic acid (`tl.microsolvate`, three waters each) and recompute the direct p$K_\mathrm{a}$ of Part 6 with H₃O⁺(H₂O)₃ as the product. How far does the direct route improve? Does it beat the relative route?
# - **How reproducible is a cluster?** Build H₃O⁺(H₂O)₃ several times with different docking seeds (`thermolab.engines.conformers.dock(..., seed=...)`) or more placements. How much do energy and $G$ scatter? What would a proper treatment need?
# - **Another ion.** Microsolvate an ion of your choice (ammonium `[NH4+]`, chloride `[Cl-]`, acetate) and follow how the cluster free energy changes per added water. For which ions does the first shell matter least, and why?

# %% [markdown] answer: Notes on these questions
# Microsolvated p$K_\mathrm{a}$: the direct route improves by many units, because the
# ions on both sides now carry their first shell; cluster structures and soft modes
# limit the accuracy. Reproducibility: energies of independently built clusters
# scatter by several kJ/mol; a proper treatment samples the arrangements (an
# ensemble as in Part 5, or molecular dynamics). Large ions with delocalised charge
# (acetate, chloride less so than hydroxide) gain least from explicit water.
