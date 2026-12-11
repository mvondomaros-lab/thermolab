# %% [markdown]
# # Part 7 · Explicit solvent molecules
#
# **Goal.** Repair the largest error of Part 6 by making the first solvation shell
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

# %%
import warnings

import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import viz
from thermolab.constants import R

warnings.simplefilter("ignore", tl.ThermoWarning)
T0 = 298.15
shift = tl.standard_state_shift()  # 1 bar -> 1 mol/L, kJ/mol per species

# %% [markdown]
# ## 1 · Building a cluster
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

cation = tl.microsolvate(h3o, 3, solvent="water")
anion = tl.microsolvate(oh, 3, solvent="water")
print(cation)
print("lowest modes / cm⁻¹:", np.round(cation.frequencies[:6]))
viz.view(cation)

# %%
viz.view(anion)

# %% [markdown]
# Browse the clusters. Where do the water molecules bind, and which hydrogen bonds
# are short?

# %%
@interact(ion=["H3O+", "OH-"], n=(0, 3))
def show_cluster(ion="H3O+", n=3):
    cluster = tl.microsolvate(h3o if ion == "H3O+" else oh, n, solvent="water")
    soft = int((cluster.frequencies < 100).sum())
    print(f"{ion} with {n} water molecule(s): {soft} mode(s) below 100 cm⁻¹, lowest {cluster.frequencies[0]:.0f} cm⁻¹")
    viz.view(cluster)

# %% [markdown]
# ## 2 · The reaction with explicit water molecules
#
# The reaction now reads
#
# $$\mathrm{(2+2n)\,H_2O \rightleftharpoons H_3O^+(H_2O)_n + OH^-(H_2O)_n}.$$
#
# One more reference state needs care. The $2n$ water molecules that end up in the
# clusters are taken from liquid water, which is 55.3 mol/L, while our bookkeeping
# puts every species at 1 mol/L. Per explicit water the free energy has to be
# corrected by $-N k_\mathrm{B}T\ln 55.3 = -9.9$ kJ/mol. The clusters have soft
# modes, so the vibrations are evaluated with the quasi-RRHO model of Part 3.

# %%
liquid = R * T0 * np.log(55.3) / 1e3  # kJ/mol per water taken from the liquid


def G_solution(result, model="alpb"):
    """G at 1 mol/L in water; with model='cpcmx' the energy is replaced by a CPCM-X single point."""
    energy = None if model == "alpb" else tl.singlepoint(result, solvent=f"{model}:water").energy
    return tl.thermochemistry(result, vib="grimme", energy=energy).G + shift


def autoprotolysis_with(n, model="alpb"):
    """ΔG of the autoprotolysis in kJ/mol with n explicit waters on each ion (GFN2-xTB)."""
    # BEGIN SOLUTION
    # HINT: Three cluster results: tl.microsolvate(h3o, n, solvent="water"), the same for oh, and plain water via tl.optfreq(..., solvent="water"). Then G(cation) + G(anion) - (2 + 2 n) G(water) - 2 n * liquid, each G from G_solution(result, model).
    cation = tl.microsolvate(h3o, n, solvent="water")
    anion = tl.microsolvate(oh, n, solvent="water")
    water_molecule = tl.optfreq(tl.Molecule.from_smiles("O", name="H2O"), solvent="water")
    products = G_solution(cation, model) + G_solution(anion, model)
    return products - (2 + 2 * n) * G_solution(water_molecule, model) - 2 * n * liquid
    # END SOLUTION


explicit = pd.DataFrame(
    {model: [autoprotolysis_with(n, model) for n in range(4)] for model in ("alpb", "cpcmx")},
    index=pd.Index(range(4), name="explicit waters per ion"),
)
explicit.round(1)

# %%
ax = explicit.plot(marker="o", figsize=(5.5, 3.6))
ax.axhline(99.8, color="0.4", ls="--", lw=0.8)
ax.set_ylabel("Δ$_r$G / kJ mol$^{-1}$");

# %% [markdown]
# **Questions.**
#
# 1. How much of the error of the bare continuum does the first water molecule remove, and how much the second and third? What does that say about where the continuum fails?
# 2. With CPCM-X the result overshoots: it ends *below* the measured value. Is a result that is closer to the measurement by cancellation of errors a better result?
# 3. Count the modes below 100 cm⁻¹ in the clusters (`(cation.frequencies < 100).sum()`). Which problems of Parts 3 and 5 came back, and which of your numbers would change if `microsolvate` had found a different arrangement of the water molecules?

# %% [markdown] solution
# **Answers.** (1) The first water removes about 70–85 kJ/mol, the next two
# together 30 kJ/mol or less: the error sits in the strongest hydrogen bonds
# directly at the ion. (2) No. The gas-phase part of this calculation (GFN2-xTB)
# is about 25 kJ/mol too high and the continuum part too low; the agreement moves
# with either. A converged trend with a known remaining error is worth more than a
# lucky number. (3) Each cluster has several soft intermolecular modes (quasi-RRHO
# shifts $G$ by kJ/mol), many arrangements of similar energy (an ensemble, of which
# we hold one member), and a structure that depends on the docking search. The
# reference state of liquid water enters with 10 kJ/mol per molecule.

# %% [markdown]
# ## 3 · The same with density functional theory
#
# The same idea with the method of Part 6 (B3LYP-D4/def2-TZVPD in the purely
# electrostatic C-PCM): the reference data contain the ions with one, two and three
# water molecules, optimised in the continuum.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
water_dft = tl.reference.load("water", LEVEL, solvent="water")


def cluster_name(ion, n):
    return ion if n == 0 else f"{ion} with {n} water" + ("s" if n > 1 else "")


def autoprotolysis_dft(n):
    """ΔG in kJ/mol from the DFT reference data with n explicit waters per ion."""
    cation = tl.reference.load(cluster_name("hydronium", n), LEVEL, solvent="water")
    anion = tl.reference.load(cluster_name("hydroxide", n), LEVEL, solvent="water")
    G = lambda result: tl.thermochemistry(result, vib="grimme").G + shift  # noqa: E731
    return G(cation) + G(anion) - (2 + 2 * n) * G(water_dft) - 2 * n * liquid


# Clusters that could not be brought to a minimum are missing from the reference data.
available = [
    n for n in range(4)
    if all(tl.reference.path(cluster_name(ion, n), LEVEL, "water").exists() for ion in ("hydronium", "hydroxide"))
]
explicit_dft = pd.Series({n: autoprotolysis_dft(n) for n in available}, name="B3LYP-D4 / C-PCM")
ax = explicit.assign(**{"B3LYP-D4 / C-PCM": explicit_dft}).plot(marker="o", figsize=(5.5, 3.6))
ax.axhline(99.8, color="0.4", ls="--", lw=0.8)
ax.set_ylabel("Δ$_r$G / kJ mol$^{-1}$")
explicit_dft.round(1)

# %% [markdown]
# The purely electrostatic continuum starts further from the measurement
# (276 kJ/mol) and the explicit water molecules remove more of the error than with
# the parametrised models: about 85 kJ/mol for the first, 34 and 23 kJ/mol for the
# next two. With three water molecules per ion, 34 kJ/mol remain, and the series has
# not yet converged.

# %%
tl.budget.add(
    "explicit first solvation shell", explicit.loc[3, "alpb"] - explicit.loc[0, "alpb"],
    "autoprotolysis, three waters per ion, ALPB", "remaining error depends on model and cluster",
)
tl.budget.table().round(2)


# %% [markdown]
# ## What to take away
#
# - The continuum fails in the first solvation shell of small ions. A few explicit water molecules there remove most of the error; the first one counts most.
# - Every solvent molecule moved into the cluster is taken from the liquid: its reference state (55.3 mol/L for water) enters with 9.9 kJ/mol per molecule.
# - Clusters bring back the problems of Parts 3 and 5: soft modes, many arrangements of similar energy, and a structure that depends on the search.
# - Agreement with a measurement is not convergence. Follow the trend with the number of molecules and with the model.
#
# **To discuss.** Three explicit water molecules per ion helped. Why not three
# hundred, with no continuum at all? What would you have to compute then, and with
# which methods of this course?

# %% [markdown]
# ## Going further (open)
#
# - **Explicit water for the p$K_\mathrm{a}$.** Microsolvate acetate and acetic acid (`tl.microsolvate`, three waters each) and recompute the direct p$K_\mathrm{a}$ of Part 6 with H₃O⁺(H₂O)₃ as the product. How far does the direct route improve? Does it beat the relative route?
# - **How reproducible is a cluster?** Build H₃O⁺(H₂O)₃ several times with different docking seeds (`thermolab.engines.conformers.dock(..., seed=...)`) or more placements. How much do energy and $G$ scatter? What would a proper treatment need?
# - **Another ion, another solvent.** Microsolvate an ion of your choice (ammonium `[NH4+]`, chloride `[Cl-]`, acetate) and watch how the cluster free energy changes per added water. For which ions does the first shell matter least, and why?

# %% [markdown] solution
# **Notes.** Microsolvated p$K_\mathrm{a}$: the direct route improves by many units,
# because the ions on both sides now carry their first shell; cluster structures and
# soft modes limit the accuracy. Reproducibility: energies of independently built
# clusters scatter by several kJ/mol; a proper treatment samples the arrangements
# (an ensemble as in Part 5, or molecular dynamics). Large ions with delocalised
# charge (acetate, chloride less so than hydroxide) gain least from explicit water.
