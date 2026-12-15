# %% [markdown]
# # Part 6 · Free energies in solution
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Carry a gas-phase free energy into solution with a thermodynamic
# cycle and a continuum model, and determine the uncertainty of that step. After
# this part you can
#
# - assemble $G$ in solution from gas-phase thermochemistry, solvation free energy and the change of reference state,
# - compute solvation free energies with a continuum model and compare them with measurements,
# - predict a p$K_\mathrm{a}$ directly and relative to a reference acid, and explain why the two differ in quality,
# - name the dominant error of continuum models for ions and the reactions in which it cancels.
#
# The cycle for every species X:
#
# $$G_\text{soln}(\mathrm{X},\,1\ \mathrm{mol/L}) = \underbrace{G_\text{gas}(\mathrm{X},\,1\ \mathrm{bar})}_{\text{Parts 1–5}} \;+\; \underbrace{N k_\mathrm{B}T\ln\frac{c^\circ k_\mathrm{B}T}{p^\circ}}_{\text{1 bar}\,\to\,1\ \mathrm{mol/L}} \;+\; \underbrace{\Delta G_\text{solv}(\mathrm{X})}_{\text{gas}\,\to\,\text{solution, same concentration}}$$
#
# The first cell loads:
#
# - NumPy, matplotlib for a plot, pandas for tables, and `interact` for sliders;
# - from SciPy the elementary charge `e` and the vacuum permittivity `epsilon_0` (for the Born model);
# - ThermoLab, and the constants `ANGSTROM` (1 Å in m), `HARTREE_KJ_PER_MOL`, `N_A` and `R` (table at the end of Part 0).

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact
from scipy.constants import e, epsilon_0

import thermolab as tl
from thermolab.constants import ANGSTROM, HARTREE_KJ_PER_MOL, N_A, R

T = 298.15  # K

# %% [markdown]
# ## The change of reference state
#
# Gas-phase free energies refer to 1 bar, i.e. to a concentration of
# $p/(k_\mathrm{B}T) = 0.040$ mol/L. Solution chemistry uses 1 mol/L. Compressing an
# ideal gas by the factor 24.8 changes its free energy by

# %%
shift = tl.standard_state_shift()  # kJ/mol per species
print(f"{shift:.2f} kJ/mol per species at {T} K  =  N k_B T ln({np.exp(shift * 1e3 / (R * T)):.1f})")

# %% [markdown]
# The term cancels in reactions that keep the number of dissolved species, and
# contributes $\Delta n \times 7.96$ kJ/mol otherwise: more than a factor of 10 in
# $K$ per molecule gained or lost.
#
# ## Solvation free energies from a continuum model
#
# A continuum model replaces the solvent by a polarisable medium around a cavity
# that contains the solute. The solute polarises the medium, the medium acts back
# on the solute, and the electronic-structure calculation includes this reaction
# field self-consistently. Non-electrostatic contributions (cavity formation,
# dispersion) are added as parametrised terms.
#
# In practice it is one keyword: `tl.optimize(molecule, solvent="water")`
# optimises in the continuum, `tl.optimize(molecule)` in the gas phase. With xtb
# this selects the ALPB model. The solvation free energy is the difference of the
# two electronic energies, each at its own optimised geometry. xtb reports these
# energies for equal concentrations in the gas and in solution, the convention of
# the measured values below; the change of reference state is added separately.
#
# ### Exercise · Solvation free energy
#
# Complete the function `solvation`: the gas-phase optimisation, and the difference
# of the two energies converted from Hartree to kJ/mol. The optimisation in water is
# written out; `.energy` is the electronic energy in Hartree. The last two lines test
# the function on water: you should get −38.0 kJ/mol (measured: −26.4 kJ/mol; the
# difference is the error of the model).

# %%
def solvation(smiles, name):
    """ΔG_solv in kJ/mol: energy in the continuum minus energy in the gas phase."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    in_water = tl.optimize(molecule, solvent="water")
    # HINT: The gas-phase optimisation follows the line for `in_water`, without the solvent.
    # HINT: Subtract `in_gas.energy` from `in_water.energy` and multiply the difference by `HARTREE_KJ_PER_MOL`; the subtraction needs parentheses.
    in_gas = tl.optimize(molecule)  # BLANK
    dG_solv = (in_water.energy - in_gas.energy) * HARTREE_KJ_PER_MOL  # BLANK
    return dG_solv


dG_solv_water = solvation("O", "water")
print(f"water: ΔG_solv = {dG_solv_water:.1f} kJ/mol, measured −26.4 kJ/mol")

# %% [markdown]
# The next cell applies `solvation` to six molecules. The dictionary `neutral` holds,
# for each name, a pair in parentheses: the SMILES and the measured hydration free
# energy. The `for` loop runs the indented lines once for each name: the first of
# them splits the pair into `smiles` and `measured`, the last adds a row to the
# table. `neutral_table.round(1)` shows the table with one decimal.

# %%
neutral = {  # name: (SMILES, measured ΔG_solv in kJ/mol)
    "water": ("O", -26.4),
    "methanol": ("CO", -21.4),
    "ammonia": ("N", -18.0),
    "acetic acid": ("CC(=O)O", -28.0),
    "benzene": ("c1ccccc1", -3.6),
    "methane": ("C", 8.4),
}
neutral_table = pd.DataFrame(columns=["ALPB", "measured", "ALPB error"])
for name in neutral:
    smiles, measured = neutral[name]
    alpb = solvation(smiles, name)
    neutral_table.loc[name] = [alpb, measured, alpb - measured]
neutral_table.round(1)

# %% [markdown]
# **Questions.**
#
# 1. Methane dissolves with a *positive* free energy although it attracts water by dispersion. Which contribution of the model has to produce the positive sign?
# 2. How large is the typical error for these neutral molecules, compared with 5.7 kJ/mol?

# %% [markdown] answer
# 1. The cavity term: making room in water raises the free energy (largely through
#    the entropy of the water structure). A purely electrostatic continuum would give
#    a value near zero for methane.
# 2. A few kJ/mol, up to about 12 kJ/mol for water: up to two factors of 10 in a
#    partition coefficient.

# %% [markdown]
# ### Ions
#
# For ions the solvation free energy is two orders of magnitude larger. The next
# cell repeats the loop for four ions with their measured values (1 mol/L in both
# phases).

# %%
ions = {  # name: (SMILES, measured ΔG_solv in kJ/mol)
    "H3O+": ("[OH3+]", -461.5),
    "OH-": ("[OH-]", -438.1),
    "acetate": ("CC(=O)[O-]", -324.7),
    "formate": ("[O-]C=O", -318.8),
}
ion_table = pd.DataFrame(columns=["ALPB", "measured", "ALPB error"])
for name in ions:
    smiles, measured = ions[name]
    alpb = solvation(smiles, name)
    ion_table.loc[name] = [alpb, measured, alpb - measured]
ion_table.round(1)

# %% [markdown]
# All four ions are under-solvated by 30 to 55 kJ/mol. The Born model from the
# lecture explains the size of these numbers: a charge $ze$ in a spherical cavity of
# radius $a$, transferred from vacuum into a dielectric with relative permittivity
# $\varepsilon_r$, gains
#
# $$\Delta G_\text{Born} = -N\,\frac{z^2e^2}{8\pi\varepsilon_0 a}\left(1-\frac{1}{\varepsilon_r}\right).$$
#
# ### Exercise · The Born model
#
# Complete the function `born` for a singly charged ion ($z = 1$): write the Born
# free energy of one ion in J, that is the formula without the factor $N$. The
# conversion of the radius is written out, and the last line of the function
# converts to kJ/mol. For $a = 1.5$ Å in water you should get −457 kJ/mol.

# %%
def born(radius, eps_r):
    """Born solvation free energy in kJ/mol of a singly charged ion; radius in Å."""
    a = radius * ANGSTROM  # m
    # HINT: Leave out $N$ (the function computes one ion) and translate the rest symbol by symbol: $e$ is `e`, $\varepsilon_0$ is `epsilon_0`, $\pi$ is `np.pi`, $a$ is `a`, and the square is `**2`.
    # HINT: Two pairs of parentheses are needed: one around the denominator $8\pi\varepsilon_0 a$, one around $1 - 1/\varepsilon_r$. Do not forget the minus sign in front.
    dG_per_ion = -(e**2) / (8 * np.pi * epsilon_0 * a) * (1 - 1 / eps_r)  # BLANK
    return dG_per_ion * N_A / 1000


print(f"a = 1.5 Å, ε_r = 78.4: ΔG_Born = {born(1.5, 78.4):.0f} kJ/mol")
print(f"a = 1.6 Å, ε_r = 78.4: ΔG_Born = {born(1.6, 78.4):.0f} kJ/mol")
print(f"a = 1.5 Å, ε_r = 10:   ΔG_Born = {born(1.5, 10):.0f} kJ/mol")

# %% [markdown]
# For $a = 1.5$ Å the Born model gives about −460 kJ/mol, and 0.1 Å more radius
# changes it by about 30 kJ/mol. The cavity radius is a model parameter. The plot
# shows `born` against the radius; the dashed lines are the measured values of the
# four ions. You do not need to understand the code of the plot.

# %%
@interact(radius=(0.8, 4.0, 0.1), eps_r=(1.0, 80.0, 1.0))
def born_plot(radius=1.5, eps_r=78.4):
    radii = np.linspace(0.8, 4.0, 200)
    fig, ax = plt.subplots(figsize=(6.0, 3.6), layout="constrained")
    ax.plot(radii, born(radii, eps_r), color="0.2")
    ax.plot(radius, born(radius, eps_r), "o", color="C3")
    ax.axhline(-461.5, color="C0", lw=0.9, ls="--", label="H3O+")
    ax.axhline(-438.1, color="C1", lw=0.9, ls="--", label="OH-")
    ax.axhline(-324.7, color="C2", lw=0.9, ls="--", label="acetate")
    ax.axhline(-318.8, color="C4", lw=0.9, ls="--", label="formate")
    ax.set_xlabel("cavity radius $a$ / Å")
    ax.set_ylabel("ΔG$_{solv}$ / kJ mol$^{-1}$")
    ax.set_ylim(-900, 0)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax.set_title(f"a = {radius:.1f} Å, ε_r = {eps_r:.0f}: ΔG_Born = {born(radius, eps_r):.0f} kJ/mol")

# %% [markdown]
# **Questions.** Which radius would each ion need? How much of the Born free energy
# is already there at $\varepsilon_r = 10$, and what does that say about the
# sensitivity of the result to the dielectric constant of the solvent?

# %% [markdown] answer
# The measured values need $a \approx 1.5$ Å for H₃O⁺, 1.6 Å for OH⁻ and 2.1 to 2.2 Å
# for the two carboxylates. At $\varepsilon_r = 10$ the factor $1 - 1/\varepsilon_r$ is
# 0.90 instead of 0.99 in water: 91 % of the value in water. For polar solvents the
# result depends little on $\varepsilon_r$ and strongly on the radius. For small,
# strongly hydrogen-bonding ions no single radius describes the first solvation
# shell.

# %% [markdown]
# The **error budget** receives the mean absolute errors of ALPB from your tables:

# %%
mae_neutral = np.mean(np.abs(neutral_table["ALPB error"]))
mae_ions = np.mean(np.abs(ion_table["ALPB error"]))
tl.budget.add("solvation of neutral molecules: ALPB instead of measured", mae_neutral, "six small molecules", "mean absolute error, without sign", part=6)
tl.budget.add("solvation of small ions: ALPB instead of measured", mae_ions, "H3O+, OH-, carboxylates", "mean absolute error, without sign", part=6)
tl.budget.table()

# %% [markdown]
# ### A second continuum model
#
# ALPB describes the electrostatics with an analytical formula built on atomic
# radii. The lecture introduced models that solve the electrostatic problem on a
# cavity surface (COSMO) and then correct the result for a real solvent
# statistically (COSMO-RS). xtb offers a model of this family, CPCM-X; it is
# selected with `solvent="cpcmx:water"`. It provides single-point energies only, so
# the geometry is taken from the ALPB optimisation.

# %%
def solvation_cpcmx(smiles, name):
    """ΔG_solv in kJ/mol with CPCM-X, at the ALPB geometry."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    in_water = tl.optimize(molecule, solvent="water")
    cpcmx = tl.singlepoint(in_water.molecule, solvent="cpcmx:water")
    in_gas = tl.optimize(molecule)
    return (cpcmx.energy - in_gas.energy) * HARTREE_KJ_PER_MOL


# %% [markdown]
# The next cell adds a column with CPCM-X to both tables: `table.loc[name, column]`
# is one entry of a table. The errors follow by subtracting two columns.

# %%
for name in neutral:
    smiles, measured = neutral[name]
    neutral_table.loc[name, "CPCM-X"] = solvation_cpcmx(smiles, name)
for name in ions:
    smiles, measured = ions[name]
    ion_table.loc[name, "CPCM-X"] = solvation_cpcmx(smiles, name)

neutral_table["CPCM-X error"] = neutral_table["CPCM-X"] - neutral_table["measured"]
ion_table["CPCM-X error"] = ion_table["CPCM-X"] - ion_table["measured"]
neutral_table.round(1)

# %%
ion_table.round(1)

# %% [markdown]
# **Questions.**
#
# 1. For which species does the second model help most, and for which not at all?
# 2. Both models contain parameters fitted to measured solvation free energies. What does that mean for molecules unlike those in the fitting set?

# %% [markdown] answer
# 1. The anions improve by 30 to 50 kJ/mol and end within 6 kJ/mol of the
#    measurement. H₃O⁺ becomes worse: under-solvated by 36 kJ/mol with ALPB and by
#    63 kJ/mol with CPCM-X. For the neutral molecules the two models are comparable.
# 2. The models interpolate. Small, highly charged ions with strong, directional
#    hydrogen bonds are at the edge of what a fitted continuum can represent.

# %%
dG_models_ions = ion_table["CPCM-X"] - ion_table["ALPB"]
tl.budget.add(
    "solvation of small ions: ALPB instead of CPCM-X", np.mean(np.abs(dG_models_ions)),
    "four small ions", "mean absolute difference, without sign",
    part=6,
)

# %% [markdown]
# ## Autoprotolysis of water
#
# $$\mathrm{2\,H_2O \rightleftharpoons H_3O^+ + OH^-}$$
#
# Measured: $\mathrm{p}K_\mathrm{w} = 14.0$. $K_\mathrm{w} = [\mathrm{H_3O^+}][\mathrm{OH^-}]$
# treats water as the pure liquid. With all three species referred to 1 mol/L (pure
# water is 55.3 mol/L), the equilibrium constant is $K = K_\mathrm{w}/55.3^2$, so
#
# $$\mathrm{p}K_\mathrm{w} = \mathrm{p}K - 2\log_{10}55.3,\qquad \Delta_\mathrm{r}G = N k_\mathrm{B}T \ln 10\,(14.0 + 2\log_{10}55.3) = 99.8\ \mathrm{kJ/mol}.$$
#
# The reference data contain the three species in the gas phase and in water
# (B3LYP-D4/def2-TZVPD with the C-PCM continuum model, $\varepsilon_r = 78.36$;
# anions need the diffuse functions of this basis set). The thermochemistry in
# solution uses the same partition functions, evaluated with the energy, geometry
# and wavenumbers obtained in the continuum. In each dictionary, the names on the
# left are the names in the reaction equation.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
gas_species = {
    "H2O": tl.thermochemistry(tl.reference.load("water", LEVEL)),
    "H3O+": tl.thermochemistry(tl.reference.load("hydronium", LEVEL)),
    "OH-": tl.thermochemistry(tl.reference.load("hydroxide", LEVEL)),
}
soln_species = {
    "H2O": tl.thermochemistry(tl.reference.load("water", LEVEL, solvent="water")),
    "H3O+": tl.thermochemistry(tl.reference.load("hydronium", LEVEL, solvent="water")),
    "OH-": tl.thermochemistry(tl.reference.load("hydroxide", LEVEL, solvent="water")),
}

autoprotolysis_gas = tl.Reaction("2 H2O -> H3O+ + OH-", gas_species)
print(autoprotolysis_gas)

# %% [markdown]
# In the gas phase the reaction is far from possible: separating the charges
# requires almost 1000 kJ/mol. Solvation of the two ions has to return nearly
# 850 kJ/mol.
#
# In solution every species also needs the change of reference state.
# `tl.Reaction(equation, species, shifts=...)` adds to $G$ of each species the
# value given in `shifts`; the function `in_solution` gives every species the
# value `shift` computed at the top.

# %%
def in_solution(equation, species):
    """Reaction in water with every species at 1 mol/L.

    species: {name: Thermochemistry of a calculation in the continuum}.
    """
    to_1M = {}
    for name in species:
        to_1M[name] = shift
    return tl.Reaction(equation, species, shifts=to_1M)


# %% [markdown]
# ### Exercise · Autoprotolysis in the continuum
#
# Build the reaction in solution with `in_solution`: the equation, written as text
# exactly as for the gas phase (`"2 H2O -> H3O+ + OH-"`), and the species
# `soln_species`. Then compute $\mathrm{p}K_\mathrm{w}$ from its $\mathrm{p}K$
# (`.pK`) with the relation above; the decadic logarithm $\log_{10}$ is `np.log10`
# (`np.log` is the natural one). You should get $\Delta G = 276.0$ kJ/mol and
# $\mathrm{p}K_\mathrm{w} = 44.9$.

# %%
# HINT: `in_solution` takes the same two pieces as `tl.Reaction` for the gas phase: the equation and a dictionary of species, here `soln_species`.
# HINT: $\mathrm{p}K_\mathrm{w}$ is `autoprotolysis_soln.pK` minus $2 \log_{10} 55.3$; the decadic logarithm is `np.log10`.
autoprotolysis_soln = in_solution("2 H2O -> H3O+ + OH-", soln_species)  # BLANK
pK_w = autoprotolysis_soln.pK - 2 * np.log10(55.3)  # BLANK

print(f"ΔG(gas) = {autoprotolysis_gas.dG:.1f} kJ/mol")
print(f"ΔG(solution) = {autoprotolysis_soln.dG:.1f} kJ/mol, measured 99.8 kJ/mol")
print(f"pK_w = {pK_w:.1f}, measured 14.0")

# %% [markdown]
# The lecture arrived at 948 kJ/mol in the gas phase and, in solution, at 267 kJ/mol
# with COSMO and 149 kJ/mol with CPCM-X, against the measured 100 kJ/mol. The
# numbers here differ by up to 10 kJ/mol because the protocol differs: the
# gas-phase energies come from a density functional instead of coupled-cluster
# theory, geometry and wavenumbers are re-optimised in the continuum, and the
# cavity is built from other atomic radii. The conclusion is the same: the
# dielectric continuum recovers only about 80 % of the solvation free energy that
# the two ions need.

# %%
tl.budget.add(
    "ion-forming reaction: C-PCM instead of measured", autoprotolysis_soln.dG - 99.8,
    "autoprotolysis of water", "two small ions",
    part=6,
)
tl.budget.table()

# %% [markdown]
# ### Exercise · The thermodynamic cycle
#
# Split the result into the cycle: for each species, compute
# $\Delta G_\text{solv} = G_\text{soln} - G_\text{gas}$ (without the change of
# reference state) and its error against the measured values −26.4 (H₂O),
# −461.5 (H₃O⁺) and −438.1 kJ/mol (OH⁻). Then combine the three errors into the
# error of the reaction, with the stoichiometric coefficients of the equation.
# `soln_species["H3O+"]` is the entry H3O+ of the dictionary. You should get
# 182.0 kJ/mol for the reaction; the last line prints, for comparison, the deviation
# of $\Delta_\mathrm{r}G$ in solution from the measurement. Which species carries
# the error?

# %%
dG_solv_H2O = soln_species["H2O"].G - gas_species["H2O"].G
# HINT: The lines for H3O+ and OH- follow the line for H2O, with the other names in the square brackets.
# HINT: Products count with +1, reactants with their coefficient taken negative: the two ion errors minus twice the error of water.
dG_solv_H3O = soln_species["H3O+"].G - gas_species["H3O+"].G  # BLANK
dG_solv_OH = soln_species["OH-"].G - gas_species["OH-"].G  # BLANK
error_H2O = dG_solv_H2O - (-26.4)
error_H3O = dG_solv_H3O - (-461.5)
error_OH = dG_solv_OH - (-438.1)
error_reaction = error_H3O + error_OH - 2 * error_H2O  # BLANK

print(f"H2O:   ΔG_solv = {dG_solv_H2O:7.1f} kJ/mol, error {error_H2O:6.1f} kJ/mol")
print(f"H3O+:  ΔG_solv = {dG_solv_H3O:7.1f} kJ/mol, error {error_H3O:6.1f} kJ/mol")
print(f"OH-:   ΔG_solv = {dG_solv_OH:7.1f} kJ/mol, error {error_OH:6.1f} kJ/mol")
print(f"error of the reaction: {error_reaction:.1f} kJ/mol")
print(f"ΔG(solution) − measured: {autoprotolysis_soln.dG - 99.8:.1f} kJ/mol")

# %% [markdown] answer
# Water is solvated almost exactly; both ions are under-solvated by about
# 90 kJ/mol. Their first solvation shell is held by strong hydrogen bonds with
# partial charge transfer, which a dielectric medium does not contain. The errors
# add up because the reaction creates two ions. Their sum, 182 kJ/mol, accounts for
# nearly all of the deviation of $\Delta_\mathrm{r}G$ from the measurement
# (176 kJ/mol); the rest lies in the gas-phase reaction energy and in the measured
# data.

# %% [markdown]
# ## The p$K_\mathrm{a}$ of acetic acid, in two ways
#
# **Directly:**
# $\mathrm{HA + H_2O \rightleftharpoons A^- + H_3O^+}$, with
#
# $$\mathrm{p}K_\mathrm{a} = \frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10} - \log_{10}55.3 .$$
#
# `tl.decade()` returns $N k_\mathrm{B}T\ln 10$ in kJ/mol (5.71 kJ/mol at 298.15 K).
# Acetic acid and acetate have soft modes (acetate its methyl torsion at 14 cm⁻¹), so
# their vibrations are evaluated with the quasi-RRHO model of Part 3, as in Parts 5
# and 7.

# %%
acetic_soln = tl.thermochemistry(tl.reference.load("acetic acid", LEVEL, solvent="water"), vib="grimme")
acetate_soln = tl.thermochemistry(tl.reference.load("acetate", LEVEL, solvent="water"), vib="grimme")

direct_species = {"HA": acetic_soln, "A-": acetate_soln, "H2O": soln_species["H2O"], "H3O+": soln_species["H3O+"]}
direct_reaction = in_solution("HA + H2O -> A- + H3O+", direct_species)
pKa_direct = direct_reaction.dG / tl.decade() - np.log10(55.3)

print(f"direct: ΔG = {direct_reaction.dG:.1f} kJ/mol, pKa = {pKa_direct:.1f}, measured 4.76")

# %% [markdown]
# **Relative to a reference acid:**
# $\mathrm{HA + Ref^- \rightleftharpoons A^- + HRef}$, with
#
# $$\mathrm{p}K_\mathrm{a}(\mathrm{HA}) = \mathrm{p}K_\mathrm{a}(\mathrm{HRef}) + \frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10}.$$
#
# Formic acid ($\mathrm{p}K_\mathrm{a} = 3.75$) serves as the reference.
#
# ### Exercise · pKa relative to a reference acid
#
# Build the exchange reaction in solution with `in_solution` and `relative_species`.
# The equation uses the names of the dictionary, as in the formula above:
# `"HA + Ref- -> A- + HRef"`. Then compute the p$K_\mathrm{a}$ of acetic acid with
# the formula; its denominator $N k_\mathrm{B}T\ln 10$ is `tl.decade()`, in kJ/mol
# like `.dG`. You should get $\Delta G = 14.1$ kJ/mol and
# p$K_\mathrm{a} = 6.22$.

# %%
formic_soln = tl.thermochemistry(tl.reference.load("formic acid", LEVEL, solvent="water"), vib="grimme")
formate_soln = tl.thermochemistry(tl.reference.load("formate", LEVEL, solvent="water"), vib="grimme")
relative_species = {"HA": acetic_soln, "A-": acetate_soln, "HRef": formic_soln, "Ref-": formate_soln}

# HINT: The reaction follows the line for `direct_reaction`, with the equation of the exchange from the text and `relative_species`.
# HINT: The $\mathrm{p}K_\mathrm{a}$ is 3.75 plus $\Delta G$ divided by $N k_\mathrm{B} T \ln 10$; the denominator is `tl.decade()`, as in `pKa_direct`.
exchange_reaction = in_solution("HA + Ref- -> A- + HRef", relative_species)  # BLANK
pKa_relative = 3.75 + exchange_reaction.dG / tl.decade()  # BLANK

print(f"relative to formic acid: ΔG = {exchange_reaction.dG:.1f} kJ/mol, pKa = {pKa_relative:.2f}, measured 4.76")

# %% [markdown]
# **Questions.**
#
# 1. The direct route is wrong by about 20 p$K$ units, the relative route by about 1.5. The same model, the same molecules: where did the error go?
# 2. What limits the relative route? Think of a reference acid that is chemically very different from the acid of interest.
# 3. One p$K$ unit is 5.7 kJ/mol. Which accuracy would the direct route require of the solvation free energy of H₃O⁺?

# %% [markdown] answer
# 1. It cancels. On both sides of the exchange reaction stands a carboxylate with
#    a similar charge distribution; the continuum makes nearly the same error for
#    both. The direct route compares a carboxylate with H₃O⁺ and a neutral acid with
#    water.
# 2. Cancellation needs similar ions: a phenol or an ammonium ion against a
#    carboxylic acid cancels far less. The reference must be chosen for chemical
#    similarity, and the result inherits the uncertainty of its measured value.
#    The thermal contributions no longer cancel completely either: the methyl
#    torsion of acetate (14 cm⁻¹) turns almost freely and has no counterpart in
#    formate. With the harmonic model the p$K_\mathrm{a}$ is 5.87, with Grimme's
#    model 6.22, with Truhlar's 6.51.
# 3. About 1 % of 462 kJ/mol, which no continuum model reaches for this ion.

# %%
tl.budget.add("pKa: direct route instead of measured", (pKa_direct - 4.76) * tl.decade(), "acetic acid, C-PCM", "pKa error in kJ/mol", part=6)
tl.budget.add("pKa: relative route instead of measured", (pKa_relative - 4.76) * tl.decade(), "acetic acid vs formic acid", "error cancellation", part=6)
tl.budget.table()

# %% [markdown]
# ## Exercise · The fast method (optional)
#
# Repeat the relative p$K_\mathrm{a}$ with GFN2-xTB and ALPB, for acetic acid and
# for chloroacetic acid (measured 4.76 and 2.87). The function `xtb_in_water`
# optimises in the continuum, computes the frequencies and, if the structure has
# imaginary modes, tries to move on to a minimum (`tl.to_minimum`); the vibrations
# are evaluated with the quasi-RRHO model. The six species and the
# p$K_\mathrm{a}$ of acetic acid are written out; complete chloroacetic acid (you
# should get 3.49). Read the warnings below the cell. Is the trend right? Is the
# result usable?

# %%
def xtb_in_water(smiles, name):
    """GFN2-xTB/ALPB thermochemistry in water, with quasi-RRHO vibrations."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    result = tl.optfreq(molecule, solvent="water")
    minimum = tl.to_minimum(result, solvent="water")
    return tl.thermochemistry(minimum, vib="grimme")


formic_xtb = xtb_in_water("OC=O", "formic acid")
formate_xtb = xtb_in_water("[O-]C=O", "formate")
acetic_xtb = xtb_in_water("CC(=O)O", "acetic acid")
acetate_xtb = xtb_in_water("CC(=O)[O-]", "acetate")
chloroacetic_xtb = xtb_in_water("OC(=O)CCl", "chloroacetic acid")
chloroacetate_xtb = xtb_in_water("[O-]C(=O)CCl", "chloroacetate")

acetic_species_xtb = {"HA": acetic_xtb, "A-": acetate_xtb, "HRef": formic_xtb, "Ref-": formate_xtb}
acetic_exchange_xtb = in_solution("HA + Ref- -> A- + HRef", acetic_species_xtb)
pKa_acetic_xtb = 3.75 + acetic_exchange_xtb.dG / tl.decade()

# HINT: The three lines for chloroacetic acid follow the three lines for acetic acid: only `HA` and `A-` change.
# HINT: In the dictionary, `HA` is `chloroacetic_xtb` and `A-` is `chloroacetate_xtb`; the reference stays formic acid and formate.
chloroacetic_species_xtb = {"HA": chloroacetic_xtb, "A-": chloroacetate_xtb, "HRef": formic_xtb, "Ref-": formate_xtb}  # BLANK
chloroacetic_exchange_xtb = in_solution("HA + Ref- -> A- + HRef", chloroacetic_species_xtb)  # BLANK
pKa_chloroacetic_xtb = 3.75 + chloroacetic_exchange_xtb.dG / tl.decade()  # BLANK

print(f"acetic acid:       pKa = {pKa_acetic_xtb:5.2f}, measured 4.76")
print(f"chloroacetic acid: pKa = {pKa_chloroacetic_xtb:5.2f}, measured 2.87")

# %% [markdown] answer
# The order of the two acids is reproduced, but the values scatter: acetic acid
# (10.37) is off by 5.6 units, chloroacetic acid (3.49) by 0.6, with no way of
# telling in advance. Against the DFT route of the previous exercise (6.22), the
# fast method raises $\Delta G$ of the acetic acid exchange by 24 kJ/mol, and no
# single cause dominates:
#
# - 6.5 kJ/mol from the electronic reaction energy in the gas phase (GFN2-xTB
#   23.8 kJ/mol, B3LYP-D4 17.3 kJ/mol);
# - 10 kJ/mol from the solvation: ALPB under-solvates acetate by 43 kJ/mol and
#   formate by 31 kJ/mol (ion table above);
# - 7 kJ/mol from the thermal contributions, most of it from the methyl torsion of
#   acetate. For acetate `tl.to_minimum` finds no minimum (the warnings): with
#   GFN2-xTB its methyl group turns almost freely, with a barrier of 0.03 kJ/mol,
#   and the lowest mode changes between small real and imaginary values from one
#   structure to the next. The imaginary mode is left out of the sum. Treated as a
#   free rotor (σ = 6, as the methyl group of toluene in Part 4) it would add
#   9 J/(mol K) to $S$ of acetate, 0.25 p$K$ units.
#
# Each of them exceeds 5.7 kJ/mol, one p$K$ unit. As in
# Part 2: geometries and thermal contributions from the fast method, energies
# from a better one; and a soft mode that is a rotor needs a rotor model.

# %% [markdown]
# ## What to take away
#
# - $G$ in solution = gas-phase $G$ + change of reference state (7.96 kJ/mol per species at 298 K) + solvation free energy.
# - Continuum models reach a few kJ/mol for neutral molecules. For small ions the errors are 30 to 90 kJ/mol, depending on the model: the largest entries in the budget after the electronic energy.
# - Reactions that create or destroy ions expose the continuum error in full. Reactions that keep the number and kind of ions (proton exchange with a similar reference) let it cancel.
# - A calculated p$K_\mathrm{a}$ is a statement about error cancellation as much as about the molecule.
#
# **To discuss.** The relative route avoids the error of the continuum for ions
# without removing it. What would a calculation have to contain so that the direct
# route works? Part 7 tries one answer.

# %% [markdown]
# ## Going further (open)
#
# - **The choice of reference.** With the fast method (exercise *The fast method*), predict the p$K_\mathrm{a}$ of chloroacetic acid (measured 2.87) once relative to formic acid and once relative to acetic acid (4.76). Which reference is better, and can you say why before computing? Then try an acid of another kind, phenol (`Oc1ccccc1`, measured 9.99), against the same references.
# - **A tautomer equilibrium.** 2-Hydroxypyridine (`Oc1ccccn1`) and 2-pyridone (`O=c1cccc[nH]1`) are nearly equal in energy in the gas phase; in water the pyridone dominates by about three orders of magnitude. Reproduce the trend with GFN2-xTB and ALPB. Which property of the two tautomers explains the solvent effect?
# - **Other solvents.** Repeat the solvation free energies of the section *Solvation free energies from a continuum model* in another solvent (`solvent="hexane"`, `"dmso"`, `"methanol"`) and predict partition coefficients between two solvents from the differences.

# %% [markdown] answer: Notes on these questions
# Reference acids: cancellation needs chemically similar ions, which suggests acetic
# acid as the reference for chloroacetic acid. With the fast method the opposite
# comes out: 3.49 relative to formic acid and −2.12 relative to acetic acid
# (measured 2.87), because the large error of acetate (answer to the exercise)
# enters with the reference. A reference helps only if the method describes it as
# well as the acid of interest: test it first by computing its own p$K_\mathrm{a}$
# against a second reference. Neither carboxylic acid is a good reference for
# phenol. Tautomers: the pyridone has the much larger dipole moment and is
# solvated more strongly. Other solvents: the partition coefficient
# $P = c_\mathrm{B}/c_\mathrm{A}$ between solvents A and B follows from
# $\log_{10} P = -\left[\Delta G_\text{solv}(\mathrm{B}) - \Delta G_\text{solv}(\mathrm{A})\right]/(N k_\mathrm{B}T\ln 10)$.
