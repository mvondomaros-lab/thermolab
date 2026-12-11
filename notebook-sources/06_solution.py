# %% [markdown]
# # Part 6 · Free energies in solution
#
# **Goal.** Carry a gas-phase free energy into solution with a thermodynamic
# cycle and a continuum model, and find out what that step is worth. After this
# part you can
#
# - assemble $G$ in solution from gas-phase thermochemistry, solvation free energy and the change of reference state,
# - compute solvation free energies with a continuum model and compare them with measurements,
# - predict a p$K_\mathrm{a}$ directly and relative to a reference acid, and explain why the two differ in quality,
# - name the dominant error of continuum models for ions and the reactions in which it cancels.
#
# The cycle for every species X:
#
# $$G_\text{soln}(\mathrm{X},\,1\ \mathrm{mol/L}) = \underbrace{G_\text{gas}(\mathrm{X},\,1\ \mathrm{bar})}_{\text{Parts 1–5}} \;+\; \underbrace{N k_\mathrm{B}T\ln\frac{c^\circ k_\mathrm{B}T}{p^\circ}}_{\text{1 bar}\,\to\,1\ \mathrm{mol/L}} \;+\; \underbrace{\Delta G_\text{solv}(\mathrm{X})}_{\text{gas}\,\to\,\text{solution, same concentration}}$$

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact
from scipy.constants import e, epsilon_0

import thermolab as tl
from thermolab.constants import ANGSTROM, HARTREE_KJ_PER_MOL, N_A, R

warnings.simplefilter("ignore", tl.ThermoWarning)
T0 = 298.15
LN10 = np.log(10)

# %% [markdown]
# ## 1 · The change of reference state
#
# Gas-phase free energies refer to 1 bar, i.e. to a concentration of
# $p/(k_\mathrm{B}T) = 0.040$ mol/L. Solution chemistry uses 1 mol/L. Compressing an
# ideal gas by the factor 24.8 costs

# %%
shift = tl.standard_state_shift()
print(f"{shift:.2f} kJ/mol per species at {T0} K  =  N k_B T ln({np.exp(shift * 1e3 / (R * T0)):.1f})")

# %% [markdown]
# The term cancels in reactions that keep the number of dissolved species, and
# contributes $\Delta n \times 7.96$ kJ/mol otherwise: more than a decade in $K$ per
# molecule gained or lost.
#
# ## 2 · Solvation free energies from a continuum model
#
# A continuum model replaces the solvent by a polarisable medium around a cavity
# that contains the solute. The solute polarises the medium, the medium acts back
# on the solute, and the electronic-structure calculation includes this reaction
# field self-consistently. Non-electrostatic contributions (cavity formation,
# dispersion) are added as parametrised terms.
#
# In practice it is one keyword: `solvent="water"`. With xtb this selects the ALPB
# model. The solvation free energy is the difference between the two calculations,
# each at its own optimised geometry:

# %%
def solvation(smiles, name):
    """ΔG_solv in kJ/mol from two optimisations, in water and in the gas phase."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    return (tl.optimize(molecule, solvent="water").energy - tl.optimize(molecule).energy) * HARTREE_KJ_PER_MOL


neutral = {  # name: (SMILES, measured hydration free energy in kJ/mol)
    "water": ("O", -26.4),
    "methanol": ("CO", -21.4),
    "ammonia": ("N", -18.0),
    "acetic acid": ("CC(=O)O", -28.0),
    "benzene": ("c1ccccc1", -3.6),
    "methane": ("C", 8.4),
}
table = pd.DataFrame(
    {name: {"ALPB": solvation(s, name), "measured": measured} for name, (s, measured) in neutral.items()}
).T
table["error"] = table["ALPB"] - table["measured"]
table.round(1)

# %% [markdown]
# **Questions.**
#
# 1. Methane dissolves with a *positive* free energy although it attracts water by dispersion. Which contribution of the model has to produce the positive sign?
# 2. How large is the typical error for these neutral molecules on the scale of 5.7 kJ/mol?

# %% [markdown] solution
# **Answers.** (1) The cavity term: making room in water costs free energy
# (largely entropy of the water structure); a purely electrostatic continuum would
# give a value near zero for methane. (2) A few kJ/mol up to about 10 kJ/mol: around
# one decade in a partition coefficient.

# %% [markdown]
# ### Ions
#
# For ions the solvation free energy is two orders of magnitude larger. Measured
# values (1 mol/L in both phases): H₃O⁺ −462, OH⁻ −438, acetate −325, formate −319 kJ/mol.

# %%
ions = {
    "H3O+": ("[OH3+]", -461.5),
    "OH-": ("[OH-]", -438.1),
    "acetate": ("CC(=O)[O-]", -324.7),
    "formate": ("[O-]C=O", -319.0),
}
# BEGIN SOLUTION
# HINT: Exactly as for the neutral molecules: call solvation(smiles, name) for each ion and put ALPB and measured values into a DataFrame called ion_table; add the column 'error'.
ion_table = pd.DataFrame(
    {name: {"ALPB": solvation(s, name), "measured": measured} for name, (s, measured) in ions.items()}
).T
ion_table["error"] = ion_table["ALPB"] - ion_table["measured"]
# END SOLUTION
ion_table.round(1)

# %% [markdown]
# The Born model from the lecture explains the size: a charge $ze$ in a cavity of
# radius $a$ gains $-\dfrac{z^2e^2}{8\pi\varepsilon_0 a}\left(1-\dfrac{1}{\varepsilon_r}\right)$.
# For $a = 1.5$ Å that is about −460 kJ/mol, and a change of the radius by 0.1 Å
# changes it by 30 kJ/mol. The cavity radius is a model parameter; for small,
# strongly hydrogen-bonding ions no single radius is right.

# %%
@interact(a=(0.8, 4.0, 0.1), eps=(1.0, 80.0, 1.0))
def born_model(a=1.5, eps=78.4):
    """Born solvation free energy of a singly charged ion against the cavity radius."""
    radii = np.linspace(0.8, 4.0, 200)
    born = lambda r: -(e**2) * N_A / (8 * np.pi * epsilon_0 * r * ANGSTROM) * (1 - 1 / eps) / 1e3  # noqa: E731
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(radii, born(radii), color="0.2")
    ax.plot(a, born(a), "o", color="C3")
    for (name, (_, measured)), colour in zip(ions.items(), ("C0", "C1", "C2", "C4")):
        ax.axhline(measured, color=colour, lw=0.9, ls="--", label=name)
    ax.set_xlabel("cavity radius $a$ / Å")
    ax.set_ylabel("ΔG$_{solv}$ / kJ mol$^{-1}$")
    ax.set_ylim(-900, 0)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    print(f"a = {a:.1f} Å, ε_r = {eps:.0f}:  ΔG_solv = {born(a):.0f} kJ/mol;  0.1 Å more: {born(a + 0.1) - born(a):+.0f} kJ/mol")

# %% [markdown]
# Move the sliders. Which radius would each ion need? How much of the solvation
# free energy is already there at $\varepsilon_r = 10$, and what does that say about
# the sensitivity of the result to the solvent's dielectric constant?

# %%
tl.budget.add("continuum solvation, neutral molecule", table["error"].abs().mean(), "six small molecules, ALPB", "mean absolute error")
tl.budget.add("continuum solvation, small ion", ion_table["error"].abs().mean(), "H3O+, OH-, carboxylates, ALPB", "mean absolute error")
tl.budget.table().round(2)

# %% [markdown]
# ### A better continuum model
#
# ALPB describes the electrostatics with an analytical formula built on atomic
# radii. The lecture introduced models that solve the electrostatic problem on a
# cavity surface (COSMO) and then correct the result for a real solvent
# statistically (COSMO-RS). xtb offers a model of this family, CPCM-X; select it
# with `solvent="cpcmx:water"`. It provides single-point energies only, so the
# geometry is taken from the ALPB optimisation.

# %%
def solvation_with(smiles, name, model):
    """ΔG_solv in kJ/mol at the ALPB geometry with another continuum model of xtb."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    in_water = tl.optimize(molecule, solvent="water").molecule
    energy = tl.singlepoint(in_water, solvent=f"{model}:water").energy
    return (energy - tl.optimize(molecule).energy) * HARTREE_KJ_PER_MOL


both = {**neutral, **ions}
models = pd.DataFrame(
    {
        name: {
            "ALPB": solvation(s, name),
            "CPCM-X": solvation_with(s, name, "cpcmx"),
            "measured": measured,
        }
        for name, (s, measured) in both.items()
    }
).T
models.round(1)

# %% [markdown]
# **Questions.**
#
# 1. For which species does the more elaborate model help most, and for which not at all?
# 2. Both models contain parameters fitted to measured solvation free energies. What does that mean for molecules unlike those in the fitting set?

# %% [markdown] solution
# **Answers.** (1) The anions improve by tens of kJ/mol and end within 10 kJ/mol
# of the measurement; H₃O⁺ does not improve (36 and 63 kJ/mol under-solvated); the
# neutral molecules are comparable.
# (2) The models interpolate. Small, highly charged ions with strong, directional
# hydrogen bonds are at the edge of what a fitted continuum can represent.

# %%
tl.budget.add(
    "continuum model: ALPB vs CPCM-X", (models["CPCM-X"] - models["ALPB"]).loc[list(ions)].abs().mean(),
    "four small ions", "mean absolute difference",
)

# %% [markdown]
# ## 3 · Autoprotolysis of water
#
# $$\mathrm{2\,H_2O \rightleftharpoons H_3O^+ + OH^-}$$
#
# Measured: $\mathrm{p}K_\mathrm{w} = 14.0$. With all three species referred to
# 1 mol/L (pure water is 55.3 mol/L) this corresponds to
# $\Delta_\mathrm{r}G = N k_\mathrm{B}T \ln 10\,(14.0 + 2\log_{10}55.3) = 99.8$ kJ/mol.
#
# The reference data contain the three species in the gas phase and in water
# (B3LYP-D4/def2-TZVPD with the C-PCM continuum model, $\varepsilon_r = 78.36$;
# anions need the diffuse functions of this basis set).

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
names = {"H2O": "water", "H3O+": "hydronium", "OH-": "hydroxide"}
gas = {key: tl.reference.load(full, LEVEL) for key, full in names.items()}
water = {key: tl.reference.load(full, LEVEL, solvent="water") for key, full in names.items()}

gas_reaction = tl.Reaction("2 H2O -> H3O+ + OH-", {k: tl.thermochemistry(r) for k, r in gas.items()})
print(gas_reaction)

# %% [markdown]
# In the gas phase the reaction is hopeless: separating charges costs almost
# 1000 kJ/mol. Solvation of the two ions has to pay back nearly 850 kJ/mol.
#
# The thermochemistry in solution uses the same partition functions, evaluated
# with the energy, geometry and wavenumbers obtained in the continuum, plus the
# change of reference state for every species.

# %%
def in_solution(equation, results):
    """Reaction with all species at 1 mol/L in solution."""
    species = {key: tl.thermochemistry(r) for key, r in results.items()}
    return tl.Reaction(equation, species, shifts=dict.fromkeys(species, shift))


# BEGIN SOLUTION
# HINT: in_solution(equation, results) with the dictionary `water` (the three species computed in the continuum).
autoprotolysis = in_solution("2 H2O -> H3O+ + OH-", water)
# END SOLUTION
print(f"ΔG(gas) = {gas_reaction.dG:.1f} kJ/mol,  ΔG(solution) = {autoprotolysis.dG:.1f} kJ/mol,  measured 99.8")
print(f"pK_w = {autoprotolysis.pK - 2 * np.log10(55.3):.1f}  (measured 14.0)")

# %% [markdown]
# The lecture arrived at 948 kJ/mol in the gas phase and, in solution, at 267 kJ/mol
# with COSMO and 149 kJ/mol with CPCM-X, against the measured 100 kJ/mol. The
# numbers here differ by up to 10 kJ/mol because the protocol differs: the
# gas-phase energies come from a density functional instead of coupled-cluster
# theory, geometry and wavenumbers are re-optimised in the continuum, and the
# cavity is built from other atomic radii. The message is the same: a plain
# dielectric continuum recovers only about 80 % of the solvation free energy
# that the two ions need.

# %% [markdown]
# **Exercise.** Split the result into the cycle: for each species, compute
# $\Delta G_\text{solv} = G_\text{soln} - G_\text{gas}$ (without the reference-state
# term) and compare with the measured values −26.4, −461.5 and −438.1 kJ/mol. Which
# species carries the error?

# %%
# BEGIN SOLUTION
# HINT: For each species: tl.thermochemistry(water[key]).G - tl.thermochemistry(gas[key]).G. The error of the reaction is error(H3O+) + error(OH-) - 2 error(H2O).
cycle = pd.DataFrame(
    {
        key: {
            "ΔG_solv": tl.thermochemistry(water[key]).G - tl.thermochemistry(gas[key]).G,
            "measured": measured,
        }
        for key, measured in (("H2O", -26.4), ("H3O+", -461.5), ("OH-", -438.1))
    }
).T
cycle["error"] = cycle["ΔG_solv"] - cycle["measured"]
display(cycle.round(1))
print(f"error of the reaction: {cycle.loc['H3O+', 'error'] + cycle.loc['OH-', 'error'] - 2 * cycle.loc['H2O', 'error']:.1f} kJ/mol")
tl.budget.add("continuum solvation in an ion-forming reaction", autoprotolysis.dG - 99.8, "autoprotolysis of water, C-PCM", "two small ions")
# END SOLUTION

# %% [markdown] solution
# Both ions are under-solvated by the continuum: their first solvation shell is
# held by strong hydrogen bonds with partial charge transfer, which a dielectric
# medium does not contain. The errors add up because the reaction creates two ions.


# %% [markdown]
# ## 4 · The p$K_\mathrm{a}$ of acetic acid, in two ways
#
# **Directly:**
# $\mathrm{HA + H_2O \rightleftharpoons A^- + H_3O^+}$, with
# $\mathrm{p}K_\mathrm{a} = \dfrac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10} - \log_{10}55.3$.

# %%
acids = {"HA": "acetic acid", "A-": "acetate", "H2O": "water", "H3O+": "hydronium"}
solution = {key: tl.reference.load(full, LEVEL, solvent="water") for key, full in acids.items()}
direct = in_solution("HA + H2O -> A- + H3O+", solution)
print(f"direct: ΔG = {direct.dG:.1f} kJ/mol, pKa = {direct.pK - np.log10(55.3):.1f}   (measured 4.76)")

# %% [markdown]
# **Relative to a reference acid:**
# $\mathrm{HA + Ref^- \rightleftharpoons A^- + HRef}$, with
# $\mathrm{p}K_\mathrm{a}(\mathrm{HA}) = \mathrm{p}K_\mathrm{a}(\mathrm{HRef}) + \dfrac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10}$.
#
# Formic acid ($\mathrm{p}K_\mathrm{a} = 3.75$) serves as the reference.

# %%
def relative_pKa(acid, base, reference_pKa=3.75):
    """pKa from proton exchange with formic acid (names of the reference data)."""
    # BEGIN SOLUTION
    # HINT: Load the four species with tl.reference.load(name, LEVEL, solvent='water') into a dict with the keys HA, A-, HRef, Ref-; build in_solution('HA + Ref- -> A- + HRef', ...); pKa = reference_pKa + ΔG / (R T ln 10), with ΔG in J/mol.
    results = {
        "HA": tl.reference.load(acid, LEVEL, solvent="water"),
        "A-": tl.reference.load(base, LEVEL, solvent="water"),
        "HRef": tl.reference.load("formic acid", LEVEL, solvent="water"),
        "Ref-": tl.reference.load("formate", LEVEL, solvent="water"),
    }
    exchange = in_solution("HA + Ref- -> A- + HRef", results)
    return reference_pKa + exchange.dG * 1e3 / (R * T0 * LN10)
    # END SOLUTION


print(f"acetic acid: pKa = {relative_pKa('acetic acid', 'acetate'):.2f}   (measured 4.76)")

# %% [markdown]
# **Questions.**
#
# 1. The direct route is wrong by many p$K$ units, the relative route by about one. The same model, the same molecules: where did the error go?
# 2. What limits the relative route? Think of a reference acid that is chemically very different from the acid of interest.
# 3. One p$K$ unit is 5.7 kJ/mol. Which accuracy would the direct route require of the solvation free energy of H₃O⁺?

# %% [markdown] solution
# **Answers.** (1) It cancelled. On both sides of the exchange reaction stands a
# carboxylate with a similar charge distribution; the continuum makes nearly the
# same error for both. The direct route compares a carboxylate with H₃O⁺ and a
# neutral acid with water. (2) Cancellation needs similar ions: a phenol or an
# ammonium ion against a carboxylic acid cancels far less. The reference must be
# chosen for chemical similarity, and the result inherits its measured value.
# (3) About 1 % of 462 kJ/mol, which no continuum model reaches for this ion.

# %%
tl.budget.add("pKa, direct route", (direct.pK - np.log10(55.3) - 4.76) * tl.decade(), "acetic acid, C-PCM", "error in kJ/mol")
tl.budget.add("pKa, relative to a similar acid", (relative_pKa("acetic acid", "acetate") - 4.76) * tl.decade(), "acetic acid vs formic acid", "error cancellation")
tl.budget.table().round(2)

# %% [markdown]
# ## 5 · Exercise: the fast method (optional)
#
# Repeat the relative p$K_\mathrm{a}$ of acetic acid and chloroacetic acid with
# GFN2-xTB and ALPB (`tl.optfreq(molecule, solvent="water")`; check for imaginary
# modes and use `tl.to_minimum(result, solvent="water")` where needed). SMILES: formic acid
# `OC=O`, formate `[O-]C=O`, acetic acid `CC(=O)O`, acetate `CC(=O)[O-]`,
# chloroacetic acid `OC(=O)CCl`, chloroacetate `[O-]C(=O)CCl`.
# Is the trend right? Is the result usable?

# %%
# BEGIN SOLUTION
# HINT: tl.optfreq(tl.Molecule.from_smiles(smiles, name=...), solvent='water') for the six species, then the same exchange reaction as above with these results.
smiles = {
    "formic acid": "OC=O", "formate": "[O-]C=O", "acetic acid": "CC(=O)O", "acetate": "CC(=O)[O-]",
    "chloroacetic acid": "OC(=O)CCl", "chloroacetate": "[O-]C(=O)CCl",
}
fast = {
    name: tl.to_minimum(tl.optfreq(tl.Molecule.from_smiles(s, name=name), solvent="water"), solvent="water")
    for name, s in smiles.items()
}
for acid, base, measured in (("acetic acid", "acetate", 4.76), ("chloroacetic acid", "chloroacetate", 2.87)):
    results = {"HA": fast[acid], "A-": fast[base], "HRef": fast["formic acid"], "Ref-": fast["formate"]}
    exchange = in_solution("HA + Ref- -> A- + HRef", results)
    print(f"{acid:18s} pKa = {3.75 + exchange.dG * 1e3 / (R * T0 * LN10):6.2f}   (measured {measured})")
# END SOLUTION

# %% [markdown] solution
# The order of the two acids is reproduced, but the values scatter: acetic acid is
# off by almost six units, chloroacetic acid by less than one, with no way of telling
# in advance:
# the semiempirical energies of the acid/anion pairs are not accurate enough for a
# quantity in which 5.7 kJ/mol is one unit. As in Part 2: geometries and thermal
# contributions from the fast method, energies from a better one.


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
# - **The choice of reference.** With the fast method (section 5), predict the p$K_\mathrm{a}$ of chloroacetic acid (measured 2.87) once relative to formic acid and once relative to acetic acid (4.76). Which reference is better, and can you say why before computing? Then try an acid of another kind, phenol (`Oc1ccccc1`, measured 9.99), against the same references.
# - **A tautomer equilibrium.** 2-Hydroxypyridine (`Oc1ccccn1`) and 2-pyridone (`O=c1cccc[nH]1`) are nearly equal in energy in the gas phase; in water the pyridone dominates by about three orders of magnitude. Reproduce the trend with GFN2-xTB and ALPB. Which property of the two tautomers explains the solvent effect?
# - **Other solvents.** Repeat the solvation free energies of section 2 in another solvent (`solvent="hexane"`, `"dmso"`, `"methanol"`) and predict partition coefficients between two solvents from the differences.

# %% [markdown] solution
# **Notes.** Reference acids: cancellation needs chemically similar ions, so acetic
# acid is the better reference for chloroacetic acid and neither carboxylic acid is
# a good one for phenol. Tautomers: the pyridone has the much larger dipole moment
# and is solvated more strongly.
