# %% [markdown]
# # Part 6: Free energies in solution
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Predict the acidity of acetic acid in water from calculations. The first
# attempt will fail. You will test the possible causes one by one and repair the
# calculation. After this part you can
#
# - put together $\Delta_\mathrm{r}G$ in solution with a thermodynamic cycle,
# - locate an error by splitting a result into the steps of the cycle,
# - predict a p$K_\mathrm{a}$ relative to a reference acid, and say why this works,
# - compute solvation free energies with a continuum model and judge their size.
#
# The thermodynamic cycle of the lecture gives $G$ of every species X in solution at
# 1 mol/L:
#
# $$G_\text{soln}(\mathrm{X}) = \underbrace{G_\text{gas}(\mathrm{X})}_{\text{1 bar, Parts 1–5}} \;+\; \underbrace{N k_\mathrm{B}T\ln\frac{c^\circ k_\mathrm{B}T}{p^\circ}}_{\text{1 bar}\,\to\,1\ \mathrm{mol/L}} \;+\; \underbrace{\Delta G_\text{solv}(\mathrm{X})}_{\text{gas}\,\to\,\text{solution, same concentration}}$$
#
# The first cell loads NumPy, matplotlib, ThermoLab with `viz`, and constants.

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import ANGSTROM, HARTREE_KJ_PER_MOL, N_A

T = 298.15  # K

# %% [markdown]
# ## Reference states
#
# Compressing an ideal gas from 1 bar, which is 0.040 mol/L, to 1 mol/L raises its free
# energy by the second term of the cycle. `tl.standard_state_shift()` returns it, and
# `tl.decade()` returns $N k_\mathrm{B}T\ln 10$, the change of $G$ that changes $K$ by a
# factor of 10. Both are in kJ/mol.

# %%
shift = tl.standard_state_shift()
print(f"1 bar -> 1 mol/L: {shift:.2f} kJ/mol per species")
print(f"N k_B T ln 10:    {tl.decade():.2f} kJ/mol")

# %% [markdown]
# Water is the solvent, at 55.3 mol/L. The p$K_\mathrm{a}$ is defined without it,
# $K_\mathrm{a} = [\mathrm{A^-}][\mathrm{H_3O^+}]/[\mathrm{HA}]$. For the reaction
# $\mathrm{HA + H_2O \rightleftharpoons A^- + H_3O^+}$ with every species at 1 mol/L, water
# included, $K = K_\mathrm{a}/55.3$, so
#
# $$\mathrm{p}K_\mathrm{a} = \frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10} - \log_{10}55.3 .$$
#
# ## Acetic acid, first attempt
#
# The measured p$K_\mathrm{a}$ of acetic acid is 4.76. The reference data contain the
# four species of the reaction, calculated with density functional theory
# (B3LYP-D4/def2-TZVPD) in the continuum model C-PCM, a dielectric around a cavity
# that holds the molecule. `solvent="water"` loads these results; geometry,
# wavenumbers and energy were all obtained in the continuum. Acetate turns its methyl
# group almost freely (lowest mode 14 cm⁻¹), so the two acids are evaluated with the
# quasi-RRHO model of Part 3.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
soln_species = {
    "HA": tl.thermochemistry(tl.reference.load("acetic acid", LEVEL, solvent="water"), vib="grimme"),
    "A-": tl.thermochemistry(tl.reference.load("acetate", LEVEL, solvent="water"), vib="grimme"),
    "H2O": tl.thermochemistry(tl.reference.load("water", LEVEL, solvent="water")),
    "H3O+": tl.thermochemistry(tl.reference.load("hydronium", LEVEL, solvent="water")),
}

# %% [markdown]
# ### Exercise: The direct route
#
# Build the reaction from `soln_species`, with the equation `"HA + H2O -> A- + H3O+"`, as
# for the water-gas shift reaction in Part 2. Then compute the p$K_\mathrm{a}$ with the
# formula above; the decadic logarithm $\log_{10}$ is `np.log10`.

# %%
# HINT: `tl.Reaction` takes the equation as text and the dictionary of species.
# HINT: The p$K_\mathrm{a}$ is `direct.dG` divided by `tl.decade()`, minus `np.log10(55.3)` (with `np.log`, the natural logarithm, the result is 2 units too small).
direct = tl.Reaction("HA + H2O -> A- + H3O+", soln_species)  # BLANK
pKa_direct = direct.dG / tl.decade() - np.log10(55.3)  # BLANK

print(f"ΔG = {direct.dG:.1f} kJ/mol, pKa = {pKa_direct:.1f}, measured 4.76")

# %% [markdown]
# 27.0 instead of 4.76: according to this calculation, vinegar would be a weaker acid
# than ethanol (p$K_\mathrm{a} \approx 16$). The error is 127 kJ/mol, a factor of
# $10^{22}$ in $K_\mathrm{a}$.

# %%
tl.budget.add("pKa, direct route: C-PCM instead of measured", (pKa_direct - 4.76) * tl.decade(), "acetic acid", part=6)

# %% [markdown]
# ## Four suspects
#
# The error has to sit in one of these places:
#
# 1. the change of reference state,
# 2. the gas-phase reaction,
# 3. the solvation of the two neutral molecules, HA and H₂O,
# 4. the solvation of the two ions, A⁻ and H₃O⁺.
#
# **Question.** The change of reference state is 7.96 kJ/mol per species, and the term
# $\log_{10}55.3$ is 1.74 p$K$ units. Can either of them explain 22 units?

# %% [markdown] answer
# No. The reaction has two species on each side, so the four shifts of 7.96 kJ/mol cancel
# exactly. The term $\log_{10}55.3$ belongs to the definition of $K_\mathrm{a}$ and is too
# small by an order of magnitude. Suspect 1 is cleared.

# %% [markdown]
# ### Exercise: The gas phase
#
# The same reference data contain the four species in the gas phase. Measured, the
# reaction in the gas phase has $\Delta_\mathrm{r}G = 767$ kJ/mol: the gas-phase acidity of
# acetic acid (1427 kJ/mol) minus the gas-phase basicity of water (660 kJ/mol). Build the
# gas-phase reaction, and convert its error into p$K$ units.

# %%
gas_species = {
    "HA": tl.thermochemistry(tl.reference.load("acetic acid", LEVEL), vib="grimme"),
    "A-": tl.thermochemistry(tl.reference.load("acetate", LEVEL), vib="grimme"),
    "H2O": tl.thermochemistry(tl.reference.load("water", LEVEL)),
    "H3O+": tl.thermochemistry(tl.reference.load("hydronium", LEVEL)),
}

# HINT: The gas-phase reaction follows the line for `direct` in the previous exercise, with `gas_species`.
# HINT: The error is `gas.dG - 767`; one p$K$ unit is `tl.decade()` kJ/mol.
gas = tl.Reaction("HA + H2O -> A- + H3O+", gas_species)  # BLANK
gas_units = (gas.dG - 767) / tl.decade()  # BLANK

print(f"gas phase: ΔG = {gas.dG:.1f} kJ/mol, measured 767 kJ/mol")
print(f"error: {gas_units:.1f} pKa units")

# %% [markdown]
# Separating the charges costs 760 kJ/mol in the gas phase; solvation returns all but
# 164 kJ/mol of it. Density functional theory misses the measured value by 7 kJ/mol,
# 1.3 units, which is within the uncertainty of the measurement (8 kJ/mol), and in the wrong
# direction: it makes the acid slightly stronger. Suspect 2 is
# cleared.
#
# ### Exercise: Solvation
#
# The solvation free energy of a species is the difference between the two calculations,
# $\Delta G_\text{solv} = G_\text{soln} - G_\text{gas}$ (third step of the cycle). Complete
# the function `solvation_error`, which compares it with the measured value;
# `soln_species["HA"]` is the entry HA of the dictionary. Then add up the four errors with
# the coefficients of the reaction and convert the sum into p$K$ units.

# %%
def solvation_error(name, measured):
    """C-PCM solvation free energy of a species minus the measured value, in kJ/mol."""
    # HINT: Subtract the `.G` of `gas_species[name]` from the `.G` of `soln_species[name]`.
    dG_solv = soln_species[name].G - gas_species[name].G  # BLANK
    return dG_solv - measured


error_HA = solvation_error("HA", -28.0)
error_H2O = solvation_error("H2O", -26.4)
error_A = solvation_error("A-", -324.7)
error_H3O = solvation_error("H3O+", -461.5)
# HINT: Products minus reactants, as for a reaction: the errors of A⁻ and H₃O⁺ count with +1, those of HA and H₂O with −1.
solvation_units = (error_A + error_H3O - error_HA - error_H2O) / tl.decade()  # BLANK

print(f"neutral: HA {error_HA:5.1f} kJ/mol, H2O {error_H2O:5.1f} kJ/mol")
print(f"ions:    A- {error_A:5.1f} kJ/mol, H3O+ {error_H3O:5.1f} kJ/mol")
print(f"together: {solvation_units:.1f} pKa units")

# %% [markdown]
# **Question.** Which suspect is guilty?

# %% [markdown] answer
# The solvation of the ions. The continuum solvates water and acetic acid within 1.3 kJ/mol,
# but it under-solvates acetate by 43 kJ/mol and H₃O⁺ by 93 kJ/mol. Together they shift the
# p$K_\mathrm{a}$ up by 24 units; the gas phase shifts it down by 1.3. This accounts for the
# error of 22 units. The error of H₃O⁺ is the larger one.

# %% [markdown]
# ## The repair
#
# If the error lies in the solvation of ions, a reaction that keeps the same kind of ion on
# both sides should let it cancel. Let acetic acid give its proton to the anion of a
# similar acid, formic acid ($\mathrm{p}K_\mathrm{a} = 3.75$), instead of to water:
#
# $$\mathrm{HA + Ref^- \rightleftharpoons A^- + HRef},\qquad \mathrm{p}K_\mathrm{a}(\mathrm{HA}) = \mathrm{p}K_\mathrm{a}(\mathrm{HRef}) + \frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10}.$$
#
# H₃O⁺ no longer appears, and the term with 55.3 drops out because water does not react.
#
# ### Exercise: Relative to formic acid
#
# Build the exchange reaction from `relative_species`, with the equation
# `"HA + Ref- -> A- + HRef"`, and compute the p$K_\mathrm{a}$ of acetic acid with the formula.

# %%
relative_species = {
    "HA": soln_species["HA"],
    "A-": soln_species["A-"],
    "HRef": tl.thermochemistry(tl.reference.load("formic acid", LEVEL, solvent="water"), vib="grimme"),
    "Ref-": tl.thermochemistry(tl.reference.load("formate", LEVEL, solvent="water"), vib="grimme"),
}

# HINT: The reaction follows the line for `direct`, with the equation of the exchange and `relative_species`.
# HINT: The p$K_\mathrm{a}$ is 3.75 plus `exchange.dG` divided by `tl.decade()`.
exchange = tl.Reaction("HA + Ref- -> A- + HRef", relative_species)  # BLANK
pKa_relative = 3.75 + exchange.dG / tl.decade()  # BLANK

print(f"ΔG = {exchange.dG:.1f} kJ/mol, pKa = {pKa_relative:.2f}, measured 4.76")

# %% [markdown]
# From 22 units to 1.5, with the same model and the same acetic acid.

# %%
tl.budget.add("pKa, relative to formic acid: C-PCM instead of measured", (pKa_relative - 4.76) * tl.decade(), "acetic acid", part=6)

# %% [markdown]
# **Question.** Where did the error go?

# %% [markdown] answer
# It cancels. The continuum under-solvates formate by 38 kJ/mol and acetate by 43 kJ/mol:
# two carboxylates with similar charge distributions. In the exchange only the
# difference, 5 kJ/mol or 0.8 units, remains. The rest of the 1.5 units comes from the
# gas-phase energies and from the thermal contributions: the almost free methyl rotor of
# acetate has no counterpart in formate, and with the harmonic model instead of the
# quasi-RRHO model the p$K_\mathrm{a}$ is 5.87 instead of 6.22.

# %% [markdown]
# **Question.** Without any calculation you might have guessed: "similar to formic acid,
# about 3.75". Was the calculation better than this guess?

# %% [markdown] answer
# No. The guess is off by 1.0 unit, the calculation by 1.5. In the gas phase the exchange
# reaction has $\Delta_\mathrm{r}G = 14.1$ kJ/mol as well: the continuum sees no difference
# between the two anions. The relative route is safe because the two acids are similar, and for the same
# reason it has little left to predict. It becomes useful when the acids differ, as for
# chloroacetic acid (see Going further).

# %% [markdown]
# ## The suspect that survives
#
# The relative route avoids the error of the ions; it does not remove it. How large is
# the solvation free energy of an ion, and why is it so hard to get right?
#
# ### Exercise: A continuum model of your own
#
# GFN2-xTB contains the continuum model ALPB, a generalised Born model from the lecture.
# `tl.optimize(molecule, solvent="water")` optimises in the continuum,
# `tl.optimize(molecule)` in the gas phase; `.energy` is the electronic energy in Hartree.
# The difference of the two energies is the solvation free energy at equal concentration.
# Complete the function `solvation`; the last lines apply it to water and to the two ions
# that water forms, H₃O⁺ and OH⁻.

# %%
def solvation(smiles, name):
    """ΔG_solv in kJ/mol with GFN2-xTB and ALPB: energy in the continuum minus energy in the gas phase."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    in_water = tl.optimize(molecule, solvent="water")
    # HINT: The gas-phase optimisation follows the line for `in_water`, without the solvent.
    # HINT: Subtract `in_gas.energy` from `in_water.energy` and multiply the difference by `HARTREE_KJ_PER_MOL`; the subtraction needs parentheses.
    in_gas = tl.optimize(molecule)  # BLANK
    dG_solv = (in_water.energy - in_gas.energy) * HARTREE_KJ_PER_MOL  # BLANK
    return dG_solv


print(f"H2O:  {solvation('O', 'H2O'):6.1f} kJ/mol, measured  -26.4")
print(f"H3O+: {solvation('[OH3+]', 'H3O+'):6.1f} kJ/mol, measured -461.5")
print(f"OH-:  {solvation('[OH-]', 'OH-'):6.1f} kJ/mol, measured -438.1")

# %% [markdown]
# ALPB misses OH⁻ by 54 kJ/mol and H₃O⁺ by 36 kJ/mol: 12 and 8 % of the measured values,
# and still several powers of ten in $K$. Why is a small ion so hard? The simplest continuum
# model shows what matters.
#
# ### Exercise: The Born model (optional)
#
# The Born model of the lecture places a charge $ze$ in a spherical cavity of radius $a$
# inside a dielectric with relative permittivity $\varepsilon_r$:
#
# $$\Delta G_\text{Born} = -N\,\frac{z^2e^2}{8\pi\varepsilon_0 a}\left(1-\frac{1}{\varepsilon_r}\right).$$
#
# SciPy supplies the elementary charge `e` and the vacuum permittivity `epsilon_0`. Complete
# the function `born` for $z = 1$: the formula for one ion, in J, without the factor $N$.

# %%
from scipy.constants import e, epsilon_0


def born(radius, eps_r):
    """Born solvation free energy in kJ/mol of a singly charged ion; radius in Å."""
    a = radius * ANGSTROM  # m
    # HINT: Translate the formula symbol by symbol, without $N$: $e$ is `e`, $\varepsilon_0$ is `epsilon_0`, $\pi$ is `np.pi`, and the square is `**2`.
    # HINT: Two pairs of parentheses are needed: one around the denominator $8\pi\varepsilon_0 a$, one around $1 - 1/\varepsilon_r$. Do not forget the minus sign in front.
    dG_per_ion = -(e**2) / (8 * np.pi * epsilon_0 * a) * (1 - 1 / eps_r)  # BLANK
    return dG_per_ion * N_A / 1000


print(f"a = 1.5 Å, water (ε_r = 78.4): {born(1.5, 78.4):.0f} kJ/mol")
print(f"a = 1.5 Å, ε_r = 10:           {born(1.5, 10):.0f} kJ/mol")

# %% [markdown]
# **Question.** Why does the result change so little between $\varepsilon_r = 10$ and 78.4?

# %% [markdown] answer
# The factor $1 - 1/\varepsilon_r$ is 0.90 for $\varepsilon_r = 10$ and 0.99 for water. Any
# polar solvent screens the charge almost completely. What decides is the radius.

# %% [markdown]
# **Find the radius:** move the slider until the Born model gives the measured solvation
# free energy of OH⁻, −438 kJ/mol. You do not need to understand the code of this cell.

# %%
@viz.sliders(radius=(1.0, 2.5, 0.01))
def born_radius(radius=2.0):
    radii = np.linspace(1.0, 2.5, 200)
    fig, ax = plt.subplots(figsize=(6.0, 3.6), layout="constrained")
    ax.plot(radii, born(radii, 78.4), color="0.2")
    ax.plot(radius, born(radius, 78.4), "o", color="C3")
    ax.axhline(-438.1, color="C0", ls="--", lw=0.9, label="OH⁻, measured")
    ax.axhline(-461.5, color="C1", ls="--", lw=0.9, label="H₃O⁺, measured")
    ax.set_xlim(1.0, 2.5)
    ax.set_ylim(-700, -250)
    ax.set_xlabel("a / Å")
    ax.set_ylabel(r"$\Delta G_\mathrm{Born}$ / kJ mol$^{-1}$")
    ax.legend(frameon=False)
    ax.set_title(f"a = {radius:.2f} Å: ΔG_Born = {born(radius, 78.4):.0f} kJ/mol")

# %% [markdown]
# **Question.** OH⁻ needs $a = 1.57$ Å. Is that a sensible radius? In crystals, OH⁻ behaves
# as a sphere of radius 1.32 Å; the van der Waals radius of an oxygen atom is 1.52 Å.

# %% [markdown] answer
# As a size, yes: it is about the size of the oxygen atom that carries the charge. But it
# is a fitted number. With the crystal radius, 1.32 Å, the Born model gives −520 kJ/mol,
# 82 kJ/mol too much. The radius absorbs everything that the model leaves out, above all
# the strong hydrogen bonds of the first solvation shell. An error of 0.2 Å in the radius
# costs about 50 kJ/mol.

# %%
tl.budget.plot();

# %% [markdown]
# ## What to take away
#
# - $G$ in solution = gas-phase $G$ + change of reference state (7.96 kJ/mol per species, cancels when the number of species stays the same) + solvation free energy.
# - Splitting a result into the steps of the cycle shows where an error sits.
# - Continuum models solvate neutral molecules within a few kJ/mol. For small ions they miss by 30 to 90 kJ/mol, and a reaction that creates ions inherits the error in full.
# - A reference acid of the same kind lets the error of the ions cancel. A calculated p$K_\mathrm{a}$ is a statement about error cancellation as much as about the molecule.
#
# **To discuss.** The error of the ions sits in the first solvation shell. What would a
# calculation have to contain so that the direct route works? Part 7 tries one answer.

# %% [markdown]
# ## Going further (open)
#
# - **The fast method.** Repeat the relative p$K_\mathrm{a}$ with GFN2-xTB and ALPB alone (`tl.optfreq(molecule, solvent="water")`, then `tl.to_minimum(result, solvent="water")` and `vib="grimme"`), for acetic acid and for chloroacetic acid (`OC(=O)CCl`, measured 2.87). Is the trend right? Read the warnings for acetate.
# - **The choice of reference.** Predict the p$K_\mathrm{a}$ of chloroacetic acid relative to formic acid and relative to acetic acid (4.76). Which reference is better, and can you say why before computing? Then try phenol (`Oc1ccccc1`, measured 9.99).
# - **Autoprotolysis.** Compute p$K_\mathrm{w}$ from the C-PCM data in `soln_species` and the hydroxide in water (`tl.reference.load("hydroxide", LEVEL, solvent="water")`). Which errors add up here, and which cancel?
# - **A tautomer equilibrium.** 2-Hydroxypyridine (`Oc1ccccn1`) and 2-pyridone (`O=c1cccc[nH]1`) are nearly equal in energy in the gas phase; in water the pyridone dominates by about three orders of magnitude. Reproduce the trend with GFN2-xTB and ALPB.

# %% [markdown] answer: Notes on these questions
# Fast method: relative to formic acid, 10.37 for acetic acid and 3.49 for chloroacetic
# acid: the order is right, the values scatter. With GFN2-xTB the methyl group of acetate
# turns with a barrier of 0.03 kJ/mol, `tl.to_minimum` finds no minimum, and the
# electronic energy, the solvation and the thermal part each contribute more than one
# p$K$ unit. Reference: with the fast method, chloroacetic acid comes out at −2.12
# relative to acetic acid, because the large error of acetate enters with the reference;
# test a reference first by computing its own p$K_\mathrm{a}$ against a second one.
# Autoprotolysis: $\Delta_\mathrm{r}G = 276$ kJ/mol, p$K_\mathrm{w} = 44.9$ instead of 14.0
# ($K_\mathrm{w} = K \times 55.3^2$); both ions are under-solvated by about 90 kJ/mol, and the
# errors add. Tautomers: the pyridone has the much larger dipole moment.
