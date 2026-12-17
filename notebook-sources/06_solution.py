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
# - repair a predicted p$K_\mathrm{a}$, and say why the repair works,
# - compute solvation free energies with a continuum model and judge their size.
#
# The thermodynamic cycle of the lecture gives $G$ of every species X in solution at
# 1 mol/L:
#
# $$G_\text{soln}(\mathrm{X}) = \underbrace{G_\text{gas}(\mathrm{X})}_{\text{1 bar, Parts 1–5}} \;+\; \underbrace{N k_\mathrm{B}T\ln\frac{c^\circ k_\mathrm{B}T}{p^\circ}}_{\text{1 bar}\,\to\,1\ \mathrm{mol/L}} \;+\; \underbrace{\Delta G_\text{solv}(\mathrm{X})}_{\text{gas}\,\to\,\text{solution, same concentration}}$$
#
# The first cell loads NumPy, matplotlib, ThermoLab with its picture module `viz`, and a constant.

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import HARTREE_KJ_PER_MOL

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
# (B3LYP-D4/def2-TZVPD) in the continuum model C-PCM. A continuum model replaces the water
# molecules by a dielectric medium around a cavity shaped like the molecule: the charges of the
# molecule polarise the medium, and the polarised medium acts back on the electrons. The D in
# def2-TZVPD adds diffuse basis functions, which extend far from the nuclei; anions need them,
# because their extra electron is loosely bound.
#
# `solvent="water"` loads these results; geometry, wavenumbers and energy were all obtained
# in the continuum. Acetate turns its methyl group almost freely (lowest mode 14 cm⁻¹), so
# the two acids are evaluated with the quasi-RRHO model of Part 3.

# %%
LEVEL = "b3lyp-d4/def2-tzvpd"
soln_species = {
    "HA": tl.thermochemistry(tl.reference.load("acetic acid", LEVEL, solvent="water"), vib="grimme"),
    "A-": tl.thermochemistry(tl.reference.load("acetate", LEVEL, solvent="water"), vib="grimme"),
    "H2O": tl.thermochemistry(tl.reference.load("water", LEVEL, solvent="water")),
    "H3O+": tl.thermochemistry(tl.reference.load("hydronium", LEVEL, solvent="water")),
}
viz.view(soln_species)

# %% [markdown] answer: Under the hood: DFT in a continuum
# In PySCF the continuum adds `.PCM()` and two settings to the DFT calculation of Part 2. For
# hydroxide, an anion with two atoms (about two seconds):
#
# ```python
# from pyscf import dft, gto
#
# # elements and coordinates in Å, the charge, and the basis set
# hydroxide = gto.M(atom="O 0 0 0; H 0 0 0.97", charge=-1, basis="def2-tzvpd")
#
# calculation = dft.RKS(hydroxide).density_fit().PCM()  # DFT inside a continuum
# calculation.with_solvent.method = "C-PCM"
# calculation.with_solvent.eps = 78.3553                # relative permittivity of water
# calculation.xc = "b3lyp"
# calculation.disp = "d4"
# energy = calculation.kernel()                         # electronic energy in water, in Hartree
# ```
#
# Optimisation and frequencies follow as in Part 2, with the continuum switched on throughout.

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
tl.budget.add("pKa, direct route: C-PCM instead of measured", (pKa_direct - 4.76) * tl.decade(), "acetic acid")
tl.budget.plot(pKa=True);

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
# Two suspects remain: the solvation of the neutral molecules and that of the ions. One test
# covers both: compare the calculated solvation free energy of each species with the measured
# value. The calculated one is the difference between the two calculations,
# $\Delta G_\text{solv} = G_\text{soln} - G_\text{gas}$ (third step of the cycle). Measured:
#
# | Species | HA | H₂O | A⁻ | H₃O⁺ |
# |---|---|---|---|---|
# | $\Delta G_\text{solv}$ / kJ/mol | −28.0 | −26.4 | −324.7 | −461.5 |
#
# The values of the neutral molecules are measured directly. Those of single ions are less certain:
# an experiment always handles cations and anions together, and an assumption about the proton
# divides the result between them. The sum of a cation and an
# anion, which counts here, does not depend on this assumption.
#
# 1. Complete the function `solvation_error`: calculated minus measured solvation free energy of one species. `soln_species["HA"]` is the entry HA of the dictionary; the cell then applies the function to all four species.
# 2. Add up the four errors with the coefficients of the reaction and convert the sum into p$K$ units.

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
# The next cell draws the calculated against the measured solvation free energies. Points on the
# diagonal are right. You do not need to understand the code.

# %%
measured = {"HA": -28.0, "H2O": -26.4, "A-": -324.7, "H3O+": -461.5}
errors = {"HA": error_HA, "H2O": error_H2O, "A-": error_A, "H3O+": error_H3O}
fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
ax.plot([-500, 0], [-500, 0], color="0.6", lw=0.8)
offsets = {"HA": (-28, 4), "H2O": (6, -14), "A-": (6, -12), "H3O+": (6, -12)}  # label positions
for name, value in measured.items():
    ax.plot(value, value + errors[name], "o", color="#4477AA")
    ax.annotate(name, (value, value + errors[name]), xytext=offsets[name], textcoords="offset points")
ax.set_xlim(-500, 0)
ax.set_ylim(-500, 0)
ax.set_aspect("equal")
ax.set_xlabel(r"measured $\Delta G_\mathrm{solv}$ / kJ mol$^{-1}$")
ax.set_ylabel(r"C-PCM $\Delta G_\mathrm{solv}$ / kJ mol$^{-1}$");

# %% [markdown]
# **Question.** Which suspect is guilty?

# %% [markdown] answer
# The solvation of the ions. The continuum solvates water and acetic acid within 1.3 kJ/mol.
# For acetate its solvation free energy is 43 kJ/mol less negative than measured, for H₃O⁺
# 93 kJ/mol: the ions are *under-solvated*. Together they shift the p$K_\mathrm{a}$ up by
# 24 units; the gas phase shifts it down by 1.3. This accounts for the error of 22 units. The error of H₃O⁺ is the larger one.

# %% [markdown]
# ## Set the size of the ions
#
# How can a model be so wrong for an ion? Try it with the simplest continuum model of the lecture.
# The Born model puts the charge $ze$ of the ion at the centre of a sphere with radius $a$:
#
# $$\Delta G_\text{Born} = -N\,\frac{z^2e^2}{8\pi\varepsilon_0 a}\left(1-\frac{1}{\varepsilon_r}\right).$$
#
# The sliders set the radii of acetate and of H₃O⁺. The Born model gives the solvation free energies of
# the two ions; everything else in the cycle is measured. The marker shows the resulting
# p$K_\mathrm{a}$ of acetic acid.
#
# **Your task.** Find radii that give 4.76, within 0.5. Then find a second pair, with a clearly
# different radius of H₃O⁺ (by at least 0.1 Å).

# %%
game = tl.cavity.IonSizeGame(soln_species["A-"], soln_species["H3O+"])
game.play()

# %% [markdown]
# **Your score.** The next cell draws your pairs on a map of all radii. In the green band the
# p$K_\mathrm{a}$ is right. The star marks the two radii that reproduce the measured solvation free
# energies.

# %%
game.score()

# %% [markdown]
# **Question.** By how many units does the p$K_\mathrm{a}$ change when the radius of H₃O⁺ changes by
# 0.1 Å? And does a correct p$K_\mathrm{a}$ show that your radii are right?

# %% [markdown] answer
# Near 1.5 Å by about 5 units: vinegar would become a weaker acid than the ammonium ion. For an error
# below one unit you would have to know the radius within 0.02 Å, but an ion has no sharp surface.
#
# No. Every pair in the green band gives the right p$K_\mathrm{a}$. If one ion is solvated too weakly
# and the other too strongly, the two errors cancel in the sum. A single correct number does not
# test a model; compare the solvation free energies of your pairs with the measured ones.
#
# C-PCM uses a cavity shaped like the molecule, not a sphere, but it too has to choose atomic radii.

# %% [markdown]
# ## The repair: a reference acid
#
# You cannot know the size of an ion well enough. The way out is a reaction in which it hardly matters.
# Let acetic acid give its proton to the anion of a similar acid,
# formic acid ($\mathrm{p}K_\mathrm{a} = 3.75$), instead of to water:
#
# $$\mathrm{HA + Ref^- \rightleftharpoons A^- + HRef},\qquad \mathrm{p}K_\mathrm{a}(\mathrm{HA}) = \mathrm{p}K_\mathrm{a}(\mathrm{HRef}) + \frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T\ln 10}.$$
#
# H₃O⁺ no longer appears, and the term with 55.3 drops out because water does not react.
# Formate and acetate differ by the methyl group only; both carry the charge on the COO⁻
# group. Compare them in the menu:

# %%
viz.view({
    "acetate": soln_species["A-"],
    "formate": tl.reference.load("formate", LEVEL, solvent="water"),
})

# %% [markdown]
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
tl.budget.add("pKa, relative to formic acid: C-PCM instead of measured", (pKa_relative - 4.76) * tl.decade(), "acetic acid")
tl.budget.plot(pKa=True);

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
# Does a second continuum model do better for small ions? GFN2-xTB contains the continuum
# model ALPB, a generalised Born model from the lecture. The function `solvation` computes
# the solvation free energy at equal concentration as the difference of two optimised
# energies, in the continuum and in the gas phase. `tl.optimize(molecule, solvent="water")`
# optimises in the continuum, `tl.optimize(molecule)` in the gas phase; `.energy` is the
# electronic energy in Hartree.
#
# 1. Complete the gas-phase optimisation `in_gas`.
# 2. Complete `dG_solv`: the difference of the two energies, converted into kJ/mol.
#
# The last lines apply the function to water and to the two ions that water forms, H₃O⁺ and OH⁻.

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

# %% [markdown] answer: Under the hood: xtb in a continuum
# For H₃O⁺, the two optimisations in a terminal are
#
# ```
# xtb h3o.xyz --opt tight --gfn 2 --chrg 1 --alpb water
# xtb h3o.xyz --opt tight --gfn 2 --chrg 1
# ```
#
# `--chrg 1` sets the charge of the molecule, and `--alpb water` surrounds it with the continuum
# of water. The difference of the two final energies, $-5.2502 - (-5.0882)$ Hartree, is the
# −425 kJ/mol printed above.

# %% [markdown]
# For H₃O⁺ ALPB is better than C-PCM: 36 instead of 93 kJ/mol too weak. OH⁻ is 54 kJ/mol too weak.
# For water ALPB is worse: 12 kJ/mol too strong, where C-PCM was right within 0.3. Every one of these
# errors is at least twice the 5.7 kJ/mol that change $K$ by a factor of 10, except that of C-PCM for
# water. The two sliders showed why small ions are so hard: every tenth of an Ångström counts.
#
# ### Twice the charge
#
# Your function gives −299 kJ/mol for hydrogencarbonate, HCO₃⁻. Carbonate, CO₃²⁻, has nearly the same
# size but twice the charge. **Estimate its solvation free energy** with ALPB. The Born equation
# helps.

# %%
my_estimate = None  # kJ/mol, with its sign
tl.estimate("solvation free energy of carbonate", my_estimate, solvation("[O-]C(=O)[O-]", "carbonate"), "kJ/mol")

# %% [markdown] answer: How to estimate it
# In the Born equation the solvation free energy grows with the square of the charge: twice the charge
# gives four times the energy, $4 \times (-299) \approx -1200$ kJ/mol. ALPB gives −1102 kJ/mol. An
# error of a few percent in this number would already be tens of kJ/mol: multiply charged ions are
# the hardest case for a continuum.

# %% [markdown]
# ## What to take away
#
# - $G$ in solution = gas-phase $G$ + change of reference state (7.96 kJ/mol per species, cancels when the number of species stays the same) + solvation free energy.
# - Splitting a result into the steps of the cycle shows where an error sits.
# - For neutral molecules the solvation free energies of continuum models are right within about 10 kJ/mol. For small ions they miss by 30 to 90 kJ/mol, and a reaction that creates ions inherits the error in full.
# - A reference acid of the same kind lets the error of the ions cancel. A calculated p$K_\mathrm{a}$ is a statement about error cancellation as much as about the molecule.
#
# **To discuss.** The error of the ions sits in the first solvation shell. What would a
# calculation have to contain so that the direct route works? Part 7 tries one answer.

# %% [markdown]
# ## Going further (open)
#
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### The fast method
#
# Repeat the p$K_\mathrm{a}$ relative to formic acid with GFN2-xTB and ALPB alone, for acetic acid and
# for chloroacetic acid (`OC(=O)CCl`, measured 2.87). Is the order right? Which part of the
# calculation causes the difference to the DFT result?

# %% [markdown] answer: Notes: The fast method
# **Start.** One function for the free energy of a species in the continuum:
#
# ```python
# def G_alpb(smiles):
#     result = tl.optfreq(tl.Molecule.from_smiles(smiles), solvent="water")
#     result = tl.to_minimum(result, solvent="water")  # only acts if a mode is imaginary
#     return tl.thermochemistry(result, vib="grimme")
# ```
#
# The species then go into `tl.Reaction("HA + Ref- -> A- + HRef", ...)` as before, with formic acid
# `OC=O` and formate `[O-]C=O`.
#
# **Result.** Acetic acid about 10 (measured 4.76), chloroacetic acid 3.5 (measured 2.87). Your value
# for acetic acid can differ by 0.4 units: the methyl group of acetate turns almost freely, and
# depending on tiny differences in the structure its torsion comes out as a soft mode or as an
# imaginary one, which `tl.thermochemistry` leaves out with a warning (Part 8). The exchange
# reaction of acetic acid has $\Delta_\mathrm{r}G \approx 36$ kJ/mol, against 14.1 kJ/mol with DFT and
# C-PCM. The 22 kJ/mol come from three parts, each obtained by repeating the calculation in the gas
# phase (without `solvent=`):
#
# | | GFN2-xTB/ALPB | B3LYP-D4/C-PCM |
# |---|---|---|
# | electronic energy in the gas phase | 23.8 | 17.3 |
# | solvation | 9.8 | −0.4 |
# | thermal part | 2 to 4 | −2.9 |
#
# **Explanation.** The order is right, the values are not. Errors of 5 to 10 kJ/mol in each part,
# about one p$K$ unit each, add up here. ALPB distinguishes acetate from formate by 5.7 kJ/mol in
# the solvation free energy, where C-PCM sees no difference.

# %% [markdown]
# ### The choice of reference
#
# With the fast method, predict the p$K_\mathrm{a}$ of chloroacetic acid relative to formic acid and
# relative to acetic acid (4.76). Which reference is better? Then try phenol (`Oc1ccccc1`, measured
# 9.99).

# %% [markdown] answer: Notes: The choice of reference
# **Start.** The function `G_alpb` of the previous notes; for the reference acetic acid the
# equation stays the same, with acetic acid as `HRef`, acetate as `Ref-`, and 4.76 in place of 3.75.
#
# **Result.** p$K_\mathrm{a}$ with GFN2-xTB and ALPB:
#
# | Acid | measured | relative to formic acid | relative to acetic acid |
# |---|---|---|---|
# | chloroacetic acid | 2.87 | 3.5 | about −2 |
# | phenol | 9.99 | 21.6 | about 16 |
#
# **Explanation.** Acetic acid looks like the better reference for chloroacetic acid, and it is the
# worse one. A reference brings its own error: formic acid relative to acetic acid comes out at
# about −2 instead of 3.75, the error of more than 5 units of the previous notes. Test a reference first by
# computing its own p$K_\mathrm{a}$ against a second one. Phenol fails with both, because the
# charge of phenolate spreads over the ring, while a carboxylate holds it on two oxygen atoms: the
# errors of anions of different kinds do not cancel.

# %% [markdown]
# ### Autoprotolysis
#
# Compute p$K_\mathrm{w}$ from the C-PCM data in `soln_species` and the hydroxide in water
# (`tl.reference.load("hydroxide", LEVEL, solvent="water")`); measured 14.0. Which errors add up
# here, and which cancel?

# %% [markdown] answer: Notes: Autoprotolysis
# **Start.** `tl.Reaction("2 H2O -> H3O+ + OH-", ...)` with the three species. Both ions are
# products, and water is the solvent of both: $K_\mathrm{w} = K\times 55.3^2$, so
# `autoprotolysis.dG / tl.decade() - 2 * np.log10(55.3)`.
#
# **Result.** $\Delta_\mathrm{r}G = 276.0$ kJ/mol and p$K_\mathrm{w} = 44.9$ instead of 14.0. The
# solvation free energy of OH⁻ comes out at −348.4 kJ/mol (measured −438.1), that of H₃O⁺ at
# −368.8 kJ/mol (measured −461.5).
#
# **Explanation.** Both ions are under-solvated by about 90 kJ/mol, and both are products: their
# errors add up to 182 kJ/mol, 32 units. The changes of reference state cancel, as in the direct
# route, and the solvation of water is right within 0.3 kJ/mol. The rest, about −1 unit, comes from
# the gas phase.

# %% [markdown]
# ### The Born model
#
# How does the Born energy of a singly charged ion depend on the relative permittivity
# $\varepsilon_r$ and on the radius $a$? Which radius gives
# the measured $-438$ kJ/mol of OH⁻, and is it sensible? In crystals, OH⁻ behaves as a sphere of radius
# 1.32 Å; the van der Waals radius of an oxygen atom is 1.52 Å.

# %% [markdown] answer: Notes: The Born model
# **Start.** `tl.cavity.born(1.5, eps_r=10)` is the Born energy in kJ/mol for a radius of 1.5 Å and
# $\varepsilon_r = 10$.
#
# **Result** in kJ/mol:
#
# | $a$ / Å | $\varepsilon_r$ | $\Delta G_\text{Born}$ |
# |---|---|---|
# | 1.50 | 10 | −417 |
# | 1.50 | 78.4 | −457 |
# | 1.32 | 78.4 | −520 |
# | 1.57 | 78.4 | −437 |
# | 1.77 | 78.4 | −388 |
#
# **Explanation.** From $\varepsilon_r = 10$ to 78.4 the permittivity grows eightfold, the result by
# only 10 %, because the factor $1 - 1/\varepsilon_r$ is already 0.90 at 10: any polar solvent screens
# the charge almost completely. The radius decides. OH⁻ needs 1.57 Å, about the size of the oxygen atom
# that carries the charge, but this is a fitted number: with the crystal radius the result is
# 81 kJ/mol too negative. The radius absorbs everything that the model leaves out, above all the strong
# hydrogen bonds of the first solvation shell, and an error of 0.2 Å costs 50 to 65 kJ/mol.

# %% [markdown]
# ### A tautomer equilibrium
#
# 2-Hydroxypyridine (`Oc1ccccn1`) and 2-pyridone (`O=c1cccc[nH]1`) are nearly equal in free energy in
# the gas phase; in water the pyridone dominates by about three orders of magnitude. Reproduce the
# trend with GFN2-xTB and ALPB.

# %% [markdown] answer: Notes: A tautomer equilibrium
# **Start.** `tl.Reaction("OH -> NH", ...)`, with the two tautomers once in the gas phase and once
# with `solvent="water"`, as in the function `G_alpb` of the first notes.
#
# **Result.** $\Delta_\mathrm{r}G = 4.6$ kJ/mol in the gas phase ($K = 0.15$) and $-1.0$ kJ/mol in
# water ($K = 1.5$).
#
# **Explanation.** The continuum shifts the equilibrium towards the pyridone by 5.6 kJ/mol, the right
# direction. Three orders of magnitude need about $-17$ kJ/mol. The pyridone has the larger dipole
# moment, which the continuum rewards, and it forms hydrogen bonds with water through its N–H and
# C=O groups; these the continuum describes only on average.
