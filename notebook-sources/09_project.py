# %% [markdown]
# # Part 9: Your own project (optional)
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# This part is for afterwards, when you want to answer a chemical question of your own.
# It is a template that runs as it stands, for an example question; replace the example
# by yours. It follows the working method of the workshop:
#
# 1. **Try** the simplest calculation that answers the question.
# 2. **Compare** with a measured or otherwise known value, if there is one: how far off is it, in kJ/mol and as a factor in $K$?
# 3. **Suspects:** list the assumptions that could cause the difference, and test each one with a short calculation.
# 4. **Repair** what you can, compute again, and report the result with what remains uncertain.
#
# The first cell loads ThermoLab with its picture module `viz`.

# %%
import thermolab as tl
from thermolab import viz

# %% [markdown]
# ## The example question
#
# *Acetic acid vapour at 1 bar: up to which temperature do dimers dominate?*
#
# $$\mathrm{2\,CH_3COOH \rightleftharpoons (CH_3COOH)_2}$$
#
# Measured values scatter: $\Delta_\mathrm{r}H$ between $-63$ and $-75$ kJ/mol,
# $\Delta_\mathrm{r}S$ between $-155$ and $-176$ J/(mol K). Both ends of the range give
# $K = 1$ at 405 to 425 K.
#
# ## Step 1: Try
#
# Monomer from the conformer search (Part 5), dimer by docking (Part 3).
# `tl.to_minimum` steps off a saddle point along its imaginary mode and optimises again
# (Part 8); for a minimum it returns the result unchanged.

# %%
acid = tl.Molecule.from_smiles("CC(=O)O", name="acetic acid")
monomer = tl.optfreq(tl.conformers(acid).lowest)
dimer = tl.to_minimum(tl.optfreq(tl.dock(monomer, monomer, number=32)))
print(f"lowest wavenumber of the dimer: {dimer.frequencies[0]:.0f} cm⁻¹")
viz.view(dimer)

# %% [markdown]
# The function `dimerisation` builds the reaction for one choice of the model. Its
# options have defaults: `dimerisation()` is the reference, `dimerisation(vib="harmonic")`
# changes one assumption and keeps the others. `energies` replaces the electronic energies
# of monomer and dimer (in Hartree).

# %%
def dimerisation(T=298.15, vib="grimme", energies=None):
    """The reaction 2 M -> D for one choice of the model."""
    if energies is None:
        energies = [monomer.energy, dimer.energy]
    monomer_thermo = tl.thermochemistry(monomer, T=T, vib=vib, energy=energies[0])
    dimer_thermo = tl.thermochemistry(dimer, T=T, vib=vib, energy=energies[1])
    return tl.Reaction("2 M -> D", {"M": monomer_thermo, "D": dimer_thermo})


reference = dimerisation()
print(f"ΔH = {reference.dH:.1f} kJ/mol, ΔS = {reference.dS:.1f} J/(mol K), ΔG = {reference.dG:.1f} kJ/mol")

# %% [markdown]
# ## Step 2: Compare

# %%
print(f"ΔH: calculated {reference.dH:.1f}, measured -63 to -75 kJ/mol")
print(f"ΔS: calculated {reference.dS:.1f}, measured -155 to -176 J/(mol K)")

# %% [markdown]
# In the example both values lie within the range of the measurements. That is no proof: an
# error of the calculation smaller than the scatter of the measurements cannot be seen. The next
# step therefore tests the assumptions one by one.

# %% [markdown]
# ## Step 3: Suspects
#
# Vary one assumption at a time and record each effect in the error budget, written as
# "X instead of Y" with the effect $G(X) - G(Y)$. Here: the vibrational model of the six
# intermolecular modes of the dimer (Part 3), and the electronic energy (Part 2). The density
# functional single points take a few minutes; set `RUN_DFT = True` to run them.

# %%
harmonic = dimerisation(vib="harmonic")
truhlar = dimerisation(vib="truhlar")
print(f"harmonic instead of Grimme: ΔG changes by {harmonic.dG - reference.dG:+.1f} kJ/mol")
print(f"Truhlar instead of Grimme:  ΔG changes by {truhlar.dG - reference.dG:+.1f} kJ/mol")
tl.budget.add("dimer soft modes: harmonic instead of Grimme", harmonic.dG - reference.dG)
tl.budget.add("dimer soft modes: Truhlar instead of Grimme", truhlar.dG - reference.dG)

RUN_DFT = False
if RUN_DFT:
    method = "b3lyp-d4/def2-tzvp"
    dft_energies = [
        tl.singlepoint(monomer, engine="pyscf", method=method).energy,
        tl.singlepoint(dimer, engine="pyscf", method=method).energy,
    ]
    dft = dimerisation(energies=dft_energies)
    print(f"B3LYP-D4 energies: ΔH = {dft.dH:.1f} kJ/mol, ΔG = {dft.dG:.1f} kJ/mol")
    tl.budget.add("dimer binding energy: GFN2-xTB instead of B3LYP-D4", reference.dG - dft.dG)
tl.budget.plot(title="acetic acid dimer");

# %% [markdown]
# ## Step 4: Repair and answer
#
# Use the best model you have (with `RUN_DFT = True`, pass `energies=dft_energies`). Then
# answer the question: change `T_try` until $\Delta_\mathrm{r}G = 0$.

# %%
T_try = 400.0  # K: change this value and run the cell again
print(f"T = {T_try:.0f} K: ΔG = {dimerisation(T=T_try).dG:.2f} kJ/mol")

# %% [markdown]
# Finish with the error budget of Step 3. The answer is a number with its uncertainty: the
# temperature, how far it moves when each suspect is varied, and which assumption dominates.

# %% [markdown]
# ## Ideas for your own question
#
# | Topic | Question | Parts |
# |---|---|---|
# | Tautomers | 2-hydroxypyridine or 2-pyridone: which dominates in the gas phase, which in water? | 2, 6 |
# | Conformers | Which conformers of glycine are populated at 298 K and at 500 K? | 5 |
# | Hydrogen bonds | Are the dimers of formic, acetic and benzoic acid equally stable? | 3 |
# | Isomers | The four butenes at 300 and 700 K | 2, 4, 5 |
# | Rotors | How much entropy do the methyl groups of acetone, dimethyl ether and propane carry? | 4 |
# | Acidity | p$K_\mathrm{a}$ of substituted acetic acids relative to acetic acid | 6 |
# | Isotopes | $K$ of $\mathrm{H_2O + D_2 \rightleftharpoons D_2O + H_2}$ and its temperature dependence | 1, 2 |
#
# Before you report a result, run the checks at the end of Part 8.
