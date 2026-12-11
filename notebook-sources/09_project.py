# %% [markdown]
# # Part 9 · Your own project (optional)
#
# This part is for afterwards: when you want to answer a chemical question of
# your own with a free energy calculation. It is a template that runs as it
# stands, for an example question, and every step is a call you already know.
# Replace the example by your question.
#
# The aim is a number you can defend: which assumptions went in, and what is each
# of them worth?
#
# ## The workflow
#
# 1. **Question.** Write down the reaction and the quantity you want ($\Delta_\mathrm{r}G$, $K$, a population, a p$K_\mathrm{a}$).
# 2. **Structures.** All species, all relevant conformers (Part 5).
# 3. **Frequencies.** Check for imaginary modes; look at the soft ones (Part 3).
# 4. **Thermochemistry.** State the model: $T$, $p$, symmetry numbers, vibrational model.
# 5. **Energies.** Improve the electronic energy if the question needs it (Part 2).
# 6. **Solution.** Add solvation and the reference state if the chemistry happens in solution (Part 6).
# 7. **Error budget.** Vary each assumption and record the effect.
# 8. **Answer.** A number with its uncertainty, and the assumption that dominates it.

# %%
import warnings

import numpy as np
import pandas as pd

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, N_A, R

warnings.simplefilter("ignore", tl.ThermoWarning)
T0 = 298.15

# %% [markdown]
# ## Example question
#
# *Does acetic acid exist as monomers or as dimers in the gas phase at room
# temperature and 1 bar, and at which temperature do the dimers fall apart?*
#
# $$\mathrm{2\,CH_3COOH \rightleftharpoons (CH_3COOH)_2}$$
#
# Measured: $\Delta_\mathrm{r}H \approx -63$ kJ/mol, $\Delta_\mathrm{r}S \approx -150$ J/(mol K).
#
# ### 1–2 · Structures

# %%
monomer_search = tl.conformers(tl.Molecule.from_smiles("CC(=O)O", name="acetic acid"))
monomer_search.table().round(2)

# %%
monomer = tl.optfreq(monomer_search.lowest)
dimer = tl.optfreq(tl.dock(monomer, monomer, number=32))
print(dimer, dimer.molecule.point_group())
viz.view(dimer)

# %% [markdown]
# ### 3 · Frequencies

# %%
def report(label, result):
    nu = result.frequencies
    print(f"{label}: {int((nu < 0).sum())} imaginary, {int(((nu > 0) & (nu < 100)).sum())} below 100 cm⁻¹, lowest: {np.round(nu[:6])}")


report("monomer", monomer)
report("dimer", dimer)

# %% [markdown]
# An imaginary mode means a saddle point (Part 3): here the methyl groups sit on
# top of their torsion barrier. `to_minimum` steps along the imaginary mode and
# optimises again until none is left.

# %%
dimer = tl.to_minimum(dimer)
report("dimer", dimer)
print("point group:", dimer.molecule.point_group(), " σ =", dimer.molecule.symmetry_number)

# %% [markdown]
# ### 4 · Thermochemistry

# %%
def dimerisation(T=T0, p=1.0e5, vib="grimme", energies=None, **options):
    """2 M -> D with the stated model; ``energies`` may replace the electronic energies (Hartree)."""
    energies = energies or {}
    species = {
        "M": tl.thermochemistry(monomer, T=T, p=p, vib=vib, energy=energies.get("M"), **options),
        "D": tl.thermochemistry(dimer, T=T, p=p, vib=vib, energy=energies.get("D"), **options),
    }
    return tl.Reaction("2 M -> D", species)


base = dimerisation()
print(base)
base.table().round(1)

# %% [markdown]
# ### 5 · Energies
#
# The binding energy decides the result, and it comes from the fast method.
# A better electronic energy at the same geometries takes a few minutes with
# density functional theory (set `RUN_DFT = True`). For a better method on a larger
# computer, `dimer.molecule.to_xyz()` gives the geometry in the format every
# quantum chemistry program accepts.

# %%
RUN_DFT = False
energies = None
if RUN_DFT:
    method = "b3lyp-d4/def2-tzvp"
    energies = {
        "M": tl.singlepoint(monomer, engine="pyscf", method=method).energy,
        "D": tl.singlepoint(dimer, engine="pyscf", method=method).energy,
    }
    print(dimerisation(energies=energies))

# %% [markdown]
# ### 7 · Error budget
#
# Vary one assumption at a time.

# %%
variants = {
    "reference (Grimme, 100 cm⁻¹)": dimerisation(energies=energies),
    "harmonic": dimerisation(vib="harmonic", energies=energies),
    "Truhlar": dimerisation(vib="truhlar", energies=energies),
    "Grimme, 50 cm⁻¹": dimerisation(cutoff=50.0, energies=energies),
    "soft modes × 0.7": None,
    "σ(dimer) = 1": None,
}

# soft modes of the dimer scaled
nu = dimer.frequencies.copy()
nu[(nu > 0) & (nu < 100)] *= 0.7
species = {
    "M": tl.thermochemistry(monomer, vib="grimme"),
    "D": tl.thermochemistry(dimer, frequencies=nu, vib="grimme"),
}
variants["soft modes × 0.7"] = tl.Reaction("2 M -> D", species)
species = {"M": tl.thermochemistry(monomer, vib="grimme"), "D": tl.thermochemistry(dimer, vib="grimme", sigma=1)}
variants["σ(dimer) = 1"] = tl.Reaction("2 M -> D", species)

budget = pd.DataFrame(
    {name: {"ΔG / kJ/mol": r.dG, "change": r.dG - base.dG, "K": r.K} for name, r in variants.items()}
).T
budget.round(2)

# %% [markdown]
# Add what the variation cannot show: the error of the electronic energy. From
# Part 2 and the comparison with the measured $\Delta_\mathrm{r}H$:

# %%
print(f"ΔH calculated: {base.dH:.1f} kJ/mol, measured about -63 kJ/mol: error {base.dH + 63:.1f} kJ/mol")

# %% [markdown]
# ### 8 · Answer

# %%
temperatures = np.arange(250, 601, 25)
dG = np.array([dimerisation(T=T, energies=energies).dG for T in temperatures])
T_half = np.interp(0.0, dG, temperatures)
print(f"ΔG(298 K) = {base.dG:.1f} kJ/mol, K = {base.K:.2g} (reference pressure 1 bar)")
print(f"ΔG changes sign near {T_half:.0f} K")

# %% [markdown]
# For the example: at 298 K and 1 bar the dimer dominates; the equilibrium turns
# over near 400 K (the measured $\Delta_\mathrm{r}H$ and $\Delta_\mathrm{r}S$ give about 420 K). The uncertainty is set by the binding energy
# (several kJ/mol with the fast method) and the treatment of the six intermolecular
# modes (a few kJ/mol), which together move the turnover temperature by tens of
# kelvin.
#
# ## Ideas for your own question
#
# | Topic | Question | Parts needed |
# |---|---|---|
# | Tautomers | 2-hydroxypyridine or 2-pyridone: which dominates in the gas phase, which in water? | 2, 6 |
# | Conformers | Which conformers of 1,2-ethanediol or of glycine are populated at 298 K and at 500 K? | 5 |
# | Hydrogen bonding | Are the dimers of formic, acetic and benzoic acid equally stable? Why not? | 3 |
# | Isomerisation | Equilibrium between the butenes (1-butene, (Z)-2-butene, (E)-2-butene, isobutene) at 300 and 700 K | 2, 4 |
# | Rotors | How much entropy do the methyl groups of acetone, dimethyl ether and propane carry, and which model do they need? | 4 |
# | Acidity | Rank the p$K_\mathrm{a}$ of substituted acetic acids relative to acetic acid | 6 |
# | Host and guest | Binding of benzene or of methane to a small host of your choice; contributions to $\Delta S$ | 3, 5 |
# | Isotopes | Equilibrium constant of $\mathrm{H_2O + D_2 \rightleftharpoons D_2O + H_2}$ and its temperature dependence | 1, 2 |
#
# ## A checklist for any result you report
#
# 1. The question and the reaction.
# 2. The model: method, $T$, $p$, symmetry numbers, vibrational model, conformers considered.
# 3. The result with its contributions (a reaction table).
# 4. The error budget: at least three assumptions varied, the dominant one named.
# 5. A comparison with a measured value, if one exists, and a comment on the difference.
