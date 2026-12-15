# %% [markdown]
# # Part 9 · Your own project (optional)
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# This part is for afterwards: when you want to answer a chemical question of
# your own with a free energy calculation. It is a template that runs as it
# stands, for an example question, and every step uses functions from the earlier
# parts. Replace the example by your question.
#
# The aim is a number together with the assumptions that went into it and the size
# of the effect of each of them.
#
# ## The workflow
#
# 1. **Question.** Write down the reaction and the quantity you want ($\Delta_\mathrm{r}G$, $K$, a population, a p$K_\mathrm{a}$).
# 2. **Structures.** All species, all relevant conformers (Part 5).
# 3. **Frequencies.** Check for imaginary modes; look at the soft ones (Parts 3 and 8).
# 4. **Thermochemistry.** State the model: $T$, $p$, symmetry numbers, vibrational model.
# 5. **Energies.** Improve the electronic energy if the question needs it (Part 2).
# 6. **Solution.** Add solvation and the reference state if the chemistry happens in solution (Part 6).
# 7. **Error budget.** Vary each assumption and record the effect.
# 8. **Answer.** A number with its uncertainty, and the assumption that dominates it.
#
# The first cell loads NumPy, ThermoLab as `tl` with its module `viz` (3D views),
# and the Hartree in kJ/mol.

# %%
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import HARTREE_KJ_PER_MOL

T = 298.15  # K

# %% [markdown]
# ## Example question
#
# *Does acetic acid exist as monomers or as dimers in the gas phase at room
# temperature and 1 bar, and at which temperature do the dimers dissociate?*
#
# $$\mathrm{2\,CH_3COOH \rightleftharpoons (CH_3COOH)_2}$$
#
# Measured: $\Delta_\mathrm{r}H \approx -63$ kJ/mol, $\Delta_\mathrm{r}S \approx -150$ J/(mol K).
#
# ### Steps 1 and 2 · Structures
#
# The conformer search for the monomer (Part 5), then the dimer by docking (Part 3):

# %%
acid = tl.Molecule.from_smiles("CC(=O)O", name="acetic acid")
acid_conformers = tl.conformers(acid)
acid_conformers.table()

# %% [markdown]
# The search lists one conformer, with point group $C_1$ and counted twice. The
# minimum of acetic acid is planar, with one methyl hydrogen eclipsing C=O: point
# group $C_s$, counted once. With GFN2-xTB the methyl group turns almost freely
# (barrier 0.3 kJ/mol), and the optimisation stopped on the flat potential, 30°
# from the symmetric structure and 0.1 kJ/mol above it. The template uses the
# lowest conformer alone, so the count does not enter; in an ensemble
# (`tl.refine`, Part 5) it would lower $G$ by $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol.
# A point group and a count are only as good as the structure they come from.

# %%
monomer = tl.optfreq(acid_conformers.lowest)
dimer_docked = tl.dock(monomer, monomer, number=32)
dimer_first = tl.optfreq(dimer_docked)
print(dimer_first)
viz.view(dimer_first)

# %% [markdown]
# ### Step 3 · Frequencies
#
# `report` prints the number of imaginary modes, the number of modes between 0 and
# 100 cm⁻¹ and the six lowest wavenumbers (counting as in the exercise *A check for
# every result* of Part 8).

# %%
def report(label, result):
    """Imaginary and soft modes of a calculation result."""
    nu = result.frequencies
    n_imaginary = np.sum(nu < 0)
    n_soft = np.sum((nu > 0) & (nu < 100))
    print(f"{label}: {n_imaginary} imaginary, {n_soft} below 100 cm⁻¹, lowest: {np.round(nu[:6])} cm⁻¹")
    print(f"  point group {result.molecule.point_group()}, σ = {result.molecule.symmetry_number}")


report("monomer", monomer)
report("dimer", dimer_first)

# %% [markdown]
# An imaginary mode means a saddle point (Part 8): here a methyl group sits on top
# of its torsion barrier. `tl.to_minimum` steps along the imaginary mode and
# optimises again until none is left; for a minimum it returns the result unchanged.

# %%
dimer = tl.to_minimum(dimer_first)
report("dimer", dimer)

# %% [markdown]
# ### Step 4 · Thermochemistry
#
# The function `dimerisation` builds the reaction for one choice of the model. Each
# argument has a default, the reference model; a call such as
# `dimerisation(vib="harmonic")` changes one assumption and keeps the others.
#
# - `T`, `vib` and `cutoff` are passed on to `tl.thermochemistry` for both species.
# - `energies` replaces the electronic energies: `{"M": ..., "D": ...}` in Hartree; `None` keeps those of xtb.
# - `soft_factor` multiplies the wavenumbers of the dimer between 0 and 100 cm⁻¹; `dimer_sigma` overrides its symmetry number.

# %%
def dimerisation(T=298.15, vib="grimme", cutoff=100.0, energies=None, soft_factor=1.0, dimer_sigma=None):
    """The reaction 2 M -> D for one choice of the model."""
    if energies is None:
        energies = {"M": monomer.energy, "D": dimer.energy}
    nu_dimer = np.where((dimer.frequencies > 0) & (dimer.frequencies < 100), soft_factor * dimer.frequencies, dimer.frequencies)
    monomer_thermo = tl.thermochemistry(monomer, T=T, vib=vib, cutoff=cutoff, energy=energies["M"])
    dimer_thermo = tl.thermochemistry(dimer, T=T, vib=vib, cutoff=cutoff, energy=energies["D"], frequencies=nu_dimer, sigma=dimer_sigma)
    return tl.Reaction("2 M -> D", {"M": monomer_thermo, "D": dimer_thermo})


xtb_reaction = dimerisation()
print(xtb_reaction)
xtb_reaction.table(digits=1)

# %% [markdown]
# `np.where(condition, a, b)` takes the element of `a` where the condition holds and
# the element of `b` elsewhere: here the scaled wavenumber for the soft modes and the
# original one for all others.
#
# ### Step 5 · Energies
#
# The binding energy decides the result, and it comes from the fast method.
# A better electronic energy at the same geometries takes a few minutes with
# density functional theory (set `RUN_DFT = True`). For a better method on a larger
# computer, `dimer.molecule.to_xyz()` gives the geometry in the format every
# quantum chemistry program accepts.

# %%
RUN_DFT = False
energies = None  # xtb energies
if RUN_DFT:
    method = "b3lyp-d4/def2-tzvp"
    energies = {
        "M": tl.singlepoint(monomer, engine="pyscf", method=method).energy,
        "D": tl.singlepoint(dimer, engine="pyscf", method=method).energy,
    }

reference = dimerisation(energies=energies)
print(reference)

# %% [markdown]
# ### Step 6 · Solution
#
# Not needed: the example question concerns the gas phase. For a reaction in
# solution, follow the thermodynamic cycle of Part 6.
#
# ### Step 7 · Error budget
#
# Vary one assumption at a time; all variants use the electronic energies of the
# reference. The harmonic variant warns about the soft modes it treats as
# oscillators: that is the assumption being varied. To keep a result in the error
# budget of the workshop, add it with
# `tl.budget.add(assumption, effect, example, note, part=9)`, the assumption written
# as "X instead of Y" and the effect as $G(X) - G(Y)$ (Part 1).

# %%
variants = {
    "harmonic oscillator": dimerisation(vib="harmonic", energies=energies),
    "Truhlar's quasi-RRHO": dimerisation(vib="truhlar", energies=energies),
    "Grimme, cutoff 50 cm⁻¹": dimerisation(cutoff=50.0, energies=energies),
    "soft modes of the dimer × 0.7": dimerisation(soft_factor=0.7, energies=energies),
    "σ(dimer) = 1 instead of 2": dimerisation(dimer_sigma=1, energies=energies),
}

print(f"{'reference (Grimme, 100 cm⁻¹)':32s} ΔG = {reference.dG:6.2f} kJ/mol,  K = {reference.K:.3g}")
for name, variant in variants.items():
    change = variant.dG - reference.dG
    print(f"{name:32s} ΔG = {variant.dG:6.2f} kJ/mol,  K = {variant.K:.3g},  change {change:+.2f} kJ/mol")

# %% [markdown]
# Add what the variation cannot show: the error of the electronic energy. A
# comparison with the measured $\Delta_\mathrm{r}H$ estimates it:

# %%
dH_error = reference.dH - (-63.0)
print(f"ΔH calculated: {reference.dH:.1f} kJ/mol, measured about -63 kJ/mol: difference {dH_error:+.1f} kJ/mol")

# %% [markdown]
# ### Step 8 · Answer
#
# $\Delta_\mathrm{r}G$ on a grid of temperatures; `[... for T in temperatures]`
# builds a list with one value per temperature. $K = 1$ where $\Delta_\mathrm{r}G$
# crosses zero; `np.interp` finds this temperature by linear interpolation.

# %%
temperatures = np.arange(250, 601, 25)  # K
dG_values = np.array([dimerisation(T=T, energies=energies).dG for T in temperatures])
T_turnover = np.interp(0.0, dG_values, temperatures)
print(f"ΔG(298 K) = {reference.dG:.1f} kJ/mol, K = {reference.K:.2g} (reference pressure 1 bar)")
print(f"ΔG changes sign near {T_turnover:.0f} K; from the measured ΔH and ΔS: {63.0 / 0.150:.0f} K")

# %% [markdown]
# For the example: at 298 K and 1 bar the dimer dominates; the equilibrium turns
# over near 400 K, compared with about 420 K from the measured $\Delta_\mathrm{r}H$
# and $\Delta_\mathrm{r}S$. The uncertainty is set by the binding energy (several
# kJ/mol with the fast method) and by the treatment of the six intermolecular modes
# (a few kJ/mol); together they move the turnover temperature by tens of kelvin.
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
