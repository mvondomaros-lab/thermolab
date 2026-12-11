# %% [markdown]
# # Part 2 · Reactions and equilibrium constants
#
# **Goal.** Combine the free energies of several molecules into $\Delta_\mathrm{r}G$
# and $K$, and find out which part of the calculation decides the result.
# After this part you can
#
# - compute $\Delta_\mathrm{r}H$, $\Delta_\mathrm{r}S$, $\Delta_\mathrm{r}G$ and $K$ for a gas-phase reaction,
# - split the result into contributions of the electronic energy and of each kind of motion,
# - judge how an error in $\Delta_\mathrm{r}G$ propagates into $K$,
# - combine an accurate electronic energy with cheap thermal contributions.
#
# In equilibrium the chemical potentials balance, $\sum_a \nu_a \mu_a = 0$, which gives
#
# $$\Delta_\mathrm{r}G = \sum_a \nu_a G_a,\qquad K = \exp\!\left(-\frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T}\right),$$
#
# with stoichiometric coefficients $\nu_a$ (negative for reactants) and each $G_a$
# evaluated at the reference pressure of 1 bar.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import viz
from thermolab.constants import R

# %% [markdown]
# ## 1 · The water-gas shift reaction
#
# $$\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}$$
#
# You evaluated this reaction by hand from tabulated data. Now the data come from
# your own calculations. Measured at 298 K: $\Delta_\mathrm{r}H = -41.2$ kJ/mol and
# $\Delta_\mathrm{r}G = -28.6$ kJ/mol.

# %%
smiles = {"CO": "[C-]#[O+]", "H2O": "O", "CO2": "O=C=O", "H2": "[HH]"}
xtb = {name: tl.optfreq(tl.Molecule.from_smiles(s, name=name)) for name, s in smiles.items()}
species = {name: tl.thermochemistry(result) for name, result in xtb.items()}

wgs = tl.Reaction("CO + H2O -> CO2 + H2", species)
wgs

# %% [markdown]
# The reaction table has the same rows as the table of a single molecule. Each
# entry is products minus reactants.

# %%
wgs.table().round(2)

# %% [markdown]
# **Questions.**
#
# 1. Which row decides the sign of $\Delta_\mathrm{r}G$?
# 2. The number of molecules does not change. Why is $\Delta_\mathrm{r}S$ nevertheless far from zero? Look at the rows for translation and rotation and at the molecules involved.
# 3. The zero-point energies of four molecules amount to more than 100 kJ/mol. How much of that survives in the reaction?

# %% [markdown] solution
# **Answers.** (1) The electronic energy; everything else adds up to a few kJ/mol.
# (2) The masses are redistributed: light H₂ has a small translational entropy and,
# with its tiny moment of inertia, a very small rotational entropy; CO₂ cannot make
# up for it. (3) Only the difference, a few kJ/mol: zero-point energies largely cancel.

# %% [markdown]
# ## 2 · How good is the method?
#
# The result misses the measurement by tens of kJ/mol. GFN2-xTB is a
# semiempirical method designed for geometries, frequencies and noncovalent
# interactions; reaction energies that reshuffle bonds are outside its design.
#
# The package ships the same four molecules computed with density functional
# theory (B3LYP-D4/def2-TZVP, minutes instead of seconds per molecule on a laptop).

# %%
names = {"CO": "carbon monoxide", "H2O": "water", "CO2": "carbon dioxide", "H2": "hydrogen"}
dft = {name: tl.reference.load(full) for name, full in names.items()}
dft["H2O"]

# %%
dft_species = {name: tl.thermochemistry(result) for name, result in dft.items()}
wgs_dft = tl.Reaction("CO + H2O -> CO2 + H2", dft_species)

measured = {"ΔH / kJ/mol": -41.2, "ΔS / J/(mol K)": -42.0, "ΔG / kJ/mol": -28.6}
comparison = pd.DataFrame(
    {
        "GFN2-xTB": [wgs.dH, wgs.dS, wgs.dG],
        "B3LYP-D4": [wgs_dft.dH, wgs_dft.dS, wgs_dft.dG],
        "measured": list(measured.values()),
    },
    index=list(measured),
)
comparison.round(1)

# %% [markdown]
# The entropy is right with both methods. The energy is not: the density
# functional reduces the error from about 230 to 36 kJ/mol, which is still six
# decades in $K$. This reaction is a hard case, because bonds of very different
# character (the triple bond of CO, the double bonds of CO₂) are exchanged and
# their errors do not cancel. Compare the two calculations row by row:

# %%
(wgs.table() - wgs_dft.table()).round(2)

# %% [markdown]
# ### A third level
#
# Coupled-cluster theory, CCSD(T), with a large basis set is the reference method
# of quantum chemistry for molecules like these. It is affordable only for small
# molecules, and only as a single-point energy. The package ships CCSD(T)/cc-pVQZ
# energies computed at the DFT geometries. `thermochemistry` accepts an electronic
# energy that replaces the one of the result:

# %%
cc = {name: tl.reference.load(full, "ccsd(t)/cc-pvqz") for name, full in names.items()}
cc_species = {name: tl.thermochemistry(dft[name], energy=cc[name].energy) for name in names}
wgs_cc = tl.Reaction("CO + H2O -> CO2 + H2", cc_species)

comparison.insert(2, "CCSD(T)", [wgs_cc.dH, wgs_cc.dS, wgs_cc.dG])
comparison.round(1)

# %% [markdown]
# Three rungs of a ladder: seconds, minutes, and (for larger molecules) hours to
# days. Only the top rung reaches the 1 kJ/mol that a quantitative $K$ requires.
# Note what did *not* change between the last two columns: geometry, wavenumbers
# and all thermal contributions.

# %% [markdown]
# ### Mixing levels
#
# The thermal contributions of the cheap method are nearly as good as those of
# the expensive one. That suggests a division of labour which is standard practice:
#
# > geometry and frequencies from a cheap method, electronic energy from the best
# > method you can afford.
#
# Go one step further and take even the geometry and wavenumbers from xtb, with
# the DFT energy on top.

# %%
# BEGIN SOLUTION
# HINT: For each of the four names: tl.thermochemistry(xtb[name], energy=dft[name].energy). Collect them in a dict called mixed_species and build tl.Reaction(...) as wgs_mixed.
mixed_species = {
    name: tl.thermochemistry(xtb[name], energy=dft[name].energy) for name in smiles
}
wgs_mixed = tl.Reaction("CO + H2O -> CO2 + H2", mixed_species)
# END SOLUTION
print(wgs_mixed)
print(f"difference to full DFT: {wgs_mixed.dG - wgs_dft.dG:+.2f} kJ/mol")

# %% [markdown]
# (Strictly, the DFT energy should be evaluated at the xtb geometry. For these
# rigid molecules the difference is a fraction of a kJ/mol.)
#
# Two lines for the error budget: the electronic-structure method, and the
# thermal contributions taken from the cheap method.

# %%
tl.budget.add("electronic energy: xTB instead of DFT", wgs.dE - wgs_dft.dE, "water-gas shift", "bond rearrangement")
tl.budget.add("thermal part: xTB instead of DFT", wgs_mixed.dG - wgs_dft.dG, "water-gas shift", "rigid molecules")
tl.budget.add("electronic energy: DFT vs measurement", wgs_dft.dG - (-28.6), "water-gas shift", "B3LYP-D4/def2-TZVP")
tl.budget.add("electronic energy: CCSD(T) vs measurement", wgs_cc.dG - (-28.6), "water-gas shift", "CCSD(T)/cc-pVQZ")
tl.budget.table().round(2)

# %% [markdown]
# ## 3 · From $\Delta_\mathrm{r}G$ to $K$
#
# $K$ depends exponentially on $\Delta_\mathrm{r}G$. Move the slider: it shifts
# $\Delta_\mathrm{r}G$ by an error $\delta$.

# %%
@interact(delta=(-12.0, 12.0, 0.5))
def sensitivity(delta=0.0):
    T = 298.15
    K = np.exp(-(wgs_dft.dG + delta) * 1e3 / (R * T))
    print(f"ΔG = {wgs_dft.dG + delta:7.2f} kJ/mol   K = {K:9.3g}   factor {tl.factor_in_K(delta):.3g}")
    print(f"yardstick: {tl.decade(T):.2f} kJ/mol per factor of 10")

# %% [markdown]
# **Question.** "Chemical accuracy" traditionally means 1 kcal/mol = 4.2 kJ/mol.
# Which uncertainty in $K$ does that correspond to? Which accuracy in
# $\Delta_\mathrm{r}G$ would you need to predict $K$ within 20 %?

# %% [markdown] solution
# 4.2 kJ/mol is a factor of 5.4 in $K$. For 20 % you need
# $N k_\mathrm{B}T \ln 1.2 = 0.45$ kJ/mol, which is beyond routine quantum chemistry.

# %% [markdown]
# ## 4 · Temperature
#
# The partition functions depend on temperature, so $K$ does. Recompute the
# thermochemistry on a temperature grid and plot $\ln K$ against $1/T$.

# %%
def reaction_at(T, energies=dft, equation="CO + H2O -> CO2 + H2"):
    """The reaction at temperature T: DFT geometries and wavenumbers, energies as given."""
    species = {name: tl.thermochemistry(dft[name], energy=energies[name].energy, T=T) for name in dft}
    return tl.Reaction(equation, species)


temperatures = np.linspace(300, 1500, 25)
lnK = np.array([reaction_at(T).lnK for T in temperatures])

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
ax.plot(1e3 / temperatures, lnK, "o-", ms=3)
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xlabel("1000 K / T")
ax.set_ylabel("ln K");

# %% [markdown]
# **Exercise.** The van 't Hoff equation states
# $\mathrm{d}\ln K/\mathrm{d}(1/T) = -\Delta_\mathrm{r}H/(N k_\mathrm{B})$.
#
# 1. Determine $\Delta_\mathrm{r}H$ from the slope of your curve near 300 K and compare with `reaction_at(300).dH`.
# 2. At which temperature is $K = 1$ in your calculation? The measured value is about 1100 K. Repeat with the CCSD(T) energies (`reaction_at(T, energies=cc)`) and explain the difference.
# 3. Why does an exothermic reaction need a compromise temperature in practice?

# %%
# BEGIN SOLUTION
# HINT: np.gradient(lnK, 1 / temperatures) is the slope d ln K / d(1/T); multiply by -R. For K = 1, interpolate where lnK crosses zero with np.interp (it needs increasing x: reverse both arrays).
slope = np.gradient(lnK, 1 / temperatures)
print(f"van 't Hoff: ΔH = {-R * slope[0] / 1e3:.1f} kJ/mol, direct: {reaction_at(300).dH:.1f} kJ/mol")
T_unity = np.interp(0.0, lnK[::-1], temperatures[::-1])
print(f"K = 1 at about {T_unity:.0f} K with DFT energies")
lnK_cc = np.array([reaction_at(T, energies=cc).lnK for T in temperatures])
print(f"K = 1 at about {np.interp(0.0, lnK_cc[::-1], temperatures[::-1]):.0f} K with CCSD(T) energies")
# END SOLUTION

# %% [markdown] solution
# With DFT energies $\Delta_\mathrm{r}H$ is 36 kJ/mol too negative, so the calculated
# equilibrium stays on the product side up to a temperature several hundred kelvin
# too high: an error in the electronic energy shifts the whole curve. With CCSD(T)
# energies the crossing lands close to the measured temperature.
#
# The equilibrium favours the products at low temperature, where the reaction is
# slow; industrial plants therefore run a hot and a cooler catalytic stage.
# Thermodynamics fixes the position of the equilibrium, kinetics the time needed
# to reach it.

# %% [markdown]
# ## 5 · A small free energy difference: 2-butene
#
# $$(Z)\text{-2-butene} \rightleftharpoons (E)\text{-2-butene}$$
#
# Reactant and product have the same bonds. Now $\Delta_\mathrm{r}G$ is of the
# order of the yardstick itself, and
#
# $$K = \frac{q_E}{q_Z}\,\exp\!\left(-\frac{\Delta\varepsilon_\text{el}}{k_\mathrm{B}T}\right).$$
#
# Measured: $\Delta_\mathrm{r}G = -2.9$ kJ/mol at 298 K.

# %%
butenes = {"Z": r"C/C=C\C", "E": "C/C=C/C"}
z_e = {name: tl.optfreq(tl.Molecule.from_smiles(s, name=f"({name})-2-butene")) for name, s in butenes.items()}
z_e_dft = {name: tl.reference.load(f"({name})-2-butene") for name in butenes}

for label, results in (("GFN2-xTB", z_e), ("B3LYP-D4", z_e_dft)):
    rxn = tl.Reaction("Z -> E", {name: tl.thermochemistry(r) for name, r in results.items()})
    print(f"{label:9s} Δε = {rxn.dE:6.2f}  ΔH = {rxn.dH:6.2f}  ΔS = {rxn.dS:6.2f}  ΔG = {rxn.dG:6.2f} kJ/mol   K = {rxn.K:.2f}")

# %%
viz.view(z_e["Z"])

# %% [markdown]
# For isomers the cheap method does much better: similar bonds, similar errors,
# and the errors cancel. But look at the softest modes of the two isomers:

# %%
pd.DataFrame({name: np.round(r.frequencies[:6]) for name, r in z_e_dft.items()})

# %% [markdown]
# **Exercise.** The lowest modes are methyl torsions. Find out how much of
# $\Delta_\mathrm{r}S$ they carry: compare the per-mode entropies (`thermochemistry(...).modes()`)
# of the two isomers. Animate the lowest mode of the (Z) isomer with `viz.view(result, mode=0)`.

# %%
# BEGIN SOLUTION
# HINT: tl.thermochemistry(result).modes() is a table with one row per mode; the column 'S harmonic / J/(mol K)' holds the entropies. Compare the first four rows of Z and E.
modes = {name: tl.thermochemistry(r).modes() for name, r in z_e_dft.items()}
soft = pd.DataFrame(
    {name: m["S harmonic / J/(mol K)"].iloc[:4].round(2) for name, m in modes.items()}
)
display(soft)
print("ΔS from the four softest modes:", round(soft["E"].sum() - soft["Z"].sum(), 2), "J/(mol K)")
# END SOLUTION

# %%
viz.view(z_e["Z"], mode=0)

# %% [markdown] solution
# The softest modes carry most of the vibrational entropy, and their wavenumbers
# differ between the isomers (the methyl groups of the (Z) isomer are crowded).
# A reaction entropy of a few J/(mol K) therefore rests on a handful of modes whose
# harmonic description is questionable. Parts 3 and 4 deal with exactly these modes.

# %% [markdown]
# ## 6 · Exercise: a reaction that changes the number of molecules (optional)
#
# $$\mathrm{N_2 + 3\,H_2 \rightleftharpoons 2\,NH_3}$$
#
# Measured at 298 K: $\Delta_\mathrm{r}H = -91.8$ kJ/mol, $\Delta_\mathrm{r}S = -198.1$ J/(mol K),
# $\Delta_\mathrm{r}G = -32.8$ kJ/mol.
#
# 1. Compute the reaction with the DFT reference data (`"nitrogen"`, `"hydrogen"`, `"ammonia"`).
# 2. Which kind of motion is responsible for the large negative $\Delta_\mathrm{r}S$?
# 3. Evaluate all species at 200 bar instead of 1 bar. What changes in $\Delta_\mathrm{r}G$, and what does this mean for the composition at equilibrium?

# %%
# BEGIN SOLUTION
# HINT: Load 'nitrogen', 'hydrogen', 'ammonia' with tl.reference.load, build tl.Reaction('N2 + 3 H2 -> 2 NH3', ...). For 200 bar pass p=200e5 to tl.thermochemistry.
haber = {"N2": tl.reference.load("nitrogen"), "H2": tl.reference.load("hydrogen"), "NH3": tl.reference.load("ammonia")}
low = tl.Reaction("N2 + 3 H2 -> 2 NH3", {n: tl.thermochemistry(r) for n, r in haber.items()})
high = tl.Reaction("N2 + 3 H2 -> 2 NH3", {n: tl.thermochemistry(r, p=200e5) for n, r in haber.items()})
print(low)
display(low.table().round(1))
print(f"200 bar: ΔG = {high.dG:.1f} kJ/mol, change {high.dG - low.dG:.1f} = Δn N k_B T ln 200 = {-2 * R * 298.15 * np.log(200) / 1e3:.1f}")
# END SOLUTION

# %% [markdown] solution
# Translation: four gas molecules become two, and each lost molecule takes 110 to
# 150 J/(mol K) of translational entropy with it. With all species at 200 bar,
# $\Delta_\mathrm{r}G$ drops by $2 N k_\mathrm{B}T \ln 200 = 26$ kJ/mol: compression
# favours the side with fewer molecules. The equilibrium constant referred to 1 bar
# is unchanged; what changes is the composition that satisfies it.

# %% [markdown]
# ## What to take away
#
# - $\Delta_\mathrm{r}G$ of a bond-rearranging reaction is decided by the electronic
#   energy. Its error is the largest entry in the budget, also for a standard density
#   functional; only the coupled-cluster energy reaches about 1 kJ/mol here.
# - Thermal contributions are small in reactions and robust against the method,
#   which justifies taking geometry and frequencies from a cheaper level.
# - $5.7$ kJ/mol are a factor of 10 in $K$. Quantitative equilibrium constants need
#   every contribution to within about 1 kJ/mol.
# - When reactant and product are similar, errors cancel, and the soft modes
#   become the limiting factor.
#
# **To discuss.** For 2-butene the two methods agree within 1 kJ/mol. Is that
# evidence that the result is accurate?

# %% [markdown]
# ## Going further (open)
#
# - **Four butenes.** Add 1-butene (`C=CCC`) and isobutene (`C=C(C)C`) to the two 2-butenes and compute the equilibrium composition of the mixture at 300 K and at 700 K (GFN2-xTB). Which isomer dominates, and how does the composition shift with temperature? Measurements find isobutene to be the most stable isomer. Which of your numbers would you trust least?
# - **Your own method ladder.** For an isomer pair of your choice (HCN and HNC `[C-]#[NH+]`; ethanol and dimethyl ether; acetaldehyde and vinyl alcohol `C=CO`) compare GFN2-xTB with a density functional (`engine="pyscf"`, for example `method="b3lyp-d4/def2-svp"`; a few minutes) and, for the smallest molecules, a CCSD(T) single point (`tl.singlepoint(..., engine="pyscf", method="ccsd(t)/cc-pvtz")`). How large are the steps of your ladder?
# - **What does the geometry cost?** "Mixing levels" used DFT energies from DFT geometries. Evaluate the DFT energy at the xtb geometry instead (`tl.singlepoint(xtb_result, engine="pyscf", method=...)`) for the water-gas shift molecules and quantify the difference.
# - **Pressure and yield.** For the ammonia synthesis, compute the equilibrium mole fraction of NH₃ in a stoichiometric mixture as a function of total pressure at 700 K from your $K$. You need the law of mass action for partial pressures and a root finder (`scipy.optimize.brentq`).

# %% [markdown] solution
# **Notes.** Butenes: the 2-butenes and isobutene lie within a few kJ/mol, so the
# ranking is within the error of any cheap method; 1-butene needs its conformers
# (Part 5), and all four have methyl rotors (Part 4). Geometry: for rigid small
# molecules the single-point at the cheaper geometry changes reaction energies by
# well below 1 kJ/mol per molecule; this is why the composite approach is standard.
