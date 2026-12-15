# %% [markdown]
# # Part 2 · Reactions and equilibrium constants
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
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
#
# The first cell loads what this part needs:
#
# - NumPy, pandas for tables, matplotlib for plots, and `interact` for sliders;
# - ThermoLab as `tl`, with its modules `thermo` (formulas) and `viz` (pictures);
# - the constants $k_\mathrm{B}$, $N_\mathrm{A}$, $R = N_\mathrm{A}k_\mathrm{B}$ and the Hartree in kJ/mol (table at the end of Part 0).
#
# `T` is the temperature used throughout, 298.15 K.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, K_B, N_A, R

T = 298.15  # K

# %% [markdown]
# ## The water-gas shift reaction
#
# $$\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}$$
#
# In the exercises of the lecture you evaluated this reaction from tabulated data.
# Now the data come from your own calculations. Measured at 298 K:
# $\Delta_\mathrm{r}H = -41.2$ kJ/mol, $\Delta_\mathrm{r}S = -42.0$ J/(mol K) and
# $\Delta_\mathrm{r}G = -28.6$ kJ/mol.
#
# Two SMILES strings use square brackets, which write an atom with its charge or
# its hydrogen atoms explicitly: `[C-]#[O+]` is CO with its triple bond and formal
# charges, `[HH]` is H₂.
#
# The next cell computes the four molecules with GFN2-xTB, as in Part 1.

# %%
co = tl.Molecule.from_smiles("[C-]#[O+]", name="CO")
water = tl.Molecule.from_smiles("O", name="H2O")
co2 = tl.Molecule.from_smiles("O=C=O", name="CO2")
h2 = tl.Molecule.from_smiles("[HH]", name="H2")

co_result = tl.optfreq(co)
water_result = tl.optfreq(water)
co2_result = tl.optfreq(co2)
h2_result = tl.optfreq(h2)

# %% [markdown]
# `tl.Reaction` needs the reaction equation and, for every name in it, the
# thermochemistry of that species. The names and the thermochemistry are collected
# in a *dictionary*: `{"CO": ..., "H2O": ...}` pairs each name (the key) with a
# value. `xtb_species["CO"]` returns the value stored under `"CO"`.

# %%
xtb_species = {
    "CO": tl.thermochemistry(co_result),
    "H2O": tl.thermochemistry(water_result),
    "CO2": tl.thermochemistry(co2_result),
    "H2": tl.thermochemistry(h2_result),
}
wgs_xtb = tl.Reaction("CO + H2O -> CO2 + H2", xtb_species)
wgs_xtb

# %% [markdown]
# The reaction table has the same rows as the table of a single molecule. Each
# entry is products minus reactants.

# %%
wgs_xtb_table = wgs_xtb.table()
wgs_xtb_table

# %% [markdown]
# **Questions.**
#
# 1. Which row decides the sign of $\Delta_\mathrm{r}G$?
# 2. The number of molecules does not change. Why is $\Delta_\mathrm{r}S$ nevertheless far from zero? Look at the rows for translation and rotation and at the molecules involved.
# 3. The zero-point energies of the four molecules add up to more than 100 kJ/mol. How much of that remains in the reaction?

# %% [markdown] answer
# 1. The electronic energy. The other rows are a few kJ/mol each and nearly cancel.
# 2. The masses are redistributed: light H₂ has a small translational entropy and,
#    with its tiny moment of inertia, a very small rotational entropy. CO₂ does not
#    make up for it, so translation and rotation each lose about 20 J/(mol K).
# 3. Only the difference: the row *vibration*, which contains the zero-point
#    energy, changes $H$ by about $-12$ kJ/mol.

# %% [markdown]
# ## How good is the method?
#
# The result misses the measurement by more than 200 kJ/mol. GFN2-xTB is a
# semiempirical method designed for geometries, frequencies and noncovalent
# interactions; reaction energies that rearrange bonds are outside its design.
#
# ThermoLab ships the same four molecules computed with density functional
# theory (B3LYP-D4/def2-TZVP, minutes instead of seconds per molecule on a laptop).
# `tl.reference.load` returns such a stored calculation by the name of the
# molecule; the result is of the same kind as the one of `tl.optfreq`.

# %%
co_dft = tl.reference.load("carbon monoxide")
water_dft = tl.reference.load("water")
co2_dft = tl.reference.load("carbon dioxide")
h2_dft = tl.reference.load("hydrogen")
water_dft

# %% [markdown]
# The next cell builds the reaction from the DFT results and a table that compares
# both methods with the measurement. `pd.DataFrame` makes a table from a
# dictionary: each key is a column title, each list holds the values of that
# column, and `index` names the rows. `comparison.round(1)` shows it with one decimal.

# %%
dft_species = {
    "CO": tl.thermochemistry(co_dft),
    "H2O": tl.thermochemistry(water_dft),
    "CO2": tl.thermochemistry(co2_dft),
    "H2": tl.thermochemistry(h2_dft),
}
wgs_dft = tl.Reaction("CO + H2O -> CO2 + H2", dft_species)

comparison = pd.DataFrame(
    {
        "measured": [-41.2, -42.0, -28.6],
        "GFN2-xTB": [wgs_xtb.dH, wgs_xtb.dS, wgs_xtb.dG],
        "B3LYP-D4": [wgs_dft.dH, wgs_dft.dS, wgs_dft.dG],
    },
    index=["ΔH / kJ/mol", "ΔS / J/(mol K)", "ΔG / kJ/mol"],
)
comparison.round(1)

# %% [markdown]
# The entropy is right with both methods. The energy is not: the density
# functional reduces the error from about 230 to 36 kJ/mol, which is still six
# factors of 10 in $K$. This reaction is a hard case, because bonds of very different
# character (the triple bond of CO, the double bonds of CO₂) are exchanged and
# their errors do not cancel.
#
# Compare the two calculations row by row. Tables can be subtracted: each entry of
# the second table is subtracted from the corresponding entry of the first.

# %%
wgs_dft_table = wgs_dft.table()
wgs_xtb_table - wgs_dft_table

# %% [markdown]
# ### A third level
#
# Coupled-cluster theory, CCSD(T), with a large basis set is the reference method
# of quantum chemistry for molecules like these. It is affordable only for small
# molecules, and only as a single-point energy. ThermoLab ships CCSD(T)/cc-pVQZ
# energies computed at the DFT geometries; the second value in `tl.reference.load`
# selects this level.
#
# `tl.thermochemistry(co_dft, energy=co_cc.energy)` uses geometry and wavenumbers
# of `co_dft` and replaces its electronic energy (in Hartree) by that of `co_cc`.
# The last two lines add a column to the comparison.

# %%
co_cc = tl.reference.load("carbon monoxide", "ccsd(t)/cc-pvqz")
water_cc = tl.reference.load("water", "ccsd(t)/cc-pvqz")
co2_cc = tl.reference.load("carbon dioxide", "ccsd(t)/cc-pvqz")
h2_cc = tl.reference.load("hydrogen", "ccsd(t)/cc-pvqz")

cc_species = {
    "CO": tl.thermochemistry(co_dft, energy=co_cc.energy),
    "H2O": tl.thermochemistry(water_dft, energy=water_cc.energy),
    "CO2": tl.thermochemistry(co2_dft, energy=co2_cc.energy),
    "H2": tl.thermochemistry(h2_dft, energy=h2_cc.energy),
}
wgs_cc = tl.Reaction("CO + H2O -> CO2 + H2", cc_species)

comparison["CCSD(T)"] = [wgs_cc.dH, wgs_cc.dS, wgs_cc.dG]
comparison.round(1)

# %% [markdown]
# Three levels of theory: seconds, minutes, and (for larger molecules) hours to
# days. Only the highest level reaches the 1 kJ/mol that a quantitative $K$ requires.
# Geometry, wavenumbers and all thermal contributions are the same in the last two
# columns; only the electronic energy differs.
#
# ### Exercise · Mixing levels
#
# The thermal contributions of the cheap method are nearly as good as those of
# the expensive one. This suggests a division of labour that is standard practice:
#
# > geometry and frequencies from a cheap method, electronic energy from the best
# > method you can afford.
#
# Take geometry and wavenumbers from GFN2-xTB and the electronic energy from DFT, and
# compare $\Delta_\mathrm{r}G$ with the full DFT result. The line for CO is written out.
# The difference should be about $-1$ kJ/mol.

# %%
# HINT: Follow the line for CO: the GFN2-xTB result of each molecule (`water_result`, ...) with `energy=` set to the energy of its DFT result.
# HINT: The DFT results are `water_dft`, `co2_dft` and `h2_dft`; their energies are `water_dft.energy` and so on.
co_mixed = tl.thermochemistry(co_result, energy=co_dft.energy)
water_mixed = tl.thermochemistry(water_result, energy=water_dft.energy)  # BLANK
co2_mixed = tl.thermochemistry(co2_result, energy=co2_dft.energy)  # BLANK
h2_mixed = tl.thermochemistry(h2_result, energy=h2_dft.energy)  # BLANK

mixed_species = {"CO": co_mixed, "H2O": water_mixed, "CO2": co2_mixed, "H2": h2_mixed}
wgs_mixed = tl.Reaction("CO + H2O -> CO2 + H2", mixed_species)
dG_thermal = wgs_mixed.dG - wgs_dft.dG

print(f"ΔG, GFN2-xTB structures with DFT energies: {wgs_mixed.dG:.2f} kJ/mol")
print(f"ΔG, B3LYP-D4 throughout:                   {wgs_dft.dG:.2f} kJ/mol")
print(f"difference:                                {dG_thermal:.2f} kJ/mol")

# %% [markdown]
# The DFT energies above belong to the DFT geometries. In practice the point of the
# division of labour is to avoid the DFT optimisation, so the DFT energy is evaluated
# at the GFN2-xTB geometry. `tl.singlepoint` computes this energy (a second per
# molecule); the reaction then combines it with the GFN2-xTB thermal part.

# %%
co_sp = tl.singlepoint(co_result, engine="pyscf", method="b3lyp-d4/def2-tzvp")
water_sp = tl.singlepoint(water_result, engine="pyscf", method="b3lyp-d4/def2-tzvp")
co2_sp = tl.singlepoint(co2_result, engine="pyscf", method="b3lyp-d4/def2-tzvp")
h2_sp = tl.singlepoint(h2_result, engine="pyscf", method="b3lyp-d4/def2-tzvp")

composite_species = {
    "CO": tl.thermochemistry(co_result, energy=co_sp.energy),
    "H2O": tl.thermochemistry(water_result, energy=water_sp.energy),
    "CO2": tl.thermochemistry(co2_result, energy=co2_sp.energy),
    "H2": tl.thermochemistry(h2_result, energy=h2_sp.energy),
}
wgs_composite = tl.Reaction("CO + H2O -> CO2 + H2", composite_species)
dG_geometry = wgs_composite.dG - wgs_mixed.dG

print("DFT energy at the GFN2-xTB geometry minus that at the DFT geometry / kJ/mol:")
print(f"  CO {(co_sp.energy - co_dft.energy) * HARTREE_KJ_PER_MOL:.2f},  H2O {(water_sp.energy - water_dft.energy) * HARTREE_KJ_PER_MOL:.2f},"
      f"  CO2 {(co2_sp.energy - co2_dft.energy) * HARTREE_KJ_PER_MOL:.2f},  H2 {(h2_sp.energy - h2_dft.energy) * HARTREE_KJ_PER_MOL:.2f}")
print(f"ΔG, GFN2-xTB structures with DFT single points: {wgs_composite.dG:.2f} kJ/mol")
print(f"change caused by the GFN2-xTB geometries:       {dG_geometry:.2f} kJ/mol")

# %% [markdown]
# Every energy rises, because the DFT energy is lowest at its own minimum. CO₂ and H₂
# contribute most: GFN2-xTB makes the C=O bonds 0.016 Å shorter and the H–H bond
# 0.033 Å longer than B3LYP-D4. Both are products, so $\Delta_\mathrm{r}G$ rises by
# about 4 kJ/mol, four times the effect of the thermal part. The thermal contributions
# transfer well between the methods; the geometry enters through the electronic energy.
#
# Five lines for the error budget. Each reads "X instead of Y" and gives the change of
# $\Delta_\mathrm{r}G$ caused by X: the electronic-structure method, the thermal part
# and the geometry from the cheap method, and the deviations of the DFT and CCSD(T)
# results from the measured $\Delta_\mathrm{r}G$.

# %%
measured_dG = -28.6  # kJ/mol
tl.budget.add("electronic energy: xTB instead of DFT", wgs_xtb.dE - wgs_dft.dE, "water-gas shift", "bond rearrangement", part=2)
tl.budget.add("thermal part: xTB instead of DFT", dG_thermal, "water-gas shift", "rigid molecules", part=2)
tl.budget.add("geometry: xTB instead of DFT", dG_geometry, "water-gas shift", "DFT single points; CO2 and H2 bond lengths", part=2)
tl.budget.add("ΔG: B3LYP-D4 instead of measured", wgs_dft.dG - measured_dG, "water-gas shift", "B3LYP-D4/def2-TZVP throughout", part=2)
tl.budget.add("ΔG: CCSD(T) instead of measured", wgs_cc.dG - measured_dG, "water-gas shift", "CCSD(T)/cc-pVQZ energies", part=2)
tl.budget.table()

# %% [markdown]
# ## From $\Delta_\mathrm{r}G$ to $K$
#
# $K$ depends exponentially on $\Delta_\mathrm{r}G$. Move the slider: it shifts
# $\Delta_\mathrm{r}G$ by an error $\delta$. `tl.factor_in_K(delta)` is the factor
# $e^{-\delta/(N k_\mathrm{B}T)}$ by which $K$ changes (below 1 when $\delta > 0$: a
# factor of 0.2 divides $K$ by 5); `tl.decade(T)` is $N k_\mathrm{B}T\ln 10$, the change
# of $\Delta_\mathrm{r}G$ that changes $K$ by a factor of 10. You do not need to
# understand the code of this cell: it only draws the slider and prints the numbers.

# %%
@interact(delta=(-12.0, 12.0, 0.1))
def sensitivity(delta=0.0):
    K = np.exp(-(wgs_dft.dG + delta) * 1000 / (R * T))
    print(f"ΔG = {wgs_dft.dG + delta:.2f} kJ/mol,  K = {K:.3g},  factor {tl.factor_in_K(delta):.3g}")
    print(f"one factor of 10 in K: {tl.decade(T):.2f} kJ/mol")

# %% [markdown]
# **Question.** "Chemical accuracy" traditionally means 1 kcal/mol = 4.2 kJ/mol.
# Which uncertainty in $K$ does that correspond to? Which accuracy in
# $\Delta_\mathrm{r}G$ would you need to predict $K$ within 20 %?

# %% [markdown] answer
# 4.2 kJ/mol is a factor of 5.4 in $K$. For 20 % you need
# $N k_\mathrm{B}T \ln 1.2 = 0.45$ kJ/mol, which is beyond routine quantum chemistry.

# %% [markdown]
# ## Temperature
#
# The partition functions depend on temperature, and so does $K$. The function
# `wgs_dft_at(T)` evaluates the reaction with the DFT results at temperature `T`.
# `def` defines it: the indented lines below belong to the function, the text in
# triple quotes (the *docstring*) describes it and is what `wgs_dft_at?` shows, and
# `return` hands the result back to the line that called the function.
# `np.linspace(300, 3000, 28)` gives 28 evenly spaced temperatures from 300 to
# 3000 K. The square brackets in the next line build a list: `wgs_dft_at(T).lnK`,
# the $\ln K$ of the reaction at `T`, for every `T` in `temperatures`.
# `plt.subplots` creates a figure with axes `ax`, and `ax.plot` draws on them; the
# semicolon at the end of the last line suppresses the display of its returned value.

# %%
def wgs_dft_at(T):
    """Water-gas shift reaction at temperature T (in K), B3LYP-D4 throughout."""
    co_T = tl.thermochemistry(co_dft, T=T)
    water_T = tl.thermochemistry(water_dft, T=T)
    co2_T = tl.thermochemistry(co2_dft, T=T)
    h2_T = tl.thermochemistry(h2_dft, T=T)
    return tl.Reaction("CO + H2O -> CO2 + H2", {"CO": co_T, "H2O": water_T, "CO2": co2_T, "H2": h2_T})


temperatures = np.linspace(300, 3000, 28)  # K
lnK_dft = np.array([wgs_dft_at(T).lnK for T in temperatures])

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
ax.plot(1000 / temperatures, lnK_dft, "o-", ms=3)
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xlabel("1000 K / T")
ax.set_ylabel("ln K");

# %% [markdown]
# Plotted against $1/T$, $\ln K$ is nearly a straight line. Its slope is the subject
# of the next exercise.
#
# ### Exercise · Van 't Hoff
#
# The van 't Hoff equation states
#
# $$\frac{\mathrm{d}\ln K}{\mathrm{d}(1/T)} = -\frac{\Delta_\mathrm{r}H}{N k_\mathrm{B}}.$$
#
# Determine $\Delta_\mathrm{r}H$ at 300 K from the slope between 295 and 305 K, and
# compare it with $\Delta_\mathrm{r}H$ of the reaction at 300 K. The first $\ln K$ is
# written out. The slope is the difference quotient
#
# $$\text{slope} = \frac{\ln K_\text{high} - \ln K_\text{low}}{1/T_\text{high} - 1/T_\text{low}},$$
#
# and $\Delta_\mathrm{r}H = -N k_\mathrm{B}\times\text{slope}$ with $N = N_\mathrm{A}$ for one
# mole, in J/mol (divide by 1000 for kJ/mol).

# %%
T_low = 295.0  # K
T_high = 305.0  # K

# HINT: `lnK_high` follows the line for `lnK_low`. The slope translates the difference quotient of the text; $1/T$ is written `1 / T_high`.
# HINT: $N k_\mathrm{B}$ for one mole is `N_A * K_B`. Multiply it by the slope, put a minus sign in front and divide by 1000.
lnK_low = wgs_dft_at(T_low).lnK
lnK_high = wgs_dft_at(T_high).lnK  # BLANK
slope = (lnK_high - lnK_low) / (1 / T_high - 1 / T_low)  # BLANK
dH_vant_hoff = -N_A * K_B * slope / 1000  # BLANK

wgs_dft_300 = wgs_dft_at(300.0)
print(f"van 't Hoff: ΔH = {dH_vant_hoff:.1f} kJ/mol")
print(f"directly:    ΔH = {wgs_dft_300.dH:.1f} kJ/mol")

# %% [markdown]
# ### Exercise · The temperature at which K = 1
#
# Measured, $K = 1$ at about 1100 K. Complete the function `wgs_cc_at(T)`, which
# evaluates the reaction with the CCSD(T) energies, following `wgs_dft_at(T)` and
# the cell *A third level*: each line needs both the CCSD(T) energy (`energy=`) and
# the temperature (`T=T`). The lines inside the function start with four spaces, as
# the given ones. The cell then plots $\ln K$ against $T$ for both energies.

# %%
# HINT: Each line follows the line for CO: the DFT result of the molecule, `energy=` its CCSD(T) energy, and `T=T`.
# HINT: The CCSD(T) results are `water_cc`, `co2_cc` and `h2_cc`; their energies are `water_cc.energy` and so on.
def wgs_cc_at(T):
    """Water-gas shift reaction at temperature T: B3LYP-D4 thermal part, CCSD(T) energies."""
    co_T = tl.thermochemistry(co_dft, energy=co_cc.energy, T=T)
    water_T = tl.thermochemistry(water_dft, energy=water_cc.energy, T=T)  # BLANK
    co2_T = tl.thermochemistry(co2_dft, energy=co2_cc.energy, T=T)  # BLANK
    h2_T = tl.thermochemistry(h2_dft, energy=h2_cc.energy, T=T)  # BLANK
    return tl.Reaction("CO + H2O -> CO2 + H2", {"CO": co_T, "H2O": water_T, "CO2": co2_T, "H2": h2_T})


lnK_cc = np.array([wgs_cc_at(T).lnK for T in temperatures])

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
ax.plot(temperatures, lnK_dft, "o-", ms=3, label="B3LYP-D4")
ax.plot(temperatures, lnK_cc, "o-", ms=3, label="CCSD(T) energies")
ax.axhline(0, color="0.5", lw=0.8)
ax.axvline(1100, color="0.5", lw=0.8, ls=":")
ax.set_xlabel("T / K")
ax.set_ylabel("ln K")
ax.legend(frameon=False);

# %% [markdown]
# **Questions.**
#
# 1. At which temperature is $K = 1$ with each set of energies? Explain the difference.
# 2. The reaction is exothermic. Why does an industrial plant nevertheless not run it at room temperature?

# %% [markdown] answer
# 1. With DFT energies $\ln K$ crosses zero only at about 2400 K, with CCSD(T)
#    energies at about 1070 K, close to the measurement. The DFT
#    $\Delta_\mathrm{r}H$ is 36 kJ/mol too negative; an error in the electronic
#    energy shifts the whole curve.
# 2. The equilibrium favours the products at low temperature, where the reaction is
#    slow. Industrial plants therefore run a hot and a cooler catalytic stage.
#    Thermodynamics fixes the position of the equilibrium, kinetics the time needed
#    to reach it.

# %% [markdown]
# ## A small free energy difference: 2-butene
#
# $$(Z)\text{-2-butene} \rightleftharpoons (E)\text{-2-butene}$$
#
# Reactant and product have the same bonds. Now $\Delta_\mathrm{r}G$ is of the
# order of 5.7 kJ/mol, one factor of 10 in $K$, and
#
# $$K = \frac{q_E}{q_Z}\,\exp\!\left(-\frac{\Delta\varepsilon_\text{el}}{k_\mathrm{B}T}\right).$$
#
# Measured: $\Delta_\mathrm{r}G = -2.9$ kJ/mol at 298 K.
#
# In SMILES, `/` and `\` give the direction of the bonds next to a double bond:
# in `C/C=C\C` both methyl groups lie on the same side (Z), in `C/C=C/C` on opposite
# sides (E). The `r` before the quotes makes Python read the backslash as written.

# %%
z_butene = tl.Molecule.from_smiles(r"C/C=C\C", name="(Z)-2-butene")
e_butene = tl.Molecule.from_smiles("C/C=C/C", name="(E)-2-butene")
z_result = tl.optfreq(z_butene)
e_result = tl.optfreq(e_butene)
z_dft = tl.reference.load("(Z)-2-butene")
e_dft = tl.reference.load("(E)-2-butene")

butene_xtb = tl.Reaction("Z -> E", {"Z": tl.thermochemistry(z_result), "E": tl.thermochemistry(e_result)})
butene_dft = tl.Reaction("Z -> E", {"Z": tl.thermochemistry(z_dft), "E": tl.thermochemistry(e_dft)})

print(f"GFN2-xTB: Δε = {butene_xtb.dE:.2f} kJ/mol, ΔH = {butene_xtb.dH:.2f} kJ/mol, ΔS = {butene_xtb.dS:.2f} J/(mol K), ΔG = {butene_xtb.dG:.2f} kJ/mol, K = {butene_xtb.K:.2f}")
print(f"B3LYP-D4: Δε = {butene_dft.dE:.2f} kJ/mol, ΔH = {butene_dft.dH:.2f} kJ/mol, ΔS = {butene_dft.dS:.2f} J/(mol K), ΔG = {butene_dft.dG:.2f} kJ/mol, K = {butene_dft.K:.2f}")

# %%
viz.view(z_result)

# %% [markdown]
# For isomers the cheap method does much better: similar bonds have similar errors,
# and the errors cancel. The warning above comes from the GFN2-xTB calculation of
# the (Z) isomer, whose two softest modes lie below 100 cm⁻¹. Here are the six
# lowest wavenumbers of each isomer with both methods (`[:6]` selects the first six
# entries):

# %%
print("(Z), GFN2-xTB / cm⁻¹:", np.round(z_result.frequencies[:6]))
print("(Z), B3LYP-D4 / cm⁻¹:", np.round(z_dft.frequencies[:6]))
print("(E), GFN2-xTB / cm⁻¹:", np.round(e_result.frequencies[:6]))
print("(E), B3LYP-D4 / cm⁻¹:", np.round(e_dft.frequencies[:6]))

# %% [markdown]
# The lowest modes are methyl torsions. The next cell animates the lowest mode of
# the (Z) isomer.

# %%
viz.view(z_dft, mode=0)

# %% [markdown]
# ### Exercise · Entropy of the softest modes
#
# How much of $\Delta_\mathrm{r}S$ do the four softest modes carry? Use the DFT
# wavenumbers. `thermo.oscillator_entropy(wavenumbers, T)` returns the entropy of
# each harmonic mode per molecule in J/K; `np.sum` adds them, and the factor
# $N_\mathrm{A}$ turns the sum into J/(mol K). The line for the (Z) isomer is written out.

# %%
z_soft = z_dft.frequencies[:4]  # cm⁻¹
e_soft = e_dft.frequencies[:4]  # cm⁻¹

# HINT: `S_soft_E` follows the line for `S_soft_Z`, with the wavenumbers of the (E) isomer.
# HINT: The reaction goes from Z to E: the contribution to $\Delta S$ is product minus reactant.
S_soft_Z = np.sum(thermo.oscillator_entropy(z_soft, T)) * N_A
S_soft_E = np.sum(thermo.oscillator_entropy(e_soft, T)) * N_A  # BLANK
dS_soft = S_soft_E - S_soft_Z  # BLANK

print(f"four softest modes: S(Z) = {S_soft_Z:.2f} J/(mol K), S(E) = {S_soft_E:.2f} J/(mol K)")
print(f"their contribution to ΔS = {dS_soft:.2f} J/(mol K)")
print(f"total ΔS (B3LYP-D4) = {butene_dft.dS:.2f} J/(mol K)")

# %% [markdown]
# **Question.** What does this mean for the reliability of the computed
# $\Delta_\mathrm{r}S$?

# %% [markdown] answer
# The four softest modes carry about $-3$ of the $-4$ J/(mol K). Their wavenumbers
# differ between the isomers because the methyl groups of the (Z) isomer are
# crowded. A reaction entropy of a few J/(mol K) therefore rests on a handful of
# modes whose harmonic description is questionable. Parts 3 and 4 deal with exactly
# these modes.

# %% [markdown]
# ## Exercise · A reaction that changes the number of molecules (optional)
#
# $$\mathrm{N_2 + 3\,H_2 \rightleftharpoons 2\,NH_3}$$
#
# Measured at 298 K: $\Delta_\mathrm{r}H = -91.8$ kJ/mol, $\Delta_\mathrm{r}S = -198.1$ J/(mol K),
# $\Delta_\mathrm{r}G = -32.8$ kJ/mol. The next cell computes the reaction at 1 bar
# with the DFT reference data (`h2_dft` is the hydrogen from above).

# %%
n2_dft = tl.reference.load("nitrogen")
nh3_dft = tl.reference.load("ammonia")

haber_species = {
    "N2": tl.thermochemistry(n2_dft),
    "H2": tl.thermochemistry(h2_dft),
    "NH3": tl.thermochemistry(nh3_dft),
}
haber_1bar = tl.Reaction("N2 + 3 H2 -> 2 NH3", haber_species)
print(haber_1bar)
haber_1bar.table(digits=1)

# %% [markdown]
# **Question.** Which kind of motion is responsible for the large negative
# $\Delta_\mathrm{r}S$?

# %% [markdown] answer
# Translation: four gas molecules become two, and each molecule carries 110 to
# 150 J/(mol K) of translational entropy.

# %% [markdown]
# Evaluate all species at 200 bar instead of 1 bar (`p=` in Pa, see
# `tl.thermochemistry?`) and compare the change of $\Delta_\mathrm{r}G$ with
# $\Delta n\,N k_\mathrm{B}T\ln 200$, where $\Delta n = -2$ is the change in the
# number of molecules. The line for N₂ is written out.

# %%
# HINT: H₂ and NH₃ follow the line for N₂.
# HINT: The change of $\Delta G$ is the difference of the two reactions' `.dG` values, 200 bar minus 1 bar.
n2_200bar = tl.thermochemistry(n2_dft, p=200e5)
h2_200bar = tl.thermochemistry(h2_dft, p=200e5)  # BLANK
nh3_200bar = tl.thermochemistry(nh3_dft, p=200e5)  # BLANK
haber_200bar = tl.Reaction("N2 + 3 H2 -> 2 NH3", {"N2": n2_200bar, "H2": h2_200bar, "NH3": nh3_200bar})
dG_pressure = haber_200bar.dG - haber_1bar.dG  # BLANK
dn_NkT_ln200 = -2 * N_A * K_B * T * np.log(200) / 1000  # kJ/mol

print(f"ΔG at 200 bar = {haber_200bar.dG:.1f} kJ/mol")
print(f"change of ΔG = {dG_pressure:.1f} kJ/mol")
print(f"Δn N k_B T ln 200 = {dn_NkT_ln200:.1f} kJ/mol")

# %% [markdown]
# **Question.** What does this mean for the composition at equilibrium?

# %% [markdown] answer
# With all species at 200 bar, $\Delta_\mathrm{r}G$ drops by
# $2 N k_\mathrm{B}T \ln 200 = 26$ kJ/mol: compression favours the side with fewer
# molecules. The equilibrium constant referred to 1 bar is unchanged; what changes
# is the composition that satisfies it.

# %% [markdown]
# ## What to take away
#
# - $\Delta_\mathrm{r}G$ of a bond-rearranging reaction is decided by the electronic
#   energy. Its error is the largest entry in the budget, also for a standard density
#   functional; only the coupled-cluster energy reaches about 1 kJ/mol here.
# - Thermal contributions are small in reactions and depend little on the method
#   (1 kJ/mol here), which justifies taking the frequencies from a cheaper level.
#   The cheaper geometry changes the electronic energy more: 4 kJ/mol here.
# - $5.7$ kJ/mol are a factor of 10 in $K$. Quantitative equilibrium constants need
#   every contribution to within about 1 kJ/mol.
# - When reactant and product are similar, errors cancel, and the soft modes
#   become the limiting factor.
#
# **To discuss.** For 2-butene the two methods agree within 1 kJ/mol. Is that
# evidence that the result is accurate?

# %% [markdown] answer
# Not by itself. Both calculations share the model: the same rigid-rotor,
# harmonic-oscillator treatment of the same soft methyl torsions. Agreement between
# two electronic-structure methods tests only the electronic energy. Both values
# also lie 0.6 to 1.5 kJ/mol below the measured $-2.9$ kJ/mol.

# %% [markdown]
# ## Going further (open)
#
# - **Four butenes.** Add 1-butene (`C=CCC`) and isobutene (`C=C(C)C`) to the two 2-butenes and compute the equilibrium composition of the mixture at 300 K and at 700 K (GFN2-xTB). Which isomer dominates, and how does the composition shift with temperature? Measurements find isobutene to be the most stable isomer. Which of your numbers would you trust least?
# - **Your own sequence of methods.** For an isomer pair of your choice (HCN and HNC `[C-]#[NH+]`; ethanol and dimethyl ether; acetaldehyde and vinyl alcohol `C=CO`) compare GFN2-xTB with a density functional (`engine="pyscf"`, for example `method="b3lyp-d4/def2-svp"`; a few minutes) and, for the smallest molecules, a CCSD(T) single point (`tl.singlepoint(..., engine="pyscf", method="ccsd(t)/cc-pvtz")`). How large are the differences between the levels?
# - **Pressure and yield.** For the ammonia synthesis, compute the equilibrium mole fraction of NH₃ in a stoichiometric mixture as a function of total pressure at 700 K from your $K$. You need the law of mass action for partial pressures and a root finder (`scipy.optimize.brentq`).

# %% [markdown] answer: Notes on these questions
# Butenes: the 2-butenes and isobutene lie within a few kJ/mol, so the ranking is
# within the error of any cheap method; 1-butene needs its conformers (Part 5), and
# all four have methyl rotors (Part 4).
