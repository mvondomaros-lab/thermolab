# %% [markdown]
# # Part 2: Reactions and equilibrium constants
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Predict the equilibrium constant of a reaction from the free energies of its
# molecules. The first attempt will fail by 40 powers of ten. You will find out why, and
# repair it. After this part you can
#
# - compute $\Delta_\mathrm{r}G$ and $K$ of a gas-phase reaction,
# - find out which contribution causes an error,
# - combine an accurate electronic energy with cheap thermal contributions.
#
# In equilibrium the chemical potentials balance, $\sum_a \nu_a \mu_a = 0$, which gives
#
# $$\Delta_\mathrm{r}G = \sum_a \nu_a G_a,\qquad K = \exp\!\left(-\frac{\Delta_\mathrm{r}G}{N k_\mathrm{B}T}\right),$$
#
# with stoichiometric coefficients $\nu_a$ (negative for reactants) and each $G_a$
# at 1 bar. The first cell loads NumPy, ThermoLab with its picture module `viz`,
# matplotlib for plots, and constants.

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import K_B, N_A, R

T = 298.15  # K

# %% [markdown]
# ## The water-gas shift reaction
#
# $$\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}$$
#
# Industry makes hydrogen with this reaction, and you evaluated it from tabulated data in
# the exercises of the lecture. Measured at 298 K: $\Delta_\mathrm{r}G = -28.6$ kJ/mol.
#
# Two of the SMILES look unusual:
#
# - Carbon monoxide is `[C-]#[O+]`. The obvious string `CO` is already taken: missing hydrogen atoms are added, so `CO` is methanol, CH₃–OH. Square brackets switch this off; they write an atom exactly as it is, here with the formal charges of the triple bond `#`.
# - Hydrogen is `[HH]`: in H₂ there is no heavy atom to which hydrogen could be added, so both atoms are written in brackets.

# %%
co = tl.Molecule.from_smiles("[C-]#[O+]", name="CO")
water = tl.Molecule.from_smiles("O", name="H2O")
co2 = tl.Molecule.from_smiles("O=C=O", name="CO2")
h2 = tl.Molecule.from_smiles("[HH]", name="H2")

co_result = tl.optfreq(co)
water_result = tl.optfreq(water)
co2_result = tl.optfreq(co2)
h2_result = tl.optfreq(h2)

co_xtb = tl.thermochemistry(co_result)
water_xtb = tl.thermochemistry(water_result)
co2_xtb = tl.thermochemistry(co2_result)
h2_xtb = tl.thermochemistry(h2_result)

# %% [markdown]
# ### Exercise: From $G$ to $K$
#
# Compute $\Delta_\mathrm{r}G$ from the four values `co_xtb.G`, `water_xtb.G`, `co2_xtb.G` and
# `h2_xtb.G` (in kJ/mol), and then $K$. The exponential function is `np.exp`. `R` is
# $N_\mathrm{A}k_\mathrm{B}$ in J/(mol K), so $\Delta_\mathrm{r}G$ has to be
# converted to J/mol.

# %%
# HINT: Products minus reactants: add the $G$ of CO₂ and H₂, subtract those of CO and H₂O.
# HINT: The exponent is minus `dG_xtb`, times 1000, divided by `(R * T)`. The result looks absurd: $\Delta_\mathrm{r}G$ is about $-260$ kJ/mol, and $K$ has 46 digits.
dG_xtb = co2_xtb.G + h2_xtb.G - co_xtb.G - water_xtb.G  # BLANK
K_xtb = np.exp(-dG_xtb * 1000 / (R * T))  # BLANK

print(f"GFN2-xTB: ΔG = {dG_xtb:.1f} kJ/mol, K = {K_xtb:.1e}")
print(f"measured: ΔG = -28.6 kJ/mol, K = {np.exp(28600 / (R * T)):.1e}")

# %% [markdown]
# The calculation is wrong by 230 kJ/mol. Start with one mole each of CO and H₂O: according
# to this $K$, about ten *molecules* of CO would be left at equilibrium. According to
# the measurement it is 0.3 %, more than $10^{21}$ molecules.
#
# ### Exercise: Find the culprit
#
# $G$ is put together from the electronic energy, the zero-point energies and the thermal
# motion. Which one do you suspect? Compute the change of three quantities in
# the reaction: the electronic energy (`.E_el`), the zero-point energy (`.ZPE`) and the
# entropy (`.S`). The measured reaction entropy is $-42.0$ J/(mol K).

# %%
# HINT: The pattern is that of `dG_xtb`: products minus reactants, with `.ZPE` or `.S` in place of `.G`.
dE_xtb = co2_xtb.E_el + h2_xtb.E_el - co_xtb.E_el - water_xtb.E_el
dZPE_xtb = co2_xtb.ZPE + h2_xtb.ZPE - co_xtb.ZPE - water_xtb.ZPE  # BLANK
dS_xtb = co2_xtb.S + h2_xtb.S - co_xtb.S - water_xtb.S  # BLANK

print(f"electronic energy: {dE_xtb:7.1f} kJ/mol")
print(f"zero-point energy: {dZPE_xtb:7.1f} kJ/mol")
print(f"entropy:           {dS_xtb:7.1f} J/(mol K), so -TΔS = {-T * dS_xtb / 1000:.1f} kJ/mol")

# %% [markdown]
# **Question.** Which one is the culprit?

# %% [markdown] answer
# The electronic energy. The entropy agrees with the measurement within 2 J/(mol K). The
# zero-point energy changes by only $-12.5$ kJ/mol in total, so it cannot be wrong by 230. That
# leaves $\Delta\varepsilon_\text{el}$: GFN2-xTB is designed for geometries, frequencies and
# interactions between molecules, not for reactions that break a triple bond.

# %% [markdown]
# ### The same sum for every contribution
#
# `tl.Reaction` forms "products minus reactants" for all contributions at once. It needs
# the reaction equation and, in curly braces, the thermochemistry that belongs to each
# name in the equation.

# %%
wgs_xtb = tl.Reaction("CO + H2O -> CO2 + H2", {"CO": co_xtb, "H2O": water_xtb, "CO2": co2_xtb, "H2": h2_xtb})
print(wgs_xtb)
viz.contributions(wgs_xtb, electronic=True);

# %% [markdown]
# The picture shows the culprit at once. Zero-point energy, translation and rotation change
# $\Delta_\mathrm{r}G$ by 5 to 13 kJ/mol each, and they largely cancel.

# %% [markdown]
# ## Better electronic energies
#
# ### Density functional theory
#
# The functional B3LYP-D4 with the basis set def2-TZVP is a standard choice in
# computational chemistry. The options `engine` (which program) and `method` select it. The
# next cell repeats all four molecules, geometry and frequencies included. It takes about a
# minute; GFN2-xTB needs a fraction of a second.
#
# While it runs: will density functional theory be good enough? Write down which error in
# $\Delta_\mathrm{r}G$ you expect, in kJ/mol.

# %%
co_dft = tl.optfreq(co, engine="pyscf", method="b3lyp-d4/def2-tzvp")
water_dft = tl.optfreq(water, engine="pyscf", method="b3lyp-d4/def2-tzvp")
co2_dft = tl.optfreq(co2, engine="pyscf", method="b3lyp-d4/def2-tzvp")
h2_dft = tl.optfreq(h2, engine="pyscf", method="b3lyp-d4/def2-tzvp")

# %%
wgs_dft = tl.Reaction(
    "CO + H2O -> CO2 + H2",
    {
        "CO": tl.thermochemistry(co_dft),
        "H2O": tl.thermochemistry(water_dft),
        "CO2": tl.thermochemistry(co2_dft),
        "H2": tl.thermochemistry(h2_dft),
    },
)
my_estimate = None  # kJ/mol, the error of ΔG without its sign
tl.estimate("error of B3LYP-D4 in ΔG", my_estimate, abs(wgs_dft.dG - (-28.6)), "kJ/mol", tolerance=8)

# %% [markdown]
# Much better, and still wrong by 36 kJ/mol, or six powers of ten in $K$. In this reaction a
# triple bond is exchanged for double bonds, and the errors for such different bonds do not
# cancel.
#
# ### Coupled-cluster theory
#
# CCSD(T) is the reference method of quantum chemistry for small molecules. It is expensive:
# one energy of CO₂, without any optimisation, takes about a minute, and for a molecule twice as
# large about a hundred times longer. These four energies have therefore been calculated beforehand;
# `tl.reference.load` reads them. They belong
# to the B3LYP-D4 geometries from above.

# %%
co_cc = tl.reference.load("carbon monoxide", "ccsd(t)/cc-pvqz")
water_cc = tl.reference.load("water", "ccsd(t)/cc-pvqz")
co2_cc = tl.reference.load("carbon dioxide", "ccsd(t)/cc-pvqz")
h2_cc = tl.reference.load("hydrogen", "ccsd(t)/cc-pvqz")

# %% [markdown]
# ### Exercise: The best of both
#
# GFN2-xTB gives good entropies and zero-point energies in a fraction of a second. CCSD(T)
# gives good electronic energies. Combine them. The option `energy=` of `tl.thermochemistry`
# replaces the electronic energy of a calculation by another one. The line for CO is
# written out.

# %%
# HINT: Follow the line for CO: the GFN2-xTB result of the molecule, then `energy=` with the energy of its CCSD(T) calculation.
# HINT: The GFN2-xTB results are `water_result`, `co2_result` and `h2_result`; the CCSD(T) energies are `water_cc.energy` and so on.
co_best = tl.thermochemistry(co_result, energy=co_cc.energy)
water_best = tl.thermochemistry(water_result, energy=water_cc.energy)  # BLANK
co2_best = tl.thermochemistry(co2_result, energy=co2_cc.energy)  # BLANK
h2_best = tl.thermochemistry(h2_result, energy=h2_cc.energy)  # BLANK

wgs_best = tl.Reaction("CO + H2O -> CO2 + H2", {"CO": co_best, "H2O": water_best, "CO2": co2_best, "H2": h2_best})
print(f"ΔG = {wgs_best.dG:.1f} kJ/mol, K = {wgs_best.K:.1e}")
print(f"measured: ΔG = -28.6 kJ/mol, K = {np.exp(28600 / (R * T)):.1e}")

# %% [markdown]
# The error has fallen from 230 kJ/mol to less than 1 kJ/mol, although the frequencies come
# from the cheapest method. This division of labour is standard practice:
#
# > frequencies from a cheap method, electronic energy from the best method you can afford,
# > at a good geometry.
#
# The geometry matters: at the GFN2-xTB geometries, the CCSD(T) energies would raise
# $\Delta_\mathrm{r}G$ by 5.5 kJ/mol, because the C=O and H–H bonds have slightly wrong lengths.
#
# The two errors in the electronic energy go into the error budget.

# %%
tl.budget.add("electronic energy: GFN2-xTB instead of CCSD(T)", wgs_xtb.dE - wgs_best.dE, "water-gas shift", part=2)
tl.budget.add("electronic energy: B3LYP-D4 instead of CCSD(T)", wgs_dft.dE - wgs_best.dE, "water-gas shift", part=2)
tl.budget.plot();

# %% [markdown]
# **Question.** What is the price of taking the frequencies from GFN2-xTB instead of density
# functional theory? The next cell compares everything in $\Delta_\mathrm{r}G$ except the
# electronic energy.

# %%
dG_frequencies = (wgs_xtb.dG - wgs_xtb.dE) - (wgs_dft.dG - wgs_dft.dE)
print(f"thermal part of ΔG, GFN2-xTB minus B3LYP-D4: {dG_frequencies:.1f} kJ/mol")
tl.budget.add("frequencies: GFN2-xTB instead of B3LYP-D4", dG_frequencies, "water-gas shift", part=2)

# %% [markdown] answer
# About 1 kJ/mol, a factor of 1.5 in $K$. There is some luck in it: the zero-point energies
# of H₂O and H₂ are too low by 3 and 4 kJ/mol, but one is a reactant and the other a product, so
# most of the error cancels.

# %% [markdown]
# ## How accurate is accurate enough?
#
# An error of 5.7 kJ/mol in $\Delta_\mathrm{r}G$ changes $K$ by a factor of 10 at 298 K. Even
# a good density functional is often wrong by 10 kJ/mol, and here it was 36. By which factor does an
# error of 10 kJ/mol change $K$?
# Estimate first.

# %%
my_estimate = None  # the factor, larger than 1
tl.estimate("change of K by 10 kJ/mol", my_estimate, np.exp(10000 / (R * T)), tolerance=15)

# %% [markdown] answer: How to estimate it
# 10 kJ/mol is a little less than twice 5.7 kJ/mol, so the factor is a little less than $10 \times 10 = 100$:
# it is 56. Errors in $\Delta_\mathrm{r}G$ add up, factors in $K$ multiply.

# %% [markdown]
# ## Temperature
#
# The reaction gives off heat, so high temperature drives it back. At which temperature is
# $K = 1$?
#
# ### Exercise: Turning point
#
# $K = 1$ means $\Delta_\mathrm{r}G = \Delta_\mathrm{r}H - T\Delta_\mathrm{r}S = 0$. If
# $\Delta_\mathrm{r}H$ and $\Delta_\mathrm{r}S$ did not depend on temperature, their values
# at 298 K would already give the answer. Compute this first guess from `wgs_best.dH` (kJ/mol)
# and `wgs_best.dS` (J/(mol K)), and then $K$ at this temperature.
#
# For $K$ at any temperature, the cell defines a *function*: several lines under one name.
# `def wgs_at(T):` starts it, the indented lines belong to it, and `return` hands back the
# result. `wgs_at(500).K` is the equilibrium constant at 500 K.

# %%
def wgs_at(T):
    species = {
        "CO": tl.thermochemistry(co_result, energy=co_cc.energy, T=T),
        "H2O": tl.thermochemistry(water_result, energy=water_cc.energy, T=T),
        "CO2": tl.thermochemistry(co2_result, energy=co2_cc.energy, T=T),
        "H2": tl.thermochemistry(h2_result, energy=h2_cc.energy, T=T),
    }
    return tl.Reaction("CO + H2O -> CO2 + H2", species)


# HINT: Solve $\Delta H - T\Delta S = 0$ for $T$. $\Delta H$ is in kJ/mol and $\Delta S$ in J/(mol K): multiply $\Delta H$ by 1000.
# HINT: The second line calls the function with your first guess, as `wgs_at(500).K` does with 500 K.
T_guess = wgs_best.dH * 1000 / wgs_best.dS  # BLANK
K_guess = wgs_at(T_guess).K  # BLANK

print(f"first guess: T = {T_guess:.0f} K, where K = {K_guess:.2f}")

# %% [markdown]
# Not quite 1. Find the true turning point: change `T_try` until $K = 1.00$.

# %%
T_try = 1000.0  # K: change this value and run the cell again
print(f"T = {T_try:.0f} K: K = {wgs_at(T_try).K:.2f}")

# %% [markdown]
# The next cell uses the function to draw $\ln K$ against the temperature. You do not need to
# understand its code. The dotted line marks the measured turning point, about 1100 K.

# %%
temperatures = np.linspace(300, 2000, 35)  # K
lnK = [wgs_at(T).lnK for T in temperatures]

fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
ax.plot(temperatures, lnK)
ax.axhline(0, color="0.5", lw=0.8)
ax.axvline(1100, color="0.5", lw=0.8, ls=":")
ax.set_xlabel("T / K")
ax.set_ylabel("ln K");

# %% [markdown] answer: Where is the turning point, and how good is it?
# At about 1150 K; measured, it is about 1100 K. The first guess is 140 K too low, because
# $\Delta_\mathrm{r}H$ and $\Delta_\mathrm{r}S$ change with temperature. An error in the electronic energy moves the
# turning point much further: with the B3LYP-D4 energies the same calculation gives about 2600 K.

# %% [markdown]
# **Question.** At room temperature the equilibrium lies almost completely on the side of
# the products. Why does no plant run the reaction there?

# %% [markdown] answer
# Because it is far too slow. Thermodynamics fixes where the equilibrium lies,
# kinetics how long it takes to get there. Plants therefore use two catalytic stages: a
# hot one, which is fast, and a cooler one with the better equilibrium.

# %% [markdown]
# ## Two isomers: 2-butene
#
# $$(Z)\text{-2-butene} \rightleftharpoons (E)\text{-2-butene}$$
#
# Both isomers have the same bonds; in (Z) the two methyl groups are on the same side of the
# double bond, in (E) on opposite sides. SMILES describes the sides with `/` and `\`. The `r` before
# the quotes makes Python read the backslash as it is written.
#
# Which isomer is more stable? Look at the structure of (Z), and write down your guess for
# the share of (E) in the equilibrium mixture at 298 K.

# %%
z_butene = tl.Molecule.from_smiles(r"C/C=C\C", name="(Z)-2-butene")
e_butene = tl.Molecule.from_smiles("C/C=C/C", name="(E)-2-butene")
z_result = tl.optfreq(z_butene)
e_result = tl.optfreq(e_butene)
z_thermo = tl.thermochemistry(z_result)
e_thermo = tl.thermochemistry(e_result)
viz.view(z_result)

# %%
my_estimate = None  # per cent of (E), between 0 and 100

# %% [markdown]
# ### Exercise: The share of (E)
#
# Build the reaction from `z_thermo` and `e_thermo`. For a reaction of A to B, the line would be
# `tl.Reaction("A -> B", {"A": a_thermo, "B": b_thermo})`. Then compute the share of (E) in
# per cent from $K = x_E/(1 - x_E)$.

# %%
# HINT: Replace A by Z and B by E, in the equation and in the curly braces.
# HINT: Solve $K = x_E/(1 - x_E)$ for $x_E$: the result is $K/(1 + K)$. $K$ is `butene.K`. Multiply by 100.
butene = tl.Reaction("Z -> E", {"Z": z_thermo, "E": e_thermo})  # BLANK
share_E = 100 * butene.K / (1 + butene.K)  # BLANK

tl.estimate("share of (E)-2-butene", my_estimate, share_E, "%")

# %% [markdown]
# Measured: $\Delta_\mathrm{r}G = -2.9$ kJ/mol, which is 76 % (E). GFN2-xTB missed the water-gas
# shift reaction by 230 kJ/mol, and here it misses by 1.5 kJ/mol: it gives $-4.4$ kJ/mol, or 85.5 % (E).
#
# **Question.** Why does the same method work so much better here?

# %% [markdown] answer
# Both isomers have the same bonds, so the errors of the electronic energy are nearly the
# same on both sides and cancel. A method can be poor for energies and still good for
# differences between similar molecules.

# %% [markdown]
# With the electronic energy under control, another problem appears. Look at the softest
# vibration of (Z)-2-butene:

# %%
print(f"{z_result.frequencies[0]:.0f} cm⁻¹")
viz.view(z_result, mode=0)

# %% [markdown]
# Is this a vibration at all? The methyl groups turn, and the harmonic oscillator is a
# doubtful model for that. Soft modes carry much entropy, and Parts 3 and 4 are about them.

# %% [markdown]
# ### Exercise: Pressure (optional)
#
# $$\mathrm{N_2 + 3\,H_2 \rightleftharpoons 2\,NH_3}$$
#
# Ammonia plants work at about 200 bar. The function `ammonia_at(p)` evaluates the
# reaction with density functional results at the pressure `p` in Pa. How much does
# $\Delta_\mathrm{r}G$ change from 1 bar to 200 bar, and which formula gives the same number?

# %%
n2_dft = tl.reference.load("nitrogen")
nh3_dft = tl.reference.load("ammonia")


# HINT: 1 bar is `1e5` Pa and 200 bar are `200e5` Pa. The free energy of a reaction is `.dG`.
# HINT: Four gas molecules become two. Each molecule lost saves $N k_\mathrm{B}T\ln 200$ of compression.
def ammonia_at(p):
    n2_p = tl.thermochemistry(n2_dft, p=p)
    h2_p = tl.thermochemistry(h2_dft, p=p)
    nh3_p = tl.thermochemistry(nh3_dft, p=p)
    return tl.Reaction("N2 + 3 H2 -> 2 NH3", {"N2": n2_p, "H2": h2_p, "NH3": nh3_p})


dG_pressure = ammonia_at(200e5).dG - ammonia_at(1e5).dG  # BLANK
formula = -2 * N_A * K_B * T * np.log(200) / 1000  # BLANK

print(f"change of ΔG: {dG_pressure:.1f} kJ/mol; formula: {formula:.1f} kJ/mol")

# %% [markdown]
# ### Exercise: Van 't Hoff (optional)
#
# The slope of $\ln K$ against $1/T$ gives the reaction enthalpy:
#
# $$\frac{\mathrm{d}\ln K}{\mathrm{d}(1/T)} = -\frac{\Delta_\mathrm{r}H}{N k_\mathrm{B}}.$$
#
# Determine $\Delta_\mathrm{r}H$ of the water-gas shift reaction at 300 K from $\ln K$ at 295 K and
# 305 K, with your function `wgs_at`. Measured: $-41.2$ kJ/mol.

# %%
# HINT: The slope is the difference of the two $\ln K$, divided by the difference of the two $1/T$. $\ln K$ at 305 K is `wgs_at(305).lnK`.
# HINT: $\Delta_\mathrm{r}H$ is minus `R` times the slope, in J/mol; divide by 1000.
slope = (wgs_at(305).lnK - wgs_at(295).lnK) / (1 / 305 - 1 / 295)  # BLANK
dH_slope = -R * slope / 1000  # BLANK

print(f"from the slope: ΔH = {dH_slope:.1f} kJ/mol")
print(f"directly:       ΔH = {wgs_at(300).dH:.1f} kJ/mol")

# %% [markdown]
# ## What to take away
#
# - In a reaction that exchanges different bonds, the electronic energy decides, and its
#   error is by far the largest.
# - Zero-point energy and entropy depend little on the method: take them from a cheap one and the
#   electronic energy from the best one you can afford.
# - 5.7 kJ/mol is a factor of 10 in $K$ at 298 K.
# - When reactant and product are similar, errors cancel. Then soft vibrations limit the
#   accuracy.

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
