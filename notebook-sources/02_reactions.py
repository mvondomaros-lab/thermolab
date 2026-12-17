# %% [markdown]
# # Part 2: Reactions and equilibrium constants
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Predict the equilibrium constant of a reaction from the free energies of its
# molecules. The first attempt will fail badly. You will find out why, and repair it. After this part you can
#
# - compute $\Delta_\mathrm{r}G$ and $K$ of a gas-phase reaction,
# - find out which contribution causes an error,
# - repair a wrong result with as little computing time as possible.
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
# leaves $\Delta\varepsilon_\text{el}$. GFN2-xTB is designed for geometries, frequencies and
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
# In this picture the culprit stands out at once. The other contributions change
# $\Delta_\mathrm{r}G$ by at most 13 kJ/mol each, and they largely cancel.

# %% [markdown]
# ## The repair
#
# ### Density functional theory
#
# The next cell repeats all four molecules, geometry and frequencies included, with density
# functional theory (DFT). It takes about a minute; GFN2-xTB needs a fraction of a second. As
# long as `[*]` stands to the left of the cell, it is running; a number appears when it has
# finished. Start it and read on meanwhile.

# %%
co_dft = tl.optfreq(co, engine="pyscf", method="b3lyp-d4/def2-tzvp")
water_dft = tl.optfreq(water, engine="pyscf", method="b3lyp-d4/def2-tzvp")
co2_dft = tl.optfreq(co2, engine="pyscf", method="b3lyp-d4/def2-tzvp")
h2_dft = tl.optfreq(h2, engine="pyscf", method="b3lyp-d4/def2-tzvp")

# %% [markdown]
# ### While it runs: what do these methods calculate?
#
# All methods of this part answer the same question: what is the electronic energy
# $\varepsilon_\text{el}$ for fixed positions of the nuclei? They differ in what they
# approximate, and in what they cost.
#
# | Method | Idea | Approximation | Time for CO₂ |
# |---|---|---|---|
# | GFN2-xTB | treats only the valence electrons, with a minimal basis set and a simplified (*tight-binding*) energy expression | most terms are replaced by parameters, fitted to geometries, frequencies and interactions between molecules | fraction of a second |
# | DFT | treats all electrons; the energy follows from the electron density | the part of the energy due to exchange and correlation of the electrons is not known exactly; a *functional* approximates it | seconds |
# | CCSD(T) | treats all electrons with a wave function and adds their correlated motion step by step | the series of corrections is cut off; hardly any error remains for small molecules | a minute |
#
# The text `"b3lyp-d4/def2-tzvp"` in the cell above names three choices:
#
# - `b3lyp`: the functional, one of the most widely used in chemistry;
# - `d4`: a correction for the dispersion attraction, which B3LYP lacks;
# - `def2-tzvp`: the *basis set*, the functions from which the orbitals are built. More functions give better orbitals and cost more time.
#
# ThermoLab hands the calculation to the program PySCF.

# %% [markdown] answer: Under the hood: the DFT input
# Without ThermoLab, you would write this for water:
#
# ```python
# from pyscf import dft, gto
# from pyscf.geomopt.geometric_solver import optimize
#
# # elements and starting coordinates in Å, and the basis set
# mol = gto.M(atom="O 0 0 0; H 0.96 0 0; H -0.24 0.93 0", basis="def2-tzvp")
#
# calculation = dft.RKS(mol).density_fit()    # DFT with paired electrons, fast integrals
# calculation.xc = "b3lyp"                    # functional
# calculation.disp = "d4"                     # dispersion correction
# minimum = optimize(calculation)             # moves the nuclei to the minimum
#
# at_minimum = dft.RKS(minimum).density_fit() # the same method again, at the minimum
# at_minimum.xc = "b3lyp"
# at_minimum.disp = "d4"
# energy = at_minimum.kernel()                # electronic energy in Hartree
# hessian = at_minimum.Hessian().kernel()     # second derivatives, for the frequencies
# print(energy)
# ```

# %% [markdown]
# ### Estimate: the error of DFT
#
# GFN2-xTB missed $\Delta_\mathrm{r}G$ by 230 kJ/mol. By how much will DFT miss it? Two facts help:
#
# - For many reactions B3LYP is wrong by 10 to 20 kJ/mol.
# - The error is larger when the bonds in the products are of a different kind than those in the reactants. Which bonds disappear in $\mathrm{CO + H_2O \rightleftharpoons CO_2 + H_2}$, and which are formed?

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

# %% [markdown] answer: How good is DFT here?
# Much better than GFN2-xTB, and still wrong by 36 kJ/mol, or six powers of ten in $K$: B3LYP-D4
# gives $\Delta_\mathrm{r}G = -64.8$ kJ/mol. A triple bond and two O–H bonds are exchanged for two
# double bonds and an H–H bond. The errors for such different bonds do not cancel.

# %% [markdown]
# ### Coupled-cluster theory
#
# CCSD(T) is the reference method of quantum chemistry for small molecules. It is expensive:
# one energy of CO₂, without any optimisation, takes about a minute, and for a molecule twice as
# large about a hundred times longer. These four energies have therefore been calculated beforehand,
# with the large basis set cc-pVQZ and at the B3LYP-D4 geometries from above. `tl.reference.load`
# reads them.

# %% [markdown] answer: Under the hood: the CCSD(T) input
# For water, in PySCF (about ten seconds):
#
# ```python
# from pyscf import cc, gto, scf
#
# # B3LYP-D4 geometry in Å, and the basis set
# mol = gto.M(
#     atom="O -0.0003 0.3893 0; H -0.7648 -0.1958 0; H 0.7652 -0.1945 0",
#     basis="cc-pvqz",
# )
# hartree_fock = scf.RHF(mol).run()              # each electron in the average field of the others
# ccsd = cc.CCSD(hartree_fock, frozen=1).run()   # S, D: correlated motion of electron pairs
# energy = ccsd.e_tot + ccsd.ccsd_t()            # (T): approximate correction for three electrons
# ```
#
# The letters stand for single, double and triple excitations out of the Hartree–Fock orbitals.
# `frozen=1` leaves out the 1s orbital of oxygen, which hardly changes in a reaction. In
# ThermoLab the same calculation is
# `tl.singlepoint(water_dft, engine="pyscf", method="ccsd(t)/cc-pvqz")`.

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
# **Question.** What is the price of taking the frequencies from GFN2-xTB instead of density
# functional theory? The next cell compares everything in $\Delta_\mathrm{r}G$ except the
# electronic energy, and puts this error into the error budget, next to the two errors of the
# electronic energy.

# %%
dG_frequencies = (wgs_xtb.dG - wgs_xtb.dE) - (wgs_dft.dG - wgs_dft.dE)
print(f"thermal part of ΔG, GFN2-xTB minus B3LYP-D4: {dG_frequencies:.1f} kJ/mol")
tl.budget.add("electronic energy: GFN2-xTB instead of CCSD(T)", wgs_xtb.dE - wgs_best.dE)
tl.budget.add("electronic energy: B3LYP-D4 instead of CCSD(T)", wgs_dft.dE - wgs_best.dE)
tl.budget.add("frequencies: GFN2-xTB instead of B3LYP-D4", dG_frequencies)
tl.budget.plot(title="water-gas shift reaction");

# %% [markdown] answer
# About 1 kJ/mol, a factor of 1.5 in $K$. There is some luck in it: the zero-point energies
# of H₂O and H₂ are lower by 3 and 4 kJ/mol than with B3LYP-D4, but one is a reactant and the other a product, so
# most of the error cancels.

# %% [markdown]
# ## How accurate is accurate enough?
#
# An error of 5.7 kJ/mol in $\Delta_\mathrm{r}G$ changes $K$ by a factor of 10 at 298 K. Even
# a good density functional is often wrong by 10 kJ/mol. By which factor does an error of
# 10 kJ/mol change $K$? Estimate first.

# %%
my_estimate = None  # the factor, larger than 1
tl.estimate("change of K by 10 kJ/mol", my_estimate, np.exp(10000 / (R * T)), tolerance=15)

# %% [markdown] answer: How to estimate it
# 10 kJ/mol is a little less than twice 5.7 kJ/mol, so the factor is a little less than $10 \times 10 = 100$:
# it is 56. Errors in $\Delta_\mathrm{r}G$ add up, factors in $K$ multiply.

# %% [markdown]
# ## Where does the equilibrium change sides?
#
# The purpose of the reaction is hydrogen. At room temperature the equilibrium is favourable: with
# $K \approx 10^5$ it lies almost completely on the side of the products CO₂ and H₂. But the
# reaction is then far too slow, so a plant has to heat the gas. The reaction is exothermic,
# $\Delta_\mathrm{r}H = -41$ kJ/mol: heating shifts the equilibrium back towards CO and H₂O.
#
# **How hot may the gas become before the reactants dominate?** The limit is the temperature at
# which $K = 1$, the *crossover temperature*.
#
# To find it, you need $K$ at any temperature. The next cell defines two *functions* for this, each
# with several lines under one name. `def` starts a function, the indented lines belong to it, and
# `return` hands back the result.
#
# - `wgs_at(T)` is the reaction at the temperature `T`; `wgs_at(500).K` is the equilibrium constant at 500 K.
# - `converted(K)` is the percentage of CO that has reacted at equilibrium.
#
# The second one follows from the law of mass action. If one mole each of CO and H₂O is fed in and the fraction $x$ reacts, then
# $K = x^2/(1-x)^2$, so $x = \sqrt{K}/(1+\sqrt{K})$.

# %%
def wgs_at(T):
    """The water-gas shift reaction at the temperature T, with CCSD(T) energies."""
    species = {
        "CO": tl.thermochemistry(co_result, energy=co_cc.energy, T=T),
        "H2O": tl.thermochemistry(water_result, energy=water_cc.energy, T=T),
        "CO2": tl.thermochemistry(co2_result, energy=co2_cc.energy, T=T),
        "H2": tl.thermochemistry(h2_result, energy=h2_cc.energy, T=T),
    }
    return tl.Reaction("CO + H2O -> CO2 + H2", species)


def converted(K):
    """Percentage of CO that has reacted at equilibrium."""
    return 100 * np.sqrt(K) / (1 + np.sqrt(K))


for temperature in [298.15, 400, 500]:
    K = wgs_at(temperature).K
    print(f"T = {temperature:.0f} K: K = {K:9.1f}, {converted(K):.1f} % of the CO converted")

# %% [markdown]
# $K$ falls quickly, but at 500 K it is still far above 1.
#
# ### Exercise: The crossover temperature
#
# A first guess can be calculated directly; afterwards you refine it.
#
# 1. $K = 1$ means $\Delta_\mathrm{r}G = 0$, and $\Delta_\mathrm{r}G = \Delta_\mathrm{r}H - T\Delta_\mathrm{r}S$. Solve this for $T$. Use the values at 298 K, `wgs_best.dH` (in kJ/mol) and `wgs_best.dS` (in J/(mol K)). The result is a first guess, because both change somewhat with temperature.
# 2. Test the guess: compute $K$ at this temperature with the function `wgs_at`. A perfect guess would give 1.

# %%
# HINT: From $\Delta H - T\Delta S = 0$ follows $T = \Delta H/\Delta S$. $\Delta H$ is in kJ/mol and $\Delta S$ in J/(mol K): multiply $\Delta H$ by 1000. A guess of about 1 K means that this factor is missing.
# HINT: The second line calls the function with your first guess, as `wgs_at(500).K` does with 500 K.
T_guess = wgs_best.dH * 1000 / wgs_best.dS  # BLANK
print(f"first guess: T = {T_guess:.0f} K")

K_guess = wgs_at(T_guess).K  # BLANK
print(f"there K = {K_guess:.2f}")

# %% [markdown]
# The guess is close, but $K$ is not yet 1. **Find the crossover temperature:** change `T_try` and run the
# cell again until $K = 1.00$.

# %%
T_try = 1010.0  # K: change this value and run the cell again
K_try = wgs_at(T_try).K
print(f"T = {T_try:.0f} K: K = {K_try:.2f}, {converted(K_try):.0f} % of the CO converted")

# %% [markdown] answer: What is the crossover temperature, and how good is it?
# About 1150 K; measured, it is about 1100 K. Half of the CO is converted there. The first guess
# is 140 K too low, because $\Delta_\mathrm{r}H$ and $\Delta_\mathrm{r}S$ change with temperature. An
# error in the electronic energy shifts this temperature much further: with the B3LYP-D4 energies
# the same calculation gives about 2600 K.

# %% [markdown]
# The next cell draws the converted percentage of CO against the temperature. You do not need to
# understand its code.

# %%
temperatures = np.linspace(300, 2000, 35)  # K
percentages = [converted(wgs_at(T).K) for T in temperatures]

fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
ax.plot(temperatures, percentages)
ax.axhline(50, color="0.5", lw=0.8)
ax.set_ylim(0, 102)
ax.set_xlabel("T / K")
ax.set_ylabel("CO converted at equilibrium / %");

# %% [markdown]
# **Question.** Plants run the reaction in two stages with two catalysts, the first at about 700 K,
# the second at about 500 K. Read both percentages off the picture. Why two stages?

# %% [markdown] answer
# At 700 K 77 % of the CO is converted at equilibrium, at 500 K 93 %. The equilibrium fixes the highest
# possible conversion, the kinetics how long it takes to get there. The hot stage is fast and converts most
# of the CO; the cooler one is slower, but its equilibrium lies further on the side of the products. Both
# stages stay far below the crossover temperature.
# (Plants also add more steam than needed, which shifts the equilibrium further.)

# %% [markdown]
# ## Two isomers: 2-butene
#
# $$(Z)\text{-2-butene} \rightleftharpoons (E)\text{-2-butene}$$
#
# Both isomers have the same bonds; in (Z) the two methyl groups are on the same side of the
# double bond, in (E) on opposite sides. SMILES describes the sides with `/` and `\`. The `r` before
# the quotes makes Python read the backslash as it is written.
#
# Which isomer is more stable, and by how much? Compare the two structures in the menu.

# %%
z_butene = tl.Molecule.from_smiles(r"C/C=C\C", name="(Z)-2-butene")
e_butene = tl.Molecule.from_smiles("C/C=C/C", name="(E)-2-butene")
z_result = tl.optfreq(z_butene)
e_result = tl.optfreq(e_butene)
z_thermo = tl.thermochemistry(z_result)
e_thermo = tl.thermochemistry(e_result)
viz.view({"(Z)-2-butene": z_result, "(E)-2-butene": e_result})

# %% [markdown]
# ### Exercise: The equilibrium mixture
#
# What percentage of the molecules is (E) at 298 K?
#
# 1. Write your estimate, a number between 0 and 100, in place of `None`.
# 2. Build the reaction from `z_thermo` and `e_thermo`. For a reaction of A to B, the line would be `tl.Reaction("A -> B", {"A": a_thermo, "B": b_thermo})`.
# 3. Compute the percentage of (E) from $K = x_E/(1 - x_E)$.

# %%
my_estimate = None  # percentage of (E), between 0 and 100

# HINT: Replace A by Z and B by E, in the equation and in the curly braces.
# HINT: Solve $K = x_E/(1 - x_E)$ for $x_E$: the result is $K/(1 + K)$. $K$ is `butene.K`. Multiply by 100.
butene = tl.Reaction("Z -> E", {"Z": z_thermo, "E": e_thermo})  # BLANK
percentage_E = 100 * butene.K / (1 + butene.K)  # BLANK

tl.estimate("percentage of (E)-2-butene", my_estimate, percentage_E, "%")

# %% [markdown] answer: Comparison with the measurement
# GFN2-xTB gives $\Delta_\mathrm{r}G = -4.4$ kJ/mol, or 85.5 % (E). Measured are $-2.9$ kJ/mol, or
# 76 % (E): the two methyl groups on the same side of (Z) come too close to each other.

# %% [markdown]
# GFN2-xTB missed the water-gas shift reaction by 230 kJ/mol. Here it misses the measured
# $\Delta_\mathrm{r}G$ by only 1.5 kJ/mol.
#
# **Question.** Why does the same method work so much better here?

# %% [markdown] answer
# Both isomers have the same bonds, so the errors of the electronic energy are nearly the
# same on both sides and cancel. A method can be poor for energies and still good for
# differences between similar molecules.

# %% [markdown]
# With the electronic energy under control, another problem appears. Look at the vibrations of
# (Z)-2-butene, above all at the first one:

# %%
viz.modes(z_result)

# %% [markdown]
# Is mode 0 a vibration at all? The methyl groups turn, and the harmonic oscillator is a
# doubtful model for that. Modes with a low wavenumber, called *soft* modes, contribute much
# entropy. Parts 3 and 4 are about them.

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
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### Four butenes
#
# Add 1-butene (`C=CCC`) and isobutene (`C=C(C)C`) to the two 2-butenes and compute the composition
# of the equilibrium mixture at 300 K and at 700 K with GFN2-xTB. Which isomer dominates, and how
# does the composition change with temperature?

# %% [markdown] answer: Notes: Four butenes
# **Start.** Set `T = 300`, later `T = 700`. The loop takes the best structure of each isomer and
# collects the four values of $G$; the fractions are Boltzmann factors divided by their sum:
#
# ```python
# G = []
# for smiles in ["C=C(C)C", "C/C=C/C", r"C/C=C\C", "C=CCC"]:
#     best = tl.conformers(tl.Molecule.from_smiles(smiles)).lowest
#     G.append(tl.thermochemistry(tl.optfreq(best), T=T).G)
# G = np.array(G)  # kJ/mol
# factors = np.exp(-(G - G.min()) * 1000 / (R * T))
# print(100 * factors / factors.sum())
# ```
#
# **Result** in percent:
#
# | $T$ / K | isobutene | (E)-2-butene | (Z)-2-butene | 1-butene |
# |---|---|---|---|---|
# | 300 | 77 | 20 | 3 | 0 |
# | 700 | 51 | 26 | 21 | 2 |
#
# **Explanation.** Isobutene has the lowest energy, as measurements confirm. Heating makes the
# mixture more even, because energy differences count less compared with $k_\mathrm{B}T$. The numbers
# themselves are uncertain: isobutene and (E)-2-butene differ by only 3 kJ/mol, which is less than
# the error of the method. All four have methyl groups that turn (Part 4), and 1-butene has several
# conformers (Part 5).

# %% [markdown]
# ### Comparing methods
#
# Take a pair of isomers and compare GFN2-xTB, DFT and CCSD(T): hydrogen cyanide (`C#N`) and
# isocyanide (`[C-]#[NH+]`), ethanol (`CCO`) and dimethyl ether (`COC`), or acetaldehyde (`CC=O`)
# and vinyl alcohol (`C=CO`). How far apart are the methods? Which pair is the easiest?

# %% [markdown] answer: Notes: Comparing methods
# **Start.** DFT with a small basis set:
# `tl.optfreq(molecule, engine="pyscf", method="b3lyp-d4/def2-svp")`. Then the CCSD(T) energy at
# this geometry: `tl.singlepoint(dft_result, engine="pyscf", method="ccsd(t)/cc-pvtz")`. HCN takes
# seconds, the other pairs several minutes.
#
# **Result.** Difference of the electronic energies, second minus first isomer, in kJ/mol:
#
# | Pair | GFN2-xTB | B3LYP-D4/def2-SVP | CCSD(T)/cc-pVTZ |
# |---|---|---|---|
# | HCN → HNC | 84 | 57 | 62 |
# | ethanol → dimethyl ether | 15 | 37 | 50 |
# | acetaldehyde → vinyl alcohol | 39 | 54 | 48 |
#
# **Explanation.** All methods agree on the more stable isomer. GFN2-xTB misses CCSD(T) by 9 to
# 34 kJ/mol, DFT with the small basis set by 5 to 13 kJ/mol. All three pairs exchange bonds of
# different kinds, for example C–C and O–H for C–O and C–H. Compare with the 2-butenes, where all
# bonds are the same and GFN2-xTB is within 2 kJ/mol of the measurement.

# %% [markdown]
# ### Pressure and yield
#
# Ammonia plants work at about 700 K and 200 bar. Compute the mole fraction of NH₃ at equilibrium
# at 700 K for pressures from 1 to 1000 bar, starting from N₂ and H₂ in the ratio 1 : 3.

# %% [markdown] answer: Notes: Pressure and yield
# **Start.** If $x$ is the mole fraction of NH₃, then N₂ has $(1-x)/4$ and H₂ $3(1-x)/4$. With the
# pressure $p$ in bar the law of mass action reads
#
# $$K = \frac{(x\,p)^2}{\frac{1-x}{4}\,p\,\left(\frac{3(1-x)}{4}\,p\right)^3} .$$
#
# $K$ at 700 K comes from a function such as `ammonia_at`, with `T=700` in each
# `tl.thermochemistry`. `scipy.optimize.brentq(f, 1e-9, 1 - 1e-9)` finds the $x$ at which a function
# `f(x)` is zero; take the right-hand side minus $K$.
#
# **Result.** $K = 3.0\times10^{-5}$ with the density functional data, and
#
# | $p$ / bar | 1 | 10 | 100 | 200 | 300 | 1000 |
# |---|---|---|---|---|---|---|
# | NH₃ / % | 0.2 | 1.7 | 13 | 22 | 28 | 48 |
#
# The tabulated $K$ is about $9\times10^{-5}$, so the true percentages are higher.
#
# **Explanation.** Four molecules become two, so pressure favours ammonia. At 298 K
# $K$ would be about $5\times10^4$, but the reaction is too slow there, the same conflict as for
# the water-gas shift reaction. Plants remove the ammonia and feed the remaining gas back in.
