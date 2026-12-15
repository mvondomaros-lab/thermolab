# %% [markdown]
# # Part 5: The entropy of hexane
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Compute the entropy of n-hexane, compare it with the measurement, and find
# out what the calculation misses. After this part you can
#
# - compute the populations and the free energy of a conformer ensemble,
# - explain what mirror images and symmetry numbers do to the populations,
# - estimate the error of describing a flexible molecule by one structure.
#
# The first cell loads NumPy, ThermoLab with its picture module `viz`, and
# `R` $= N_\mathrm{A}k_\mathrm{B}$ for values per mole.

# %%
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import R

T = 298.15  # K

# %% [markdown]
# ## One structure
#
# Hexane, CH₃–(CH₂)₄–CH₃, is a chain of six carbon atoms. The measured entropy of the gas
# at 298 K and 1 bar is 388.8 J/(mol K). Compute it as in Part 1, from the best structure.
# `tl.conformers` searches the minima of a molecule; `.lowest` is the one with the lowest
# energy. The vibrations use Grimme's quasi-RRHO model of Part 3 (`vib="grimme"`).

# %%
hexane = tl.Molecule.from_smiles("CCCCCC", name="hexane")
hexane_search = tl.conformers(hexane)
hexane_best = tl.optfreq(hexane_search.lowest)
hexane_thermo = tl.thermochemistry(hexane_best, vib="grimme")

print(f"calculated: S = {hexane_thermo.S:.1f} J/(mol K)")
print("measured:   S = 388.8 J/(mol K)")
viz.view(hexane_best)

# %% [markdown]
# 28 J/(mol K) are missing. At 298 K, $T\Delta S$ = 8.5 kJ/mol: a factor of 30 in any
# equilibrium constant that involves hexane. The structure is the all-anti zigzag chain.
#
# ### Exercise: Three suspects
#
# Three possible causes, each with a quick test:
#
# 1. **The symmetry number.** Is $\sigma = 2$ right? The point group decides; and how much would $\sigma = 1$ add?
# 2. **The soft modes.** Hexane has several modes near 100 cm⁻¹. How much does the harmonic model (the default, without `vib=`) change $S$?
# 3. **The structure.** The calculation used the best structure of the search. `len(hexane_search)` is the number of minima that the search found.
#
# The first line is written out; complete the other two.

# %%
S_sigma1 = tl.thermochemistry(hexane_best, vib="grimme", sigma=1).S
# HINT: The harmonic model is the default: `tl.thermochemistry(hexane_best)` without `vib=`, and `.S` at the end.
# HINT: The number of minima is `len(hexane_search)`.
S_harmonic = tl.thermochemistry(hexane_best).S  # BLANK
n_minima = len(hexane_search)  # BLANK

print(f"point group {hexane_best.molecule.point_group()}, σ = {hexane_best.molecule.symmetry_number}")
print(f"σ = 1:          S changes by {S_sigma1 - hexane_thermo.S:+.1f} J/(mol K)")
print(f"harmonic model: S changes by {S_harmonic - hexane_thermo.S:+.1f} J/(mol K)")
print(f"minima found:   {n_minima}")

# %% [markdown]
# **Question.** Which suspect can explain 28 J/(mol K)?

# %% [markdown] answer
# The structure. The all-anti chain has the point group $C_{2h}$, so $\sigma = 2$ is right;
# $\sigma = 1$ would be wrong and would still add only 5.8 J/(mol K). The vibrational model
# changes $S$ by 5 J/(mol K). But the search found 10 minima, and the calculation used one
# of them. Hexane is not one structure but a mixture of conformers, and the next section
# works out what such a mixture does, for the simplest case.

# %% [markdown]
# ## n-Butane, well by well
#
# Butane has one C–C–C–C torsion. Scan its dihedral angle over a full turn, as for
# ethane in Part 4. Atoms 0 to 3 are the four carbon atoms.

# %%
butane = tl.Molecule.from_smiles("CCCC", name="butane")
butane_result = tl.optfreq(butane)
scan_angles, scan_energies, scan_structures = tl.scan(butane_result, (0, 1, 2, 3), steps=37)
viz.torsion(scan_angles, scan_energies);

# %% [markdown]
# Three minima: *anti* at 180° and two *gauche* minima near ±70°, which are mirror
# images of each other. The barriers between them are several $k_\mathrm{B}T$ high, so
# the molecule spends nearly all its time in one of the three wells. Each well is a
# conformer with its own vibrations and its own $G_c$.
#
# ### An estimate first
#
# Each conformer $c$ has the free energy $G_c$ that the molecule would have if it existed
# only as this conformer. The molecule visits all of them, with the populations
#
# $$p_c = \frac{e^{-G_c/(N k_\mathrm{B}T)}}{\sum_{c'} e^{-G_{c'}/(N k_\mathrm{B}T)}} .$$
#
# Read off how much higher the gauche wells lie. Estimate the share of gauche molecules
# at 298 K, both gauche forms together, in per cent.
#
# `tl.refine` runs the chain of Part 1 for every conformer of a search and gives each its
# $G_c$, with the quasi-RRHO model of Part 3 for the vibrations.

# %%
butane_search = tl.conformers(butane)
butane_ensemble = tl.refine(butane_search)

my_estimate = None  # per cent gauche
tl.estimate("share of gauche butane", my_estimate, 100 * butane_ensemble.populations[1], "%")

# %% [markdown] answer: How to estimate it
# The gauche wells lie about 2.5 kJ/mol higher, which is about $N k_\mathrm{B}T$. Each
# gauche well therefore has the Boltzmann factor $e^{-1} \approx 0.37$ against 1 for anti.
# Two gauche wells: $0.74/(1 + 0.74) \approx 0.42$, so about 40 % gauche.

# %% [markdown]
# The table lists the conformers found: point group, symmetry number $\sigma$, how often
# the conformer is counted, $G_c - G_\text{min}$ in kJ/mol and the population $p$.

# %%
butane_ensemble.table()

# %% [markdown]
# The search returns two structures, not three. The two gauche forms have the same
# $G_c$, so only one is kept, and the column *counted* says that it stands for two: a
# conformer that cannot be superimposed on its mirror image counts twice.
#
# ### Exercise: Butane by hand
#
# Reproduce the share of gauche and the free energy of the ensemble. With $G$ measured
# from anti, the Boltzmann factor of anti is 1, that of each gauche well
# $e^{-(G_\text{gauche} - G_\text{anti})/(N k_\mathrm{B}T)}$. Their sum `total` counts the
# gauche well twice. Then
#
# $$p_\text{gauche, both} = \frac{2\,e^{-(G_\text{gauche} - G_\text{anti})/(N k_\mathrm{B}T)}}{\text{total}},\qquad G - G_\text{anti} = -N k_\mathrm{B}T\ln(\text{total}) .$$

# %%
dG_gauche = butane_ensemble.relative[1]  # G_gauche - G_anti in kJ/mol
RT = R * T / 1000  # N k_B T for one mole, in kJ/mol

# HINT: The Boltzmann factor is `np.exp(...)` of minus `dG_gauche` divided by `RT`.
# HINT: The share is twice the gauche factor divided by `total`. The free energy is minus `RT` times `np.log(total)`.
factor_gauche = np.exp(-dG_gauche / RT)  # BLANK
total = 1.0 + 2 * factor_gauche  # anti, gauche(+), gauche(−)
p_gauche = 2 * factor_gauche / total  # BLANK
dG_ensemble = -RT * np.log(total)  # BLANK

print(f"by hand:   gauche {100 * p_gauche:.1f} %, G − G_anti = {dG_ensemble:.2f} kJ/mol")
print(f"ThermoLab: gauche {100 * butane_ensemble.populations[1]:.1f} %, G − G_anti = {butane_ensemble.G - butane_ensemble.G_min:.2f} kJ/mol")

# %% [markdown]
# ## What the mixture does to $G$
#
# The ensemble lies 1.26 kJ/mol *below* anti, its best conformer, although the gauche
# conformers lie higher.
#
# **Question.** Why can adding conformers of higher $G_c$ only lower $G$, and by how much
# at most?

# %% [markdown] answer
# Every conformer adds states to the partition function, $q = \sum_c q_c$, so $q$ grows
# and $G = -N k_\mathrm{B}T\ln q$ falls. The largest decrease occurs when all $W$
# conformers have the same $G_c$: then $q = W q_\text{min}$, and $G$ lies
# $N k_\mathrm{B}T\ln W$ below $G_\text{min}$. For the three wells of butane at most
# $N k_\mathrm{B}T\ln 3 = 2.7$ kJ/mol.

# %% [markdown]
# **Question.** Why not simply average the free energies of the conformers,
# $\sum_c p_c G_c$? For butane this average lies 1.09 kJ/mol *above* anti.

# %% [markdown] answer
# The average leaves out the entropy of the distribution over the conformers,
# $S_\text{conf} = -N k_\mathrm{B}\sum_c p_c\ln p_c = 7.9$ J/(mol K) for butane. The
# correct free energy is $G = \sum_c p_c G_c - T S_\text{conf}$: $1.09 - 2.35 = -1.26$ kJ/mol.
# Not knowing which conformer a molecule is in is entropy, like not knowing its position.

# %% [markdown]
# ### Temperature
#
# Heating shifts the population towards gauche. **Find the temperature** at which half
# of the molecules are gauche: change `T_try` and run the cell again until the share
# is 50.0 %. `tl.refine(..., T=T_try)` evaluates the conformers at this temperature.

# %%
T_try = 300.0  # K: change this value and run the cell again

butane_at_T = tl.refine(butane_search, T=T_try)
print(f"T = {T_try:.0f} K: gauche {100 * butane_at_T.populations[1]:.1f} %")

# %% [markdown] answer
# At about 520 K. Half gauche means that each gauche well has half the Boltzmann factor
# of anti, $G_\text{gauche} - G_\text{anti} = N k_\mathrm{B}T\ln 2$. That is 3.0 kJ/mol at
# 520 K, and the calculated difference at this temperature is also 3.0 kJ/mol.

# %% [markdown]
# ## Back to hexane
#
# Every C–C–C–C torsion has three wells. Hexane has three such torsions, so up to
# $3^3 = 27$ minima; mirror images and symmetry leave the 10 that the search found.
#
# Butane gained 1.26 kJ/mol from its one torsion. Estimate how far the ensemble of
# hexane lies below its best conformer, in kJ/mol, without the sign.

# %%
hexane_ensemble = tl.refine(hexane_search)

my_estimate = None  # kJ/mol, without the sign
tl.estimate("G_min − G of hexane", my_estimate, hexane_ensemble.G_min - hexane_ensemble.G, "kJ/mol")

# %% [markdown] answer: How to estimate it
# Three torsions, each about 1.26 kJ/mol as in butane: about 3.8 kJ/mol. The calculation
# gives a little less, 3.4 kJ/mol. Two neighbouring gauche torsions of opposite sense
# push the ends of the chain into each other, so not every combination of wells is as
# good as in butane.

# %% [markdown]
# ### Exercise: The entropy of the mixture
#
# The entropy of the ensemble is the average entropy of its conformers plus the entropy of
# not knowing which conformer a molecule is in:
#
# $$S = \sum_c p_c S_c + S_\text{conf} .$$
#
# The first line makes an array of the entropies $S_c$ of all conformers: the part in square
# brackets reads "`member.S` for every member of the ensemble". Complete the line for $S$.

# %%
S_members = np.array([member.S for member in hexane_ensemble.members])  # J/(mol K)
# HINT: Multiply the populations `hexane_ensemble.populations` by `S_members`, add the products with `np.sum`, and add `hexane_ensemble.S_conf`.
S_ensemble = np.sum(hexane_ensemble.populations * S_members) + hexane_ensemble.S_conf  # BLANK

print(f"best conformer: S = {hexane_thermo.S:.1f} J/(mol K)")
print(f"ensemble:       S = {S_ensemble:.1f} J/(mol K), of which S_conf = {hexane_ensemble.S_conf:.1f}")
print("measured:       S = 388.8 J/(mol K)")

# %% [markdown]
# The ensemble recovers 20 of the 28 missing J/(mol K): the conformational entropy, and a
# little more because all-anti has $\sigma = 2$, while six of the nine other conformers have
# $\sigma = 1$. 8 J/(mol K), or 2.4 kJ/mol in $T S$, remain. Each torsion is still treated as a harmonic vibration inside its well, and
# the two methyl groups as well; Part 4 showed what such rotors can carry.
#
# **Question.** $T$ times the entropy gained is 6 kJ/mol, but $G$ falls by only 3.4 kJ/mol.
# Where does the difference go?

# %% [markdown] answer
# Into the enthalpy. The molecules that sit in the gauche conformers have a higher energy
# than in all-anti, so the average $H$ of the mixture lies above that of the best
# conformer. $G = H - TS$ gains less than $T\Delta S$.

# %%
tl.budget.add("lowest conformer instead of ensemble", hexane_ensemble.G_min - hexane_ensemble.G, "n-hexane", part=5)

# %% [markdown]
# ## When the method decides: 1,2-difluoroethane
#
# Replace one hydrogen atom on each carbon of ethane by fluorine. In the anti conformer
# the two fluorine atoms are far apart and the two C–F bond dipoles point in opposite
# directions. Decide which conformer you expect lower, then run the cell.
# `tl.refine(tl.conformers(...))` does search and refinement in one line; the inner call
# runs first.

# %%
difluoroethane = tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane")
dfe_xtb = tl.refine(tl.conformers(difluoroethane))
print(f"GFN2-xTB: anti {dfe_xtb.populations[0]:.2f}, gauche {dfe_xtb.populations[1]:.2f}")

# %% [markdown]
# GFN2-xTB agrees with the intuition: mostly anti. Measurements find the opposite: gauche
# lies 2.4–3.4 kJ/mol *below* anti, the *gauche effect*.
#
# ### Exercise: The gauche effect with DFT
#
# The reference data contain both conformers optimised with B3LYP-D4/def2-TZVP. An
# ensemble can be built from any list of members and their free energies:
#
# `tl.Ensemble([member_1, member_2], [G_1, G_2], T, degeneracies=[1, 2])`
#
# Square brackets make a list; `degeneracies` says how often each member counts (the column
# *counted* of the table). The line is written out for this case. Complete the thermochemistry
# of gauche and the factors `counted`: one number for anti, one for gauche.

# %%
anti_dft = tl.reference.load("anti-1,2-difluoroethane")
gauche_dft = tl.reference.load("gauche-1,2-difluoroethane")

# HINT: The line for gauche follows the line for anti, with `gauche_dft`.
# HINT: Remember butane: which of the two conformers has a mirror image that is a different structure? It counts twice.
anti_dft_thermo = tl.thermochemistry(anti_dft, vib="grimme")
gauche_dft_thermo = tl.thermochemistry(gauche_dft, vib="grimme")  # BLANK
counted = [1, 2]  # BLANK
dfe_dft = tl.Ensemble(
    [anti_dft_thermo, gauche_dft_thermo], [anti_dft_thermo.G, gauche_dft_thermo.G], T, degeneracies=counted
)

print(f"B3LYP-D4: anti {dfe_dft.populations[0]:.2f}, gauche {dfe_dft.populations[1]:.2f}")

# %% [markdown]
# DFT gets the gauche effect: 91 % gauche. GFN2-xTB puts gauche 4.0 kJ/mol above anti,
# DFT 4.0 kJ/mol below: an error of 8 kJ/mol, enough to turn the populations upside down.
# Conformers differ by a few $k_\mathrm{B}T$, so their energies need a good method.

# %%
dG_gauche_xtb = dfe_xtb.free_energies[1] - dfe_xtb.free_energies[0]
dG_gauche_dft = gauche_dft_thermo.G - anti_dft_thermo.G
tl.budget.add("conformer energies: GFN2-xTB instead of DFT", dG_gauche_xtb - dG_gauche_dft, "1,2-difluoroethane", part=5)

# %% [markdown]
# ## Which conformer is the lowest? 1,2-ethanediol
#
# Ethane-1,2-diol, HO–CH₂–CH₂–OH, has three conformers. The menu shows them under the
# letters A, B and C, in no particular order. Look at each one and decide which has the
# lowest $G$. You do not need to understand the code of this cell.

# %%
diol = tl.Molecule.from_smiles("OCCO", name="1,2-ethanediol")
diol_search = tl.conformers(diol)
letters = {"A": 2, "B": 0, "C": 1}


@viz.sliders(conformer=["A", "B", "C"])
def show_conformer(conformer="A"):
    viz.view(diol_search.members[letters[conformer]])

# %% [markdown]
# Write down your choice, then run the next cell. The loop `for letter in "ABC":` runs the
# indented line once for each letter.

# %%
diol_ensemble = tl.refine(diol_search)
for letter in "ABC":
    print(f"{letter}: G_c − G_min = {diol_ensemble.relative[letters[letter]]:.1f} kJ/mol, p = {diol_ensemble.populations[letters[letter]]:.2f}")

# %% [markdown]
# **Question.** What makes B the lowest conformer?

# %% [markdown] answer
# An intramolecular hydrogen bond. B is gauche about the C–C bond, which brings the two
# oxygen atoms close, and one O–H group points to the other oxygen atom (H···O 2.4 Å).
# C is gauche as well, but both hydrogen atoms stay 2.9 Å from the other oxygen atom; A is anti,
# with the oxygen atoms far apart.

# %% [markdown]
# The error budget so far:

# %%
tl.budget.plot();

# %% [markdown]
# ## What to take away
#
# - A flexible molecule is an ensemble. Its best structure alone missed 20 J/(mol K) of the entropy of hexane.
# - The $G$ of the ensemble lies below that of its best conformer, by at most $N k_\mathrm{B}T\ln W$ for $W$ conformers.
# - Averaging the $G_c$ is wrong: it leaves out $-T S_\text{conf}$.
# - A conformer with a distinct mirror image counts twice.
# - Conformers differ by a few kJ/mol, so an error of a few kJ/mol in the electronic energy turns the populations upside down.
#
# ## Going further (open)
#
# - **Scaling.** Extend the alkanes to heptane and octane. Does $G_\text{min} - G$ per torsion stay constant? Measure how the computing time grows. Where would this approach end?
# - **Butane, described twice.** Part 4 treated a torsion as one hindered rotor covering all its wells; here each well is a conformer with a harmonic torsion. Do both for the C–C–C–C torsion of butane and compare the two free energies. Why must you not combine the conformer sum with the hindered rotor for the same torsion?
# - **A ring.** Methylcyclohexane (`CC1CCCCC1`) has an axial and an equatorial chair; the measured free energy difference is 7.3 kJ/mol. What do you get? Does the search find twist-boat forms, and are they populated?
# - **Symmetry inside the ensemble.** In the table of hexane (`hexane_ensemble.table()`), conformer 3 is more populated than all-anti, although its $G_c$ is 1.0 kJ/mol higher. Which column explains that?
# - **Your own molecule.** Diethyl ether (`CCOCC`), glycine (`NCC(=O)O`) or a molecule of your choice: how many conformers lie within 10 kJ/mol, and which interaction decides the lowest one?
# - **Does the method change the ensemble?** Recompute the electronic energies of the hexane conformers with a density functional (`tl.singlepoint(member, engine="pyscf", method="b3lyp-d4/def2-svp")`) and rebuild the ensemble with `tl.Ensemble`. How much do the populations change?

# %% [markdown] answer: Notes on these questions
# Scaling: the number of conformers triples per torsion, so a list of all conformers
# ends at ten to fifteen torsions; beyond that, ensembles are sampled with molecular
# dynamics. Butane: the hindered rotor over 360° already contains all three wells;
# adding the conformer sum would count them twice. The two descriptions agree within a
# fraction of a kJ/mol when the barriers are several $k_\mathrm{B}T$. Symmetry: conformer 3
# is *counted* twice, and $2\,e^{-1.0/2.48} = 1.3$. The symmetry numbers are already part of
# $G_c$. 
