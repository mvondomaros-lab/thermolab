# %% [markdown]
# # Part 5: The entropy of hexane
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Compute the entropy of n-hexane, compare it with the measurement, and find
# out what the calculation misses. After this part you can
#
# - test the suspects for a missing entropy,
# - calculate the free energy of a mixture,
# - say when one structure is not enough.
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

# %% [markdown] answer: Under the hood: what tl.conformers does
# `tl.conformers` works in three steps.
#
# 1. The chemistry library RDKit builds starting structures from the SMILES, with torsion angles
#    drawn from those found in crystal structures. The number grows with the rotatable bonds: for
#    hexane 97 are requested, and 19 remain after nearly identical ones are removed.
# 2. xtb optimises each of them, as in a terminal with `xtb start.xyz --opt tight --gfn 2`.
# 3. Two minima count as one if their energies agree within 0.2 kJ/mol and their moments of
#    inertia within 1 %. A conformer and its mirror image agree in both, so one of each pair is
#    kept. Minima more than 25 kJ/mol above the lowest one are dropped.
#
# The result is a sample: a minimum that none of the starting structures leads to is missing.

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
# **Question.** Which suspect can explain 28 J/(mol K)? (You can look at all minima that were found in
# the section *Back to hexane*.)

# %% [markdown] answer
# The structure. The all-anti chain has the point group $C_{2h}$, so $\sigma = 2$ is right;
# $\sigma = 1$ would be wrong and would still add only 5.8 J/(mol K). The vibrational model
# changes $S$ by 5 J/(mol K). But the search found 10 minima, and the calculation used one
# of them. Hexane is a mixture of conformers. The next section works out what such a mixture does, for
# the simplest case.

# %% [markdown]
# ## n-Butane, well by well
#
# Butane has one C–C–C–C torsion. Scan its dihedral angle over a full turn, as for
# ethane in Part 4. Atoms 0 to 3 are the four carbon atoms. The green line is a sum of three
# cosines, $c_0 + \sum_{k=1}^{3} a_k\cos k\varphi$, fitted to the scan (`terms=3`).

# %%
butane = tl.Molecule.from_smiles("CCCC", name="butane")
butane_result = tl.optfreq(butane)
scan_angles, scan_energies, scan_structures = tl.scan(butane_result, (0, 1, 2, 3), steps=37)
viz.scan(scan_angles, scan_energies, scan_structures, terms=3)

# %% [markdown]
# Three minima: *anti* at 180°, which appears at both ends of the axis because −180° and 180° are the
# same angle, and two *gauche* minima near ±70°, which are mirror images of each other. The barriers between them are several $k_\mathrm{B}T$ high, so
# the molecule spends nearly all its time in one of the three wells.
#
# The single cosine of Part 4 has three wells of equal depth and cannot describe this curve.
# Three cosines follow the scan within 0.7 kJ/mol. With wells of different depth, a simpler
# description takes the molecule well by well: each well is a conformer with its own vibrations
# and its own $G_c$.
#
# ### An estimate first
#
# Each conformer $c$ has the free energy $G_c$ that the molecule would have if it existed
# only as this conformer. The molecule visits all of them, with the populations
#
# $$p_c = \frac{e^{-G_c/(N k_\mathrm{B}T)}}{\sum_{c'} e^{-G_{c'}/(N k_\mathrm{B}T)}} .$$
#
# `tl.refine` runs the chain of Part 1 for every conformer of a search and gives each its
# $G_c$, with the quasi-RRHO model of Part 3 for the vibrations.
#
# **Estimate the percentage of gauche butane** at 298 K: the molecules in both gauche wells
# together, in percent. Read off the scan points how much higher the gauche wells lie, and compare
# with the dashed line, $k_\mathrm{B}T$ per molecule, 2.48 kJ/mol per mole.

# %%
butane_search = tl.conformers(butane)
butane_ensemble = tl.refine(butane_search)

my_estimate = None  # percentage of gauche, between 0 and 100
tl.estimate("percentage of gauche butane", my_estimate, 100 * butane_ensemble.populations[1], "%")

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
# Where do the populations in the table come from, and what is the free energy of the whole
# ensemble? Both follow from one number, `dG_gauche` $= G_\text{gauche} - G_\text{anti}$.
# Measured from anti, the Boltzmann factor of anti is 1. `RT` is $N k_\mathrm{B}T$ for one mole.
#
# The first lines repeat your estimate with the exact number: `factor_gauche` is the Boltzmann factor
# of one gauche well, `total` adds the factors of all three wells, and `p_gauche` is the fraction of
# molecules in both gauche wells. Write the last line, the free energy of the ensemble measured from
# anti:
#
# $$G - G_\text{anti} = -N k_\mathrm{B}T\ln(\text{total}) .$$

# %%
dG_gauche = butane_ensemble.relative[1]  # G_gauche - G_anti in kJ/mol
RT = R * T / 1000  # N k_B T for one mole, in kJ/mol

# HINT: $N k_\mathrm{B}T$ is `RT`, and the natural logarithm is `np.log`. Do not forget the minus sign.
factor_gauche = np.exp(-dG_gauche / RT)
total = 1.0 + 2 * factor_gauche  # anti, gauche(+), gauche(−)
p_gauche = 2 * factor_gauche / total
dG_ensemble = -RT * np.log(total)  # BLANK

print(f"by hand:   gauche {100 * p_gauche:.1f} %, G − G_anti = {dG_ensemble:.2f} kJ/mol")
print(f"ThermoLab: gauche {100 * butane_ensemble.populations[1]:.1f} %, G − G_anti = {butane_ensemble.G - butane_ensemble.G_min:.2f} kJ/mol")

# %% [markdown]
# ## What the mixture does to $G$
#
# The ensemble lies 1.26 kJ/mol *below* anti, its best conformer, although the gauche
# conformers lie higher.
#
# **Question.** Why does $G$ always fall when further conformers are taken into account, even if their
# $G_c$ is higher? By how much at most?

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
# of the molecules are gauche: change `T_try` and run the cell again until the percentage
# of gauche is about 50 %. `tl.refine(..., T=T_try)` evaluates the conformers at this temperature.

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
# The menu shows them, from the lowest energy to the highest. Wherever the
# chain leaves the zigzag plane, a torsion is roughly gauche.

# %%
viz.view({f"conformer {i + 1}": member for i, member in enumerate(hexane_search.members)})

# %% [markdown]
# Butane gained 1.26 kJ/mol from its one torsion. Estimate how far the ensemble of
# hexane lies below its best conformer, in kJ/mol, without the sign.

# %%
hexane_ensemble = tl.refine(hexane_search)

my_estimate = None  # kJ/mol, without the sign
tl.estimate("G_min − G of hexane", my_estimate, hexane_ensemble.G_min - hexane_ensemble.G, "kJ/mol", tolerance=0.4)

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
# $\sigma = 1$. 8 J/(mol K), or 2.4 kJ/mol in $T S$, remain. Each torsion is still treated as a
# vibration inside its well, and so are the two methyl groups; Part 4 showed how much such
# rotors contribute.
#
# **Question.** $T$ times the entropy gained is 6 kJ/mol, but $G$ falls by only 3.4 kJ/mol.
# Where does the difference go?

# %% [markdown] answer
# Into the enthalpy. The molecules that sit in the gauche conformers have a higher energy
# than in all-anti, so the average $H$ of the mixture lies above that of the best
# conformer. $G = H - TS$ gains less than $T\Delta S$.

# %%
tl.budget.add("lowest conformer instead of ensemble", hexane_ensemble.G_min - hexane_ensemble.G, "n-hexane")
tl.budget.plot();

# %% [markdown]
# ## Two fluorine atoms: 1,2-difluoroethane
#
# Replace one hydrogen atom on each carbon of ethane by fluorine. In the anti conformer
# the two fluorine atoms are far apart and the two C–F bond dipoles point in opposite
# directions. **Decide** which conformer you expect lower, anti or gauche, and write it down;
# then run the cell. `tl.refine(tl.conformers(...))` does search and refinement in one line;
# the inner call runs first.

# %%
difluoroethane = tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane")
dfe_xtb = tl.refine(tl.conformers(difluoroethane))
print(f"GFN2-xTB: anti {dfe_xtb.populations[0]:.2f}, gauche {dfe_xtb.populations[1]:.2f}")
viz.view({"anti": dfe_xtb.members[0], "gauche": dfe_xtb.members[1]})

# %% [markdown]
# Conformers differ by a few kJ/mol, so the method that supplies their energies matters. The
# next exercise repeats the comparison with density functional theory.
#
# ### Exercise: The same conformers with DFT
#
# The reference data contain both conformers optimised with B3LYP-D4/def2-TZVP. An
# ensemble can be built from any list of members and their free energies:
#
# `tl.Ensemble([member_1, member_2], [G_1, G_2], T, degeneracies=[1, 2])`
#
# Square brackets make a list; `degeneracies` says how often each member counts (the column
# *counted* of the table). In the cell this line is written out with the names of this case.
#
# 1. Compute the thermochemistry of gauche, as the line above it does for anti.
# 2. Set `counted`: how often anti counts, and how often gauche counts.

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
# **Question.** Which conformer is the lower one, and which of the two methods do you believe?

# %% [markdown] answer
# DFT finds 91 % gauche, GFN2-xTB 29 %. Measurements agree with DFT: gauche lies 2.4–3.4 kJ/mol
# *below* anti, the *gauche effect*. In the usual explanation, each C–H bond in the gauche
# conformer lies opposite a C–F bond and donates electron density into its empty antibonding
# orbital. GFN2-xTB puts gauche 4.0 kJ/mol above anti, DFT 4.0 kJ/mol below: an error of
# 8 kJ/mol, enough to turn the populations upside down.

# %%
dG_gauche_xtb = dfe_xtb.free_energies[1] - dfe_xtb.free_energies[0]
dG_gauche_dft = gauche_dft_thermo.G - anti_dft_thermo.G
tl.budget.add("conformer energies: GFN2-xTB instead of DFT", dG_gauche_xtb - dG_gauche_dft, "1,2-difluoroethane")
tl.budget.plot();

# %% [markdown]
# ## What to take away
#
# - A flexible molecule is an ensemble. Its best structure alone missed 20 J/(mol K) of the entropy of hexane.
# - The $G$ of the ensemble lies below that of its best conformer, by at most $N k_\mathrm{B}T\ln W$ for $W$ conformers.
# - Averaging the $G_c$ is wrong: it leaves out $-T S_\text{conf}$.
# - A conformer with a distinct mirror image counts twice.
# - Conformers differ by a few kJ/mol, so an error of a few kJ/mol in the electronic energy turns the populations upside down.

# %% [markdown]
# ## Going further (open)
#
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### Symmetry inside the ensemble
#
# In the table of hexane (`hexane_ensemble.table()`), conformer 3 is more populated than all-anti,
# although its $G_c$ is 1.0 kJ/mol higher. Which column explains that?

# %% [markdown] answer: Notes: Symmetry inside the ensemble
# **Start.** `hexane_ensemble.table()`
#
# **Result.** All-anti (#1): $G_c - G_\text{min} = 0$, counted once, $p = 0.25$. Conformer 3:
# $1.01$ kJ/mol, counted twice, $p = 0.33$.
#
# **Explanation.** The column *counted*. Conformer 3 has no symmetry ($C_1$), and its mirror image is
# a second minimum with the same $G_c$. Its two wells together have the Boltzmann factor
# $2\,e^{-1.01/2.48} = 1.33$ against 1 for all-anti, and indeed $0.33/0.25 = 1.33$. The symmetry
# numbers are already part of $G_c$: $\sigma = 1$ instead of 2 lowers $G_c$ of conformer 3 by
# $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol.

# %% [markdown]
# ### Scaling
#
# Extend the alkanes to heptane (`CCCCCCC`) and octane. Does $G_\text{min} - G$ per C–C–C–C torsion
# stay constant? How do the number of minima and the computing time grow? Where would this approach
# end?

# %% [markdown] answer: Notes: Scaling
# **Start.** `octane = tl.refine(tl.conformers(tl.Molecule.from_smiles("CCCCCCCC")))`, then
# `octane.G_min - octane.G` and `len(octane)`. `import time` and `time.time()` before and after the
# line measure the time.
#
# **Result.**
#
# | | butane | pentane | hexane | heptane | octane |
# |---|---|---|---|---|---|
# | C–C–C–C torsions | 1 | 2 | 3 | 4 | 5 |
# | minima found | 2 | 4 | 10 | 24 | 57 |
# | $G_\text{min} - G$ / kJ/mol | 1.26 | 2.23 | 3.44 | 4.84 | 5.89 |
# | per torsion / kJ/mol | 1.26 | 1.11 | 1.15 | 1.21 | 1.18 |
#
# Search and refinement took a few seconds up to hexane, about 20 s for heptane and about 1 min for
# octane. For octane ThermoLab warns that one structure has a small imaginary mode, which it
# leaves out.
#
# **Explanation.** Each torsion lowers $G$ by about 1.2 kJ/mol, as if the torsions were independent.
# The number of minima grows by a factor of about 2.4 per torsion, less than 3, because mirror images
# count once and some combinations of gauche torsions push the chain into itself. The time grows with
# the number of minima. A list of all conformers therefore ends at ten to fifteen torsions; beyond
# that, ensembles are sampled with molecular dynamics.

# %% [markdown]
# ### Which conformer of ethanediol is the lowest?
#
# For ethane-1,2-diol, HO–CH₂–CH₂–OH, the search finds three conformers. The menu shows them
# under the letters A, B and C, ordered by the distance between the oxygen atoms. A dashed line
# marks a hydrogen bond. You do not need to understand the code.

# %%
diol = tl.Molecule.from_smiles("OCCO", name="1,2-ethanediol")
diol_search = tl.conformers(diol)
# the letters follow the distance between the two oxygen atoms
order = sorted(range(3), key=lambda i: diol_search.members[i].molecule.distance(0, 3))
letters = dict(zip("ABC", order))


@viz.sliders(conformer=["A", "B", "C"])
def show_conformer(conformer="A"):
    viz.view(diol_search.members[letters[conformer]])

# %% [markdown]
# Which conformer has the lowest $G$, and what makes it more stable than the other two? Decide
# from the structures, then check with `tl.refine`.

# %% [markdown] answer: Notes: Ethanediol
# **Start.** `diol_ensemble = tl.refine(diol_search)`; the letters of the menu pick the
# conformers:
#
# ```python
# for letter in "ABC":
#     print(letter, diol_ensemble.relative[letters[letter]], diol_ensemble.populations[letters[letter]])
# ```
#
# **Result.**
#
# | | A | B | C |
# |---|---|---|---|
# | $G_c - G_\text{min}$ / kJ/mol | 4.3 | 0.0 | 7.5 |
# | population $p$ | 0.14 | 0.82 | 0.04 |
#
# **Explanation.** B is the lowest, because of an intramolecular hydrogen bond. B is gauche about the
# C–C bond, which brings the two oxygen atoms close, and one O–H group points to the other oxygen
# atom (H···O 2.4 Å). A is gauche as well, but both hydrogen atoms stay 2.9 Å from the other oxygen
# atom; C is anti, with the oxygen atoms far apart.

# %% [markdown]
# ### A ring
#
# Methylcyclohexane (`CC1CCCCC1`) has a chair with the methyl group equatorial and one with it axial;
# the measured free energy difference is 7.3 kJ/mol. What do you get? Does the search find
# twist-boat forms, and are they populated?

# %% [markdown] answer: Notes: A ring
# **Start.** `ring = tl.Molecule.from_smiles("CC1CCCCC1")`, `ring_search = tl.conformers(ring)`, then
# `tl.refine(ring_search).table()`; `viz.view(ring_search.members[1])` shows a member.
#
# **Result.** The search finds the equatorial chair and two twist-boat forms, 21.8 and 22.5 kJ/mol
# higher, but no axial chair. With 100 starting structures,
# `tl.conformers(ring, number=100)`, the axial chair appears 7.2 kJ/mol above the equatorial
# one, with a population of 5 %. The two twist-boat forms together have 0.03 %.
#
# **Explanation.** The number of starting structures grows with the rotatable bonds. Bonds in a ring
# and bonds to a methyl group do not count, so 11 are requested for methylcyclohexane, and none of
# them led to the axial chair. A conformer search is a sample: check that the conformers you expect are there. The
# twist-boat forms lie about $9\,N k_\mathrm{B}T$ above the chair and contribute nothing at 298 K.

# %% [markdown]
# ### Does the method change the ensemble?
#
# Recompute the electronic energies of the hexane conformers with a density functional and rebuild
# the ensemble with `tl.Ensemble`. How much do the populations and $G_\text{min} - G$ change?

# %% [markdown] answer: Notes: Does the method change the ensemble?
# **Start.** The GFN2-xTB thermal contributions with a DFT energy, as in Part 2 (about 1.5 minutes):
#
# ```python
# dft_members = []
# for member in hexane_search.members:
#     result = tl.optfreq(member)
#     dft = tl.singlepoint(result, engine="pyscf", method="b3lyp-d4/def2-svp")
#     dft_members.append(tl.thermochemistry(result, vib="grimme", energy=dft.energy))
# hexane_dft = tl.Ensemble(dft_members, [m.G for m in dft_members], T, degeneracies=hexane_ensemble.degeneracies)
# ```
#
# **Result.** Populations of the four conformers that change most, and the ensemble:
#
# | | #1 (all-anti) | #3 | #6 | #8 | $G_\text{min} - G$ / kJ/mol | $S_\text{conf}$ / J/(mol K) |
# |---|---|---|---|---|---|---|
# | GFN2-xTB | 0.25 | 0.33 | 0.08 | 0.02 | 3.4 | 19.0 |
# | B3LYP-D4 | 0.18 | 0.30 | 0.15 | 0.07 | 4.2 | 20.3 |
#
# **Explanation.** B3LYP-D4 puts most conformers with gauche torsions lower relative to all-anti
# than GFN2-xTB does, conformer 8 by 4 kJ/mol. The populations shift towards the folded chains, but
# $G$ of the ensemble changes by only 0.8 kJ/mol, because the population is spread over many
# conformers. In 1,2-difluoroethane, one energy difference decided everything.
