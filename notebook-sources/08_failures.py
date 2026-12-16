# %% [markdown]
# # Part 8: When calculations go wrong
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** In the earlier parts you tried the obvious approach, found it wrong, tested
# the suspects and repaired the calculation, with the tests laid out for you. Here you
# choose the tests yourself. Every calculation in this part finishes without an error
# message, and some of the results look perfectly reasonable. All cases occurred while this
# workshop was being prepared. After this part you can
#
# - choose a test for a suspicious result,
# - find an error that no message announces,
# - run a short list of checks before you trust a free energy.
#
# The first cell loads NumPy, ThermoLab with its modules `rotor` (bonds and torsions),
# `thermo` (formulas) and `viz` (pictures), and two constants. It also defines
# `bond_changes`; you do not need to understand its code.

# %%
import numpy as np

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import N_A, R

T = 298.15  # K


def bond_changes(before, after):
    """Bonds (pairs of atom numbers) that disappeared and appeared between two structures."""
    old = set(rotor.bonds(before))
    new = set(rotor.bonds(after))
    return sorted(old - new), sorted(new - old)

# %% [markdown]
# ## Your tools
#
# | Test | Code |
# |---|---|
# | lowest wavenumber (negative: imaginary, a saddle point) | `result.frequencies[0]` |
# | look at the structure, or at its lowest mode | `viz.view(result)` (dashed lines are hydrogen bonds), `viz.view(result, mode=0)` |
# | bonds lost and gained during the optimisation (atoms counted from 0, in the order of the SMILES, hydrogen atoms last) | `lost, gained = bond_changes(start, result.molecule)` |
# | point group and symmetry number | `result.molecule.point_group()`, `result.molecule.symmetry_number` |
# | another vibrational model | `tl.thermochemistry(result, vib="grimme")` |
# | a more thorough docking | `tl.dock(a, b, number=32)` |
# | a torsion scan with a line at $k_\mathrm{B}T$ | `angles, energies, structures = tl.scan(result, (i, j, k, l), steps=37)`, then `viz.torsion(angles, energies)` |
#
# ## Case 1: The solvation free energy of glycine
#
# In water, glycine exists as the zwitterion ⁺H₃N–CH₂–COO⁻. In SMILES, `[NH3+]` is an
# NH₃⁺ group and `[O-]` an O⁻. A colleague optimises the zwitterion in the gas phase and
# in the continuum model of water (Part 6), and reports its solvation free energy,
# $G(\text{water}) - G(\text{gas})$.

# %%
glycine = tl.Molecule.from_smiles("[NH3+]CC(=O)[O-]", name="glycine zwitterion")
glycine_gas = tl.optfreq(glycine)
glycine_water = tl.optfreq(glycine, solvent="water")

dG_solvation = tl.thermochemistry(glycine_water).G - tl.thermochemistry(glycine_gas).G
print(f"solvation free energy: {dG_solvation:.1f} kJ/mol")

# %% [markdown]
# Both optimisations converged. The solvation free energies of small ions are several
# hundred kJ/mol, negative (Part 6), that of water is $-26$ kJ/mol. For a molecule with two charged
# groups, $-55$ kJ/mol looks small, but not absurd. Suspects: the continuum model, the vibrational model, the gas-phase
# structure, the structure in water.
#
# ### Exercise: Glycine
#
# Test the suspects that you can test here, and find the culprit.

# %%
# HINT: The warning below the cell does not say which of the two results it means. Print the lowest wavenumber of both.
# HINT: Print `glycine_gas.frequencies[0]` and `glycine_water.frequencies[0]`, and compare the bonds of each with those of `glycine` using `bond_changes`. Look at the gas-phase structure.
# BEGIN SOLUTION
print(f"gas:   lowest {glycine_gas.frequencies[0]:.0f} cm⁻¹, bonds lost and gained {bond_changes(glycine, glycine_gas.molecule)}")
print(f"water: lowest {glycine_water.frequencies[0]:.0f} cm⁻¹, bonds lost and gained {bond_changes(glycine, glycine_water.molecule)}")
viz.view(glycine_gas)
# END SOLUTION

# %% [markdown] answer: The culprit
# The gas-phase structure. During the optimisation a proton moved from nitrogen (atom 0)
# to oxygen (atom 4): bond (0, 7) lost, (4, 7) gained. The result is neutral glycine,
# H₂N–CH₂–COOH, and a saddle point in addition (lowest mode $-142$ cm⁻¹). Without a solvent
# the zwitterion is not a minimum.
# In water the bonds stay as they were and the lowest mode is real (97 cm⁻¹). The output
# said "converged" both times.
#
# **The repair.** Real glycine is neutral in the gas phase and a zwitterion in water. The
# solvation free energy therefore belongs to the neutral molecule in its best gas-phase
# structure (conformer search, Part 5): −35.9 kJ/mol instead of −55.2 kJ/mol,
# the transfer of the proton included. The repair cell at
# the end of this part computes it.

# %% [markdown]
# ## Case 2: Two colleagues, two answers
#
# Two colleagues compute the dimerisation of formamide, HCONH₂, with the same program and the
# same method, and their input looks almost the same.

# %%
formamide = tl.optfreq(tl.Molecule.from_smiles("NC=O", name="formamide"))
dimer_A = tl.optfreq(tl.dock(formamide, formamide, number=1, seed=3))
dimer_B = tl.optfreq(tl.dock(formamide, formamide, number=1, seed=6))


def dimerisation(dimer):
    """Reaction 2 M -> D of formamide."""
    return tl.Reaction("2 M -> D", {"M": tl.thermochemistry(formamide), "D": tl.thermochemistry(dimer)})


print(f"colleague A: ΔG = {dimerisation(dimer_A).dG:.1f} kJ/mol")
print(f"colleague B: ΔG = {dimerisation(dimer_B).dG:.1f} kJ/mol")

# %% [markdown]
# At 298 K and 1 bar, A predicts hardly any dimer ($K = 0.02$), B almost only dimer ($K = 120$).
# Suspects: one structure is not a minimum, the soft modes of the dimers, the search (`number=` is
# the number of random placements, `seed=` selects which ones).
#
# ### Exercise: Who is right?
#
# Which number would you report? Test the suspects.

# %%
# HINT: Start with the cheap tests: the lowest wavenumber of both dimers, and the 3D view. How many hydrogen bonds do you count in each?
# HINT: `number=1` is a single random placement. Dock again with `number=32`, optimise, and call `dimerisation` with the result.
# BEGIN SOLUTION
print(f"lowest wavenumbers: A {dimer_A.frequencies[0]:.0f} cm⁻¹, B {dimer_B.frequencies[0]:.0f} cm⁻¹")
viz.view(dimer_A)
viz.view(dimer_B)
dimer_32 = tl.optfreq(tl.dock(formamide, formamide, number=32))
print(f"32 placements: ΔG = {dimerisation(dimer_32).dG:.1f} kJ/mol")
# END SOLUTION

# %% [markdown] answer: The culprit
# The search. Both structures are true minima, but that of A is held by one hydrogen bond, that
# of B by two in a ring. With 32 placements the ring is found again, so B is right, by
# luck: nothing in the one structure of A says that a better minimum exists. For two small, rigid
# molecules a few dozen placements suffice. For large, flexible ones the search is a project of
# its own, and a result should be reported with how it was searched. The search of A costs
# 21 kJ/mol in $\Delta_\mathrm{r}G$; the repair cell at the end of this part enters it in the
# error budget.

# %% [markdown]
# ## Case 3: A saddle point that will not go away
#
# Chloroacetic acid, ClCH₂–COOH. While Part 6 was being prepared, a DFT optimisation of
# this molecule ended with an imaginary mode of 60i cm⁻¹. Four attempts to step off the
# saddle point and optimise again returned to it. With GFN2-xTB the conformer search
# (Part 5) finds a minimum:

# %%
chloro = tl.Molecule.from_smiles("OC(=O)CCl", name="chloroacetic acid")
chloro_search = tl.conformers(chloro)
chloro_result = tl.optfreq(chloro_search.lowest)
print(f"lowest wavenumber: {chloro_result.frequencies[0]:.0f} cm⁻¹")

# %% [markdown]
# Suspects: the optimiser and its settings, the density functional, the molecule itself.
#
# ### Exercise: Chloroacetic acid
#
# Which suspect is guilty? Test what you can test here. In the SMILES
# `OC(=O)CCl` the atoms are numbered O 0, C 1, O 2, C 3, Cl 4.

# %%
# HINT: Look at the lowest mode in the 3D view. Which group moves?
# HINT: The CH₂Cl group turns about the C1–C3 bond. Scan the dihedral angle Cl–C–C=O, atoms 4, 3, 1, 2, and draw it with `viz.torsion`.
# BEGIN SOLUTION
viz.view(chloro_result, mode=0)
chloro_angles, chloro_energies, chloro_structures = tl.scan(chloro_result, (4, 3, 1, 2), steps=37)
print(f"highest point of the scan: {np.max(chloro_energies):.1f} kJ/mol, N k_B T = {R * T / 1000:.1f} kJ/mol")
viz.torsion(chloro_angles, chloro_energies);
# END SOLUTION

# %% [markdown] answer: The culprit
# The molecule: the mode turns the CH₂Cl group, and over the whole turn the potential stays
# below $k_\mathrm{B}T$ (highest point 1.8 kJ/mol). The group turns almost freely. Whether a
# particular angle comes out as a shallow minimum or a shallow saddle point depends on the
# method and on numerical noise, and neither describes the motion. More effort to find
# "the" minimum does not help.
#
# **The repair.** Take the torsion out of the harmonic sum and treat it as a rotor (Part 4). As
# a harmonic oscillator this one mode contributes 21.1 J/(mol K) to the entropy, as a free rotor
# 33.5 J/(mol K): the harmonic model misses 12 J/(mol K), or 3.7 kJ/mol in $G$. The repair cell at
# the end of this part computes both.

# %% [markdown]
# ## Case 4: The perfect suspect
#
# In Part 5, GFN2-xTB put anti-1,2-difluoroethane below gauche; the measurement says the
# opposite.
#
# **Question.** Which of the checks of this part would have found that error?

# %% [markdown] answer
# None. Both conformers are true minima, no bond changed, the search found both, and no
# torsion is flat. The error lies in the method, and an error of the method passes every
# check of a single calculation. Only a comparison reveals it: with a better method, a
# measurement, or a similar case whose answer is known.

# %% [markdown]
# ## Before you trust a free energy
#
# | Check | How |
# |---|---|
# | Is it a minimum? | no imaginary wavenumber; otherwise step along the imaginary mode and optimise again (`tl.to_minimum` does both) |
# | Is a small imaginary mode real? | repeat with tighter numerical settings: a mode of OH⁻(H₂O)₂ at −20 cm⁻¹ (Part 7) became +37 cm⁻¹ on a finer DFT grid |
# | Is it still the molecule I meant? | compare the bonds before and after; look at it |
# | Is it the best structure? | repeat the search with more placements or another seed |
# | Are there soft modes? | modes below 100 cm⁻¹: state the quasi-RRHO model; scan a torsion and compare its barrier with $k_\mathrm{B}T$ |
# | Is the symmetry number right? | point group of the final structure |
# | Is the method good enough? | better method, measurement, known similar case |
#
# ## Your score
#
# The next cell carries out the repairs described in the answers of Cases 1 to 3 and adds
# their effects to the error budget. You do not need to understand its code.

# %%
# Case 1: neutral glycine in its best gas-phase structure
neutral_gas = tl.optfreq(tl.conformers(tl.Molecule.from_smiles("NCC(=O)O", name="neutral glycine")).lowest)
dG_repaired = tl.thermochemistry(glycine_water).G - tl.thermochemistry(neutral_gas).G
tl.budget.add("wrong gas-phase structure", dG_solvation - dG_repaired, "glycine", part=8)

# Case 2: the structure of B, which the thorough search confirms
dG_search = dimerisation(dimer_A).dG - dimerisation(dimer_B).dG
tl.budget.add("docking: wrong minimum instead of the best", dG_search, "formamide dimer", part=8)

# Case 3: the CH2Cl torsion as a harmonic oscillator and as a free rotor
torsion_index, overlap = rotor.torsion_mode(chloro_result, 1, 3)
inertia = rotor.reduced_inertia(chloro_result.molecule, 1, 3)  # kg m²
S_harmonic = thermo.oscillator_entropy(chloro_result.frequencies[torsion_index], T) * N_A
S_free = thermo.free_rotor(inertia, T, sigma=1).S * N_A
tl.budget.add("flat torsion: harmonic instead of free rotor", -T * (S_harmonic - S_free) / 1000, "chloroacetic acid", part=8)

print(f"Case 1: solvation free energy {dG_solvation:.1f} -> {dG_repaired:.1f} kJ/mol")
print(f"Case 2: ΔG of dimerisation {dimerisation(dimer_A).dG:.1f} -> {dimerisation(dimer_B).dG:.1f} kJ/mol")
print(f"Case 3: entropy of the torsion {S_harmonic:.1f} -> {S_free:.1f} J/(mol K)")

# %% [markdown]
# Every part has added entries to the error budget; the plot shows those of the parts you
# have run. Each entry is the effect for one example, not a general error bar. Bars that
# cross the dashed line change $K$ by more than a factor of 10.

# %%
tl.budget.plot();

# %% [markdown]
# **Question.** Which of your entries would a check of a single calculation have revealed?

# %% [markdown] answer
# Those that come from a wrong structure or a wrong model of the motion: the gas-phase structure
# of glycine, the docking search and the flat torsion of this part, the single conformer of hexane
# (Part 5), the soft modes of Parts 3 and 4, and the symmetry number of Part 1. The wavenumbers, a
# second search, a scan or the point group show them. The largest entries usually come from the electronic energy (Part 2) and
# from the continuum solvation of ions (Part 6). Like the conformer energies of difluoroethane
# (Part 5), they are errors of the method and need a comparison with a better method or a
# measurement.

# %% [markdown]
# And your estimates, all parts together:

# %%
tl.estimates()

# %% [markdown]
# ## What to take away
#
# - "Converged" means that the forces vanish. It does not mean a minimum, the intended molecule, or the best structure.
# - After every optimisation, check the wavenumbers and the bonds; repeat searches with more starting points.
# - When a potential is flat on the scale of $k_\mathrm{B}T$, change the model instead of refining the structure.
# - Errors of the method survive all checks of a single calculation. Compare with something known.
#
# ## Going further (open)
#
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### Where does the zwitterion become stable?
#
# In Case 1 the zwitterion lost a proton in the gas phase. Do a few explicit water molecules keep
# it intact without a continuum? Start from the zwitterion optimised in water, `glycine_water`,
# add one water molecule after the other with `tl.dock`, optimise each cluster in the gas phase,
# and check the bonds of glycine.

# %% [markdown] answer: Notes: Where does the zwitterion become stable?
# **Start.** One water molecule more in each pass of a loop; the atoms of glycine come first, so
# `bond_changes(glycine, result.molecule)` shows their bonds (the gained pairs with atom numbers
# above 9 are the O–H bonds of the water molecules):
#
# ```python
# cluster = glycine_water.molecule
# for n in range(1, 6):
#     cluster = tl.dock(cluster, "O", number=32).molecule
#     print(n, bond_changes(glycine, tl.optfreq(cluster).molecule))
# ```
#
# **Result.** With one to five water molecules, every cluster has lost bond (0, 7) and gained
# (4, 7): the proton has moved back to the carboxylate group, already during the docking. All
# five clusters are minima (lowest modes 32 to 71 cm⁻¹).
#
# **Explanation.** Each docking keeps the lowest of 32 optimised placements, and in the gas phase
# a cluster of neutral glycine with water lies lower than one with the zwitterion. Ab initio
# calculations find the zwitterion as a *local* minimum once two water molecules bridge its
# charged groups (J. H. Jensen and M. S. Gordon, J. Am. Chem. Soc. 117, 8159, 1995). A search for
# the lowest structure does not return such a minimum; it needs a start built for it, or the
# continuum. (`tl.microsolvate` does not help here: it optimises the bare zwitterion in the gas
# phase first.)

# %% [markdown]
# ### How many placements?
#
# Repeat Case 2 for the benzene dimer (`c1ccccc1`) with 1, 2, 4, 8, 16 and 32 placements and the
# seeds 1, 2 and 3. Compare the electronic energy of dimerisation and $\Delta_\mathrm{r}G$. When
# do the seeds agree?

# %% [markdown] answer: Notes: How many placements?
# **Start.** `tl.optfreq(tl.dock(benzene, benzene, number=4, seed=2))`, with
# `benzene = tl.optfreq(tl.Molecule.from_smiles("c1ccccc1"))`, and the reaction `"2 M -> D"` as in
# `dimerisation`; `.dE` is the change of the electronic energy.
#
# **Result** in kJ/mol, seeds 1, 2, 3:
#
# | placements | 1 | 4 | 8 | 16 | 32 |
# |---|---|---|---|---|---|
# | $\Delta\varepsilon_\text{el}$ | −17.2, −17.1, −17.2 | −17.2, −17.2, −17.1 | −17.2 (all) | −17.2 (all) | −17.2 (all) |
# | $\Delta_\mathrm{r}G$ | 2.2, 11.5, 11.3 | 2.2, 2.4, 13.1 | 10.1, 2.4, 10.3 | 10.1, −4.2, 10.3 | 10.1, 10.4, 19.0 |
#
# Several dimers show small imaginary modes (3i to 10i cm⁻¹).
#
# **Explanation.** The search converges at once in the quantity it minimises: every seed finds
# the same electronic energy within 0.1 kJ/mol. $\Delta_\mathrm{r}G$ scatters by more than
# 20 kJ/mol and does not settle with more placements. The six modes between the two molecules
# are very soft, and in the harmonic model their entropy depends strongly on tiny differences
# between nearly identical structures. With `vib="grimme"` the scatter shrinks only a little
# (12.8 to 24.8 kJ/mol). For a weakly bound complex, the soft modes limit $G$, not the search
# (Part 3).

# %% [markdown]
# ### Counting wells
#
# In Case 3, the conformer search of chloroacetic acid gives a conformational entropy. Compute
# `tl.refine(chloro_search).S_conf` and add it to the harmonic entropy of the torsion. Why does
# the sum come close to the free rotor?

# %% [markdown] answer: Notes: Counting wells
# **Start.** `S_harmonic + tl.refine(chloro_search).S_conf`, with `S_harmonic` from the repair cell.
#
# **Result.** Harmonic oscillator 21.1, one harmonic well plus $S_\text{conf}$ 32.6, free rotor
# 33.5 J/(mol K).
#
# **Explanation.** The search returns two conformers and counts each twice, because each has a
# mirror image. Four wells of nearly the same $G$ give a conformational entropy close to
# $N k_\mathrm{B}\ln 4 = 11.5$ J/(mol K). Counting wells is a coarse version of the free rotor,
# which covers the whole turn. But the scan shows only three wells: the shallow one at 0° (360°
# on the axis of the plot) was counted twice. On so flat a potential even the number of wells is ill-defined; the rotor needs
# no such number.

# %% [markdown]
# ### Automate the checklist
#
# Write a function `check(result, start)` that prints the number of imaginary modes, the number
# of modes below 100 cm⁻¹ and the bonds lost and gained. Apply it to the results of Cases 1 to 3.

# %% [markdown] answer: Notes: Automate the checklist
# **Start.** `np.sum(nu < 0)` counts the negative elements of an array `nu`:
#
# ```python
# def check(result, start):
#     nu = result.frequencies
#     print(np.sum(nu < 0), "imaginary,", np.sum((nu > 0) & (nu < 100)), "below 100 cm⁻¹,", bond_changes(start, result.molecule))
# ```
#
# For the dimers the start is the docked structure, `tl.dock(formamide, formamide, number=1, seed=3)`.
#
# **Result.**
#
# | result | imaginary | below 100 cm⁻¹ | bonds lost, gained |
# |---|---|---|---|
# | glycine, gas phase | 1 | 0 | (0, 7), (4, 7) |
# | glycine, water | 0 | 1 | none |
# | dimer A | 0 | 3 | none |
# | dimer B | 0 | 1 | none |
# | chloroacetic acid | 0 | 1 | none |
#
# **Explanation.** The function catches Case 1 at once. It flags soft modes in Cases 2 and 3,
# but it cannot tell that A is a poor minimum or that the torsion of chloroacetic acid is nearly
# free: that needs a second search and a scan.

# %% [markdown]
# ### Provoke a failure
#
# Find a molecule for which `tl.conformers(molecule, number=...)` returns lowest conformers of
# different energy for different numbers of starting structures. What makes it hard?

# %% [markdown] answer: Notes: Provoke a failure
# **Start.** `tl.conformers(molecule, number=5).lowest.energy`, for `number` = 2, 5, 10 and 50;
# the differences times `HARTREE_KJ_PER_MOL` give kJ/mol (`from thermolab.constants import
# HARTREE_KJ_PER_MOL`).
#
# **Result.** Energy of the lowest conformer relative to the search with 2 starting structures,
# in kJ/mol:
#
# | starting structures | 2 | 5 | 10 | 50 |
# |---|---|---|---|---|
# | 1-hexanol (`CCCCCCO`) | 0 | −5.8 | −8.0 | −8.4 |
# | diethylene glycol (`OCCOCCO`) | 0 | 0 | −11.5 | −11.5 |
#
# **Explanation.** Each torsion multiplies the number of conformers, so few starts cover little of
# them. Diethylene glycol is the harder case: five starts agree with two, which looks converged,
# and still miss the conformer with an internal hydrogen bond between the two OH groups,
# 11.5 kJ/mol lower. Agreement between two small searches proves nothing; the search has to
# grow until the lowest energy stops changing.
