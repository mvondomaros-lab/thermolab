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
# - check that a result is a minimum of the molecule you meant,
# - judge whether a structure search was thorough enough,
# - recognise a potential too flat for the harmonic oscillator,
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
# | look at the structure, or at its lowest mode | `viz.view(result)`, `viz.view(result, mode=0)` |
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
# Both optimisations converged. Small ions are solvated by several hundred kJ/mol
# (Part 6), water by 26 kJ/mol. For a molecule with two charged groups, $-55$ kJ/mol looks
# small, but not absurd. Suspects: the continuum model, the vibrational model, the gas-phase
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

# %% [markdown]
# The repair: real glycine is neutral in the gas and a zwitterion in water. The solvation free
# energy therefore belongs to the neutral molecule in its best gas-phase structure:

# %%
neutral = tl.Molecule.from_smiles("NCC(=O)O", name="neutral glycine")
neutral_gas = tl.optfreq(tl.conformers(neutral).lowest)
dG_repaired = tl.thermochemistry(glycine_water).G - tl.thermochemistry(neutral_gas).G
print(f"lowest wavenumber: {neutral_gas.frequencies[0]:.0f} cm⁻¹")
print(f"solvation free energy: {dG_repaired:.1f} kJ/mol")

# %%
tl.budget.add("wrong gas-phase structure", dG_solvation - dG_repaired, "glycine", part=8)

# %% [markdown]
# ## Case 2: Two colleagues, two answers
#
# Two colleagues compute the dimerisation of formamide, HCONH₂, with the same program and the
# same method. The only difference: each used another `seed`, the number that starts the random
# placement of the two molecules.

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
# A says that there is no dimer, B says that there is. Suspects: one structure is not a minimum,
# the soft modes of the dimers, the search.
#
# ### Exercise: Who is right?
#
# Test the suspects, and find out whether A, B or neither has the best structure.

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
# its own, and a result should be reported with how it was searched.

# %%
dG_search = dimerisation(dimer_A).dG - dimerisation(dimer_B).dG
tl.budget.add("docking: wrong minimum instead of the best", dG_search, "formamide dimer", part=8)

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
# Suspects: the DFT optimiser and its settings, or the molecule itself. Is there a
# structure to be found at all?
#
# ### Exercise: Chloroacetic acid
#
# Find out what the soft mode is, and how the energy changes along it. In the SMILES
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
# "the" minimum does not help. Take the torsion out of the harmonic sum and treat it as a
# rotor (Part 4).

# %% [markdown]
# How much does the model matter? The next cell computes the entropy of this one torsion
# as a harmonic oscillator and as a free rotor, as in Part 4, and the conformational
# entropy of the conformer ensemble, as in Part 5.

# %%
torsion_index, overlap = rotor.torsion_mode(chloro_result, 1, 3)
inertia = rotor.reduced_inertia(chloro_result.molecule, 1, 3)  # kg m²
S_harmonic = thermo.oscillator_entropy(chloro_result.frequencies[torsion_index], T) * N_A
S_free = thermo.free_rotor(inertia, T, sigma=1).S * N_A
S_conf = tl.refine(chloro_search).S_conf

print(f"harmonic oscillator:         S = {S_harmonic:.1f} J/(mol K)")
print(f"free rotor:                  S = {S_free:.1f} J/(mol K)")
print(f"one harmonic well + S_conf:  S = {S_harmonic + S_conf:.1f} J/(mol K)")

# %% [markdown]
# The harmonic oscillator misses 12 J/(mol K), which is 3.7 kJ/mol in $G$ from a single mode.
#
# **Question.** One harmonic well plus the conformational entropy comes close to the free
# rotor. Why?

# %% [markdown] answer
# The search returns two conformers and counts each twice, because each has a mirror image. Four
# wells of nearly the same $G$ give a conformational entropy close to
# $N k_\mathrm{B}\ln 4 = 11.5$ J/(mol K). Counting wells is a coarse version of the free rotor,
# which spreads over the whole turn. But look at your scan: it shows only three wells. The shallow
# one at 0° was counted twice. On so flat a potential even the number of wells is
# ill-defined; the rotor needs no such number.

# %%
tl.budget.add("flat torsion: harmonic instead of free rotor", -T * (S_harmonic - S_free) / 1000, "chloroacetic acid", part=8)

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
# Every part has added entries to the error budget; the plot shows those of the parts you
# have run. Each entry is the effect for one example, not a general error bar. Bars to the
# right of the dashed line change $K$ by more than a factor of 10.

# %%
tl.budget.plot();

# %% [markdown]
# **Question.** Which of your entries would a check of a single calculation have revealed?

# %% [markdown] answer
# Those that come from a wrong structure or a wrong model of the motion: the gas-phase structure
# of glycine, the docking search and the flat torsion of this part, the single conformer of hexane
# (Part 5), and the soft modes of Parts 3 and 4. The wavenumbers, a second search or a scan
# show them. The largest entries usually come from the electronic energy (Part 2) and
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
# - **Where does the zwitterion become stable?** Add explicit water molecules to the glycine zwitterion in the gas phase (`tl.microsolvate`, Part 7). How many are needed before it survives an optimisation without a continuum?
# - **How many placements?** Repeat Case 2 for the benzene dimer with 1, 2, 4 and 8 placements and three seeds each. When do the seeds agree within 0.5 kJ/mol?
# - **Automate the checklist.** Write a function `check(result, start)` that prints the number of imaginary modes, the number of modes below 100 cm⁻¹ and the bonds lost and gained (`np.sum(nu < 0)` counts the negative elements of an array `nu`). Apply it to every result of this part.
# - **Provoke a failure.** Find a molecule for which `tl.conformers(molecule, number=...)` returns different lowest conformers for different numbers of starting structures, or a reaction for which GFN2-xTB gives the wrong sign of $\Delta_\mathrm{r}G$. What made it hard?

# %% [markdown] answer: Notes on these questions
# Zwitterion: ab initio calculations find it a local minimum once two water molecules are
# added (J. H. Jensen and M. S. Gordon, J. Am. Chem. Soc. 117, 8159, 1995); the number
# depends on where the molecules sit, so repeat the microsolvation with more than one
# arrangement. Benzene dimer: with GFN2-xTB two placements already agree within
# 0.5 kJ/mol; one seed with a single placement ends 7 kJ/mol above the others.
