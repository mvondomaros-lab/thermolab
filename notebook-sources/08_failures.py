# %% [markdown]
# # Part 8 · When calculations go wrong
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Recognise a calculation that finished without an error message and is
# wrong anyway. After this part you can
#
# - tell a minimum from a saddle point and leave the saddle,
# - notice when a molecule changed its identity during an optimisation,
# - judge whether a structure search was thorough enough,
# - recognise a flat potential, where "the structure" stops being a useful idea,
# - run a short list of checks before you trust a free energy.
#
# The failures collected here produce no error message: every one of them produced a
# number. All of them occurred while this workshop was being prepared.
#
# The first cell loads what this part needs:
#
# - NumPy, and matplotlib (`plt`) for one plot;
# - ThermoLab as `tl`; its modules `rotor` (bonds and torsions), `thermo` (the formulas of the contributions) and `viz` (3D views);
# - the constants $N_\mathrm{A}$, $R$ and the Hartree in kJ/mol (table at the end of Part 0).

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, N_A, R

T = 298.15  # K

# %% [markdown]
# ## A stationary point that is not a minimum
#
# Dock two acetic acid molecules and compute the wavenumbers of the dimer.

# %%
acid = tl.Molecule.from_smiles("CC(=O)O", name="acetic acid")
acid_conformers = tl.conformers(acid)
acid_result = tl.optfreq(acid_conformers.lowest)
acid_docked = tl.dock(acid_result, acid_result, number=32)
acid_dimer = tl.optfreq(acid_docked)
print("lowest modes / cm⁻¹:", np.round(acid_dimer.frequencies[:5]))

# %% [markdown]
# The optimisation converged: all forces vanish. But one wavenumber is imaginary
# (printed as a negative number). The structure sits on a ridge. Look at the mode:

# %%
viz.view(acid_dimer, mode=0)

# %% [markdown]
# A methyl group stands on top of its torsion barrier. The optimiser does not
# notice, because exactly on the ridge there is no force pushing sideways.
#
# If you evaluate the thermochemistry anyway, ThermoLab warns and leaves the
# imaginary mode out of the vibrational sum (the warning appears below the cell):

# %%
dimer_on_saddle = tl.thermochemistry(acid_dimer, vib="grimme")

# %% [markdown]
# `tl.to_minimum` steps along the imaginary mode and optimises again. The next cell
# compares the two stationary points ("saddle" minus "minimum"):

# %%
acid_dimer_minimum = tl.to_minimum(acid_dimer)
dimer_in_minimum = tl.thermochemistry(acid_dimer_minimum, vib="grimme")

dE_saddle = (acid_dimer.energy - acid_dimer_minimum.energy) * HARTREE_KJ_PER_MOL
dH_saddle = dimer_on_saddle.H - dimer_in_minimum.H
dS_saddle = dimer_on_saddle.S - dimer_in_minimum.S
dG_saddle = dimer_on_saddle.G - dimer_in_minimum.G

print("lowest modes of the minimum / cm⁻¹:", np.round(acid_dimer_minimum.frequencies[:5]))
print(f"saddle:  point group {acid_dimer.molecule.point_group()}, σ = {acid_dimer.molecule.symmetry_number}")
print(f"minimum: point group {acid_dimer_minimum.molecule.point_group()}, σ = {acid_dimer_minimum.molecule.symmetry_number}")
print(f"ΔE_el = {dE_saddle:.2f} kJ/mol")
print(f"ΔH = {dH_saddle:.2f} kJ/mol")
print(f"ΔS = {dS_saddle:.2f} J/(mol K)")
print(f"ΔG = {dG_saddle:.2f} kJ/mol")
print(f"N k_B T ln 2 = {R * T * np.log(2) / 1000:.2f} kJ/mol")

# %% [markdown]
# **Questions.** The electronic energy barely changed, the free energy did. Which
# differences between the two structures enter $\Delta G$? And why is a program that
# silently drops imaginary modes more dangerous than one that stops?

# %% [markdown] answer
# Two differences enter. First, the saddle point has one vibrational mode less in the
# sum: at the minimum this mode is a soft vibration of about 20 cm⁻¹ with a thermal
# energy of about $k_\mathrm{B}T$ per molecule and an entropy of several J/(mol K).
# Second, the minimum has the higher symmetry, $C_2$ instead of $C_1$: its
# $\sigma = 2$ lowers $S$ by $N k_\mathrm{B}\ln 2$ and raises $G$ by
# $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol. The two effects partly cancel here, so the
# net $\Delta G$ is small; in another molecule they need not cancel. A program that
# drops the mode silently produces a plausible number with one degree of freedom
# missing and the wrong symmetry number; a program that stops makes you look.

# %% [markdown]
# The error budget records the effect of evaluating $G$ at the saddle point:

# %%
tl.budget.add("saddle point instead of the minimum", dG_saddle, "acetic acid dimer, methyl group on its barrier", "one soft mode missing, σ = 1 instead of 2", part=8)

# %% [markdown]
# **A spurious imaginary mode.** The opposite also happens. When the
# reference data for Part 7 were prepared, $\mathrm{OH^-(H_2O)_2}$ kept one mode at
# $-20\ \mathrm{cm^{-1}}$ through twelve rounds of displacing and reoptimising, while
# the energy moved by less than 0.01 kJ/mol. On a finer DFT integration grid the
# same structure has its lowest mode at $+37\ \mathrm{cm^{-1}}$: the "saddle point"
# was numerical noise. For very soft modes, check the numerical settings (integration
# grid, convergence thresholds) before you conclude anything about the structure.

# %% [markdown]
# ## A molecule that changed during the optimisation
#
# Glycine exists as a zwitterion, ⁺H₃N–CH₂–COO⁻, in water. In SMILES, atoms in
# square brackets carry exactly the hydrogen atoms and the charge written inside:
# `[NH3+]` is an NH₃⁺ group, `[O-]` an O⁻ (box *SMILES* at the end of Part 0). Optimise the
# zwitterion in the gas phase and in the continuum model of water (Part 6):

# %%
glycine_start = tl.Molecule.from_smiles("[NH3+]CC(=O)[O-]", name="glycine zwitterion")
glycine_gas = tl.optfreq(glycine_start)
glycine_water = tl.optfreq(glycine_start, solvent="water")

# %% [markdown]
# Whether the molecule kept its identity shows in its bonds. `rotor.bonds(molecule)`
# lists the bonded atom pairs, as pairs of atom numbers. The heavy atoms are
# numbered from 0 in the order of the SMILES string (N 0, C 1, C 2, O 3, O 4), the
# hydrogen atoms follow. The
# function `bond_changes` compares the lists of two structures and returns two
# lists: the bonds that disappeared and the bonds that appeared. A function that
# returns two values is called as `lost, gained = bond_changes(...)`. You do not
# need to understand the code inside `bond_changes`.

# %%
def bond_changes(before, after):
    """Bonds (pairs of atom numbers) that disappeared and appeared between two structures."""
    old = set(rotor.bonds(before))
    new = set(rotor.bonds(after))
    return sorted(old - new), sorted(new - old)


gas_lost, gas_gained = bond_changes(glycine_start, glycine_gas.molecule)
water_lost, water_gained = bond_changes(glycine_start, glycine_water.molecule)

print(f"gas phase:    bonds lost {gas_lost}, gained {gas_gained}, lowest mode {glycine_gas.frequencies[0]:.0f} cm⁻¹")
print(f"water (ALPB): bonds lost {water_lost}, gained {water_gained}, lowest mode {glycine_water.frequencies[0]:.0f} cm⁻¹")

# %%
viz.view(glycine_gas)

# %% [markdown]
# In the gas phase a proton moved from nitrogen (atom 0) to oxygen (atom 4) during
# the optimisation: the result is neutral glycine, and in addition a saddle point.
# The zwitterion is not a minimum without a solvent. Nothing was reported; the
# output says "optimisation converged". Any free energy "of the zwitterion in the
# gas phase" computed from this result would be meaningless.
#
# ### Exercise · A check for every result
#
# Collect the checks of the two sections above in one function. It receives a
# label, a result and the structure the calculation started from, and prints the
# point group and $\sigma$, the number of imaginary modes, the number of soft modes
# (0 to 100 cm⁻¹), and the bonds lost and gained. Complete the two lines marked
# with TODO; the four calls at the end apply the function to the results of this
# part. For glycine in the gas phase you should get one imaginary mode, no mode
# below 100 cm⁻¹, and the bond (0, 7) lost, (4, 7) gained; for the minimum of the
# dimer, no imaginary mode, four modes below 100 cm⁻¹ and no change of bonds.
#
# Two NumPy tools count modes. `nu < 0` compares every element of the array `nu`
# with 0 and gives an array of `True` and `False`; `np.sum` counts the `True`
# values. `&` requires two conditions at once: `(nu > 0) & (nu < 100)`, with the
# parentheses.

# %%
def check(label, result, start):
    """Print a short diagnosis of a calculation result and the structure it started from."""
    nu = result.frequencies
    n_imaginary = np.sum(nu < 0)
    # HINT: `n_soft` counts like `n_imaginary`, with the two conditions "above 0" and "below 100" joined by `&` as in the text.
    # HINT: For the bonds, call `bond_changes` as in the glycine cell: the starting structure first, then the molecule of the result, `result.molecule`.
    n_soft = np.sum((nu > 0) & (nu < 100))  # BLANK
    lost, gained = bond_changes(start, result.molecule)  # BLANK

    print(f"{label}: point group {result.molecule.point_group()}, σ = {result.molecule.symmetry_number}")
    print(f"  imaginary modes: {n_imaginary:d}")
    print(f"  modes below 100 cm⁻¹: {n_soft:d}")
    print(f"  bonds lost: {lost}, gained: {gained}")


check("glycine, gas phase", glycine_gas, glycine_start)
check("glycine, water", glycine_water, glycine_start)
check("acetic acid dimer, first structure", acid_dimer, acid_docked.molecule)
check("acetic acid dimer, after tl.to_minimum", acid_dimer_minimum, acid_docked.molecule)

# %% [markdown]
# **Question.** Which of the four results can be used for a free energy, and what
# does the count of soft modes tell you about the vibrational model?

# %% [markdown] answer
# Glycine in water and the minimum of the acetic acid dimer: both are minima with
# the intended bonding. The gas-phase glycine is a different molecule, and the first
# dimer structure is a saddle point. All usable results have modes below 100 cm⁻¹,
# for which the harmonic entropy is unreliable: use and state a quasi-RRHO model
# (Part 3), or a rotor model where a mode is a torsion (Part 4).

# %% [markdown]
# ## An incomplete search
#
# `tl.dock` and `tl.conformers` try a limited number of starting structures. With too
# few, the answer depends on chance. `tl.dock(..., number=1, seed=2)` optimises a
# single random placement; `seed` selects another set of random placements. The
# function `binding_energy` returns the electronic binding energy of the lowest
# complex that `tl.dock` finds.
#
# The loop `for number in (1, 2, 8, 32):` runs the indented lines once for each of
# the four values. Each line of the output docks the formic acid dimer three times,
# with three different seeds:

# %%
def binding_energy(monomer, number, seed):
    """Electronic binding energy (kJ/mol) of the lowest complex found from `number` placements."""
    complex_result = tl.dock(monomer, monomer, number=number, seed=seed)
    return (complex_result.energy - 2 * monomer.energy) * HARTREE_KJ_PER_MOL


formic = tl.Molecule.from_smiles("OC=O", name="formic acid")
formic_result = tl.optfreq(formic)

for number in (1, 2, 8, 32):
    formic_e1 = binding_energy(formic_result, number, seed=1)
    formic_e2 = binding_energy(formic_result, number, seed=2)
    formic_e3 = binding_energy(formic_result, number, seed=3)
    print(f"placements: {number:2d}, seeds 1, 2, 3: {formic_e1:6.1f} {formic_e2:6.1f} {formic_e3:6.1f} kJ/mol")

# %% [markdown]
# One of the single-placement runs ends in a complex with one hydrogen bond
# instead of two, almost 50 kJ/mol above the best. It is a minimum like the other; a
# frequency calculation would find nothing wrong with it.
#
# ### Exercise · How many docking runs?
#
# Repeat the comparison for the benzene dimer, with 1, 2, 4, 8 and 32 placements.
# The line for the first seed is written out. How many placements does it take until
# the three seeds agree within 0.5 kJ/mol?

# %%
benzene = tl.Molecule.from_smiles("c1ccccc1", name="benzene")
benzene_result = tl.optfreq(benzene)

for number in (1, 2, 4, 8, 32):
    benzene_e1 = binding_energy(benzene_result, number, seed=1)
    # HINT: The two lines follow the line for `benzene_e1`; only the seed changes.
    # HINT: Compare with the loop for formic acid: the second line uses `seed=2`, the third `seed=3`.
    benzene_e2 = binding_energy(benzene_result, number, seed=2)  # BLANK
    benzene_e3 = binding_energy(benzene_result, number, seed=3)  # BLANK
    print(f"placements: {number:2d}, seeds 1, 2, 3: {benzene_e1:6.1f} {benzene_e2:6.1f} {benzene_e3:6.1f} kJ/mol")

# %% [markdown]
# **Question.** What does your answer suggest for a complex of two large, flexible
# molecules?

# %% [markdown] answer
# For benzene, two placements already agree within 0.5 kJ/mol; with one placement,
# one seed ends 7 kJ/mol above the others. A handful of placements suffices for two
# small rigid molecules with one dominant binding motif. The number of distinct
# arrangements grows steeply with size and flexibility; for such systems a converged
# search is a project of its own, and the result should be reported together with
# how it was searched.

# %% [markdown]
# ## A potential too flat for "the structure"
#
# Chloroacetic acid, ClCH₂–COOH. While Part 6 was being prepared, a density
# functional optimisation of this molecule ended with an imaginary mode of
# 60i cm⁻¹, and four attempts to leave the saddle point returned to it. The reason
# shows in a scan of the Cl–C–C=O torsion. In the SMILES `OC(=O)CCl` the atoms are
# numbered in the order they are written: O 0, C 1, O 2, C 3, Cl 4. The torsion is
# the dihedral angle of the atoms 4, 3, 1, 2.

# %%
chloro = tl.Molecule.from_smiles("OC(=O)CCl", name="chloroacetic acid")
chloro_conformers = tl.conformers(chloro)
chloro_result = tl.optfreq(chloro_conformers.lowest)
chloro_angles, chloro_energies, chloro_structures = tl.scan(chloro_result, (4, 3, 1, 2), steps=37)
chloro_barrier = chloro_energies.max()  # kJ/mol
print(f"highest point of the scan: {chloro_barrier:.1f} kJ/mol;  N k_B T = {R * T / 1000:.2f} kJ/mol")

fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
ax.plot(chloro_angles, chloro_energies, "o-", ms=3)
ax.axhline(R * T / 1000, color="0.5", ls="--", lw=0.8)
ax.set_ylim(0, 4)
ax.set_xlabel("Cl–C–C=O dihedral / degree")
ax.set_ylabel("V / kJ mol$^{-1}$");

# %% [markdown]
# The conformer search finds two minima; the loop prints the two lowest wavenumbers
# of each:

# %%
for member in chloro_conformers.members:
    member_result = tl.optfreq(member)
    print(f"{member.name}: lowest modes {np.round(member_result.frequencies[:2])} cm⁻¹")
chloro_conformers.table()

# %% [markdown]
# Over the full turn the potential stays below $N k_\mathrm{B}T$ (dashed line). The
# molecule turns almost freely. Whether a particular angle comes out as a shallow
# minimum or a shallow saddle depends on the method and on numerical noise, and
# neither answer describes the motion.
#
# The next cell finds the normal mode of the torsion about the C1–C3 bond and its
# reduced moment of inertia (as in Part 4), and the conformational entropy of the
# ensemble of harmonic wells (as in Part 5):

# %%
torsion_index, torsion_overlap = rotor.torsion_mode(chloro_result, 1, 3)
torsion_inertia = rotor.reduced_inertia(chloro_result.molecule, 1, 3)  # kg m²
nu_torsion = chloro_result.frequencies[torsion_index]  # cm⁻¹
barrier_J = chloro_barrier * 1000 / N_A  # J per molecule
chloro_ensemble = tl.refine(chloro_conformers)
S_conf_chloro = chloro_ensemble.S_conf  # J/(mol K)

print(f"torsion: mode {torsion_index} at {nu_torsion:.0f} cm⁻¹ (overlap {torsion_overlap:.2f})")
print(f"reduced moment of inertia: {torsion_inertia:.2e} kg m²")
print(f"conformational entropy of the ensemble: {S_conf_chloro:.1f} J/(mol K)")

# %% [markdown]
# ### Exercise · Models for a flat torsion
#
# Compute the entropy of this one degree of freedom in the four models of Parts 3
# and 4. The functions of `thermo`, as there:
#
# - harmonic oscillator: `thermo.oscillator_entropy(nu, T)`, the entropy itself;
# - Grimme's interpolation: `thermo.grimme_entropy(nu, T)`, the same values;
# - hindered rotor: `thermo.hindered_rotor(barrier_J, inertia, T, fold=n)`, with the barrier in J per molecule; its entropy is `.S`;
# - free rotor: `thermo.free_rotor(inertia, T, sigma=n)`, again with `.S`.
#
# For the hindered rotor use a single cosine with the scanned barrier (`fold=1`:
# one maximum per turn), for the free rotor $\sigma = 1$. All four return values
# per molecule; `* N_A` gives them per mole. The first line is written out. You
# should get 33.2 J/(mol K) for the hindered rotor.

# %%
# HINT: Each line follows its pattern in the list above the cell. The values of this torsion are `nu_torsion`, `barrier_J` (in J per molecule), `torsion_inertia` and `T`.
# HINT: `thermo.grimme_entropy` takes `nu_torsion` and `T` as in the first line. The two rotors return a contribution: write `.S` after the closing parenthesis, then `* N_A`; the last value is `fold=1` or `sigma=1`.
S_harmonic = thermo.oscillator_entropy(nu_torsion, T) * N_A
S_grimme = thermo.grimme_entropy(nu_torsion, T) * N_A  # BLANK
S_hindered = thermo.hindered_rotor(barrier_J, torsion_inertia, T, fold=1).S * N_A  # BLANK
S_free = thermo.free_rotor(torsion_inertia, T, sigma=1).S * N_A  # BLANK

print(f"harmonic oscillator:      S = {S_harmonic:.1f} J/(mol K)")
print(f"Grimme's interpolation:   S = {S_grimme:.1f} J/(mol K)")
print(f"hindered rotor:           S = {S_hindered:.1f} J/(mol K)")
print(f"free rotor:               S = {S_free:.1f} J/(mol K)")
print(f"harmonic well + S_conf:   S = {S_harmonic + S_conf_chloro:.1f} J/(mol K)")

# %% [markdown]
# **Question.** Which model would you use, and how reliable is the harmonic
# treatment of *either* stationary point?

# %% [markdown] answer
# A rotor: the barrier is below $N k_\mathrm{B}T$, so the free rotor, or the hindered
# rotor with the scanned potential, describes the motion; the two agree within
# 0.5 J/(mol K). The rotor carries about 12 J/(mol K) more than one harmonic well,
# almost 4 kJ/mol in $G$ from a single mode. Grimme's interpolation lowers the
# entropy here. For a mode this soft it uses almost only its free-rotor entropy, but
# with the moment of inertia that belongs to the wavenumber,
# $I = h/(8\pi^2 c\tilde\nu) \approx 6\times10^{-48}$ kg m² at 45 cm⁻¹, about 80 times
# smaller than the reduced moment of inertia of the actual torsion. The conformer picture recovers most of the difference: one harmonic
# well plus the conformational entropy of the ensemble comes close to the rotor
# value. These are two descriptions of the same motion; use one of them, not both.
# The failed optimisation does not call for more effort to find the minimum: this
# mode is not a vibration. Take the structure as it is, take the torsion out of the
# harmonic sum and replace it by a rotor (`replace={torsion_index: ...}`, Part 4).

# %% [markdown]
# The effect on $G$ of treating the torsion as a harmonic oscillator, from the
# entropy term $-T\Delta S$ alone:

# %%
dG_flat_torsion = -T * (S_harmonic - S_free) / 1000  # kJ/mol
print(f"ΔG = {dG_flat_torsion:.2f} kJ/mol")
tl.budget.add("flat torsion: harmonic instead of free rotor", dG_flat_torsion, "chloroacetic acid, Cl-C-C=O", "barrier below k_B T; -T ΔS only", part=8)

# %% [markdown]
# ## A wrong answer that passes every check
#
# Recall 1,2-difluoroethane from Part 5: all structures are true minima, nothing
# changed identity, the search is complete, and the populations are still the wrong
# way round, because the fast method orders the conformers wrongly. In the loop,
# `zip` takes one conformer and its population at a time; the gauche conformer is
# the chiral one.

# %%
dfe = tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane")
dfe_conformers = tl.conformers(dfe)
dfe_ensemble = tl.refine(dfe_conformers)

for member, dG_member, p_member in zip(dfe_ensemble.members, dfe_ensemble.relative, dfe_ensemble.populations):
    kind = "gauche" if member.molecule.is_chiral else "anti"
    print(f"GFN2-xTB, {kind}: G - G_min = {dG_member:.2f} kJ/mol, population {p_member:.2f}")
print("measured: gauche lies 2.4–3.4 kJ/mol below anti")

# %% [markdown]
# No check on a single calculation reveals an error of the method. Only a
# comparison does: with a better method, with a measurement, or with a similar
# case where the answer is known.
#
# ## Before you trust a free energy
#
# | Check | How | Part |
# |---|---|---|
# | Is it a minimum? | no imaginary modes; otherwise `tl.to_minimum` | 3, 8 |
# | Is a small imaginary mode real? | repeat with a finer grid and tighter convergence | 8 |
# | Is it still the molecule I meant? | compare bonds before and after | 8 |
# | Is it the right minimum? | conformer or docking search, repeated with more starts | 5, 8 |
# | Are there soft modes? | count modes below 100 cm⁻¹; choose and state the model | 3, 4 |
# | Is a mode a rotor? | scan it; compare the barrier with $k_\mathrm{B}T$ | 4, 8 |
# | Is the symmetry number right? | point group of the final structure | 1, 8 |
# | Which defaults did the program apply? | recompute from its wavenumbers | 3 |
# | Is the method good enough for this question? | better method, measurement, known similar case | 2, 5, 6 |
#
# ## Your error budget
#
# Every part has added the effects it examined to the error budget. The table
# shows what you computed: the entries of all parts you have run, in the order of
# the parts. A part or an exercise you skipped has no row; running a cell again
# replaces its row. Each entry is the effect for one example, not a general error bar.

# %%
tl.budget.table()

# %% [markdown]
# **Question.** Which of your entries exceed 5.7 kJ/mol, a factor of 10 in $K$?
# Which of them would a check of a single calculation have revealed?

# %% [markdown] answer
# The answer depends on the parts you ran. In a complete run the largest entries
# come from the electronic energy (Part 2) and from the continuum solvation of ions
# (Part 6); the entries for soft modes, rotors, conformers and the failures of this
# part are a few kJ/mol each, and several of them together can still exceed a factor
# of 10. Only the failures of this part show up in checks of a single calculation:
# imaginary modes, changed bonds, a scan. Errors of the method and of the solvation
# model need a comparison with a better method or a measurement.

# %% [markdown]
# ## What to take away
#
# - "Converged" means the forces vanish. It does not mean minimum, intended molecule, or best structure.
# - Check wavenumbers and bonding after every optimisation; repeat searches with more starting points.
# - When a potential is flat on the scale of $k_\mathrm{B}T$, change the model instead of refining the structure.
# - Errors of the method survive all internal checks. Validate against something known.

# %% [markdown]
# ## Going further (open)
#
# - **Automate the checklist.** Extend your `check` function: detect likely rotors (soft modes with a large overlap in `rotor.torsion_mode` for every single bond), repeat the docking with another seed and compare, flag chiral conformers without a mirror image in an ensemble.
# - **Where does the zwitterion become stable?** Add explicit water molecules to the glycine zwitterion in the gas phase (`tl.microsolvate`, Part 7). How many are needed before it survives an optimisation without a continuum?
# - **Provoke a failure.** Find a molecule for which `tl.conformers(molecule, number=...)` returns different lowest conformers for different numbers of starting structures, or a reaction for which GFN2-xTB gives the wrong sign of $\Delta_\mathrm{r}G$. What made it hard?
# - **Tight or loose?** Optimise the benzene dimer with `thermolab.engines.xtb.run(molecule, "optfreq", level="loose")` and with `level="verytight"`. How do the lowest wavenumbers, and with them $G$, respond?

# %% [markdown] answer: Notes on these questions
# Rotors: a torsion mode typically has an overlap above 0.8 with the rigid rotation
# of one group; check the barrier with a scan before you replace the mode. Zwitterion:
# ab initio calculations find it a local minimum once two water molecules are
# added (J. H. Jensen and M. S. Gordon, J. Am. Chem. Soc. 117, 8159, 1995); the
# number depends on where the molecules sit, so repeat the microsolvation with more
# than one arrangement. Loose and tight: the soft intermolecular modes respond most,
# and with them the entropy; the stiff modes hardly change.
