# %% [markdown]
# # Part 8 · When calculations go wrong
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
# Programs fail loudly when they crash. The failures collected here are quiet:
# every one of them produced a number. All happened while this workshop was being
# prepared.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, N_A, R
from thermolab.engines import conformers as search

T0 = 298.15

# %% [markdown]
# ## 1 · A stationary point that is not a minimum
#
# Dock two acetic acid molecules and compute the wavenumbers of the dimer.

# %%
acid = tl.optfreq(tl.conformers(tl.Molecule.from_smiles("CC(=O)O", name="acetic acid")).lowest)
dimer = tl.optfreq(tl.dock(acid, acid, number=32))
print("lowest modes / cm⁻¹:", np.round(dimer.frequencies[:5]))

# %% [markdown]
# The optimisation converged: all forces vanish. But one wavenumber is imaginary
# (printed as a negative number). The structure sits on a ridge. Look at the mode:

# %%
viz.view(dimer, mode=0)

# %% [markdown]
# A methyl group stands on top of its torsion barrier. The optimiser does not
# notice, because exactly on the ridge there is no force pushing sideways.
#
# If you evaluate the thermochemistry anyway, thermolab warns and leaves the mode
# out. `to_minimum` steps along the imaginary mode and optimises again:

# %%
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    on_saddle = tl.thermochemistry(dimer, vib="grimme")
print(caught[0].message)

minimum = tl.to_minimum(dimer)
in_minimum = tl.thermochemistry(minimum, vib="grimme")
print("\nlowest modes / cm⁻¹:", np.round(minimum.frequencies[:5]))
print(f"energy lowered by {(dimer.energy - minimum.energy) * HARTREE_KJ_PER_MOL:.2f} kJ/mol")
print(f"G changes by {in_minimum.G - on_saddle.G:+.2f} kJ/mol, S by {in_minimum.S - on_saddle.S:+.1f} J/(mol K)")

# %% [markdown]
# **Question.** The energy barely changed, the free energy did. Why? And why is a
# program that silently drops imaginary modes more dangerous than one that stops?

# %% [markdown] solution
# The saddle lies only a fraction of a kJ/mol above the minimum, but the mode that
# was left out is a soft one and carries several J/(mol K) of entropy. A silent drop
# produces a plausible number with one degree of freedom missing.

# %%
tl.budget.add("saddle point taken for a minimum", on_saddle.G - in_minimum.G, "acetic acid dimer, methyl group on its barrier", "one soft mode missing")

# %% [markdown]
# **An imaginary mode that was none.** The opposite also happens. When the
# reference data for Part 7 were prepared, $\mathrm{OH^-(H_2O)_2}$ kept one mode at
# $-20\ \mathrm{cm^{-1}}$ through twelve rounds of displacing and reoptimising, while
# the energy moved by less than 0.01 kJ/mol. On a finer DFT integration grid the
# same structure has its lowest mode at $+37\ \mathrm{cm^{-1}}$: the "saddle point"
# was numerical noise. For very soft modes, check the numerical settings (integration
# grid, convergence thresholds) before you conclude anything about the structure.

# %% [markdown]
# ## 2 · The molecule you get is not the molecule you asked for
#
# Glycine exists as a zwitterion, ⁺H₃N–CH₂–COO⁻, in water. Ask for it in the gas
# phase and in the continuum:

# %%
start = tl.Molecule.from_smiles("[NH3+]CC(=O)[O-]", name="glycine zwitterion")
gas = tl.optfreq(start)
water = tl.optfreq(start, solvent="water")


def bond_changes(before, after):
    """Bonds (pairs of atom indices) that disappeared and appeared between two structures."""
    old, new = set(rotor.bonds(before)), set(rotor.bonds(after))
    return sorted(old - new), sorted(new - old)


for label, result in (("gas phase", gas), ("water (ALPB)", water)):
    lost, gained = bond_changes(start, result.molecule)
    print(f"{label:13s} bonds lost: {lost}, gained: {gained}, lowest mode: {result.frequencies[0]:.0f} cm⁻¹")

# %%
viz.view(gas)

# %% [markdown]
# In the gas phase a proton moved from nitrogen to oxygen during the
# optimisation: the result is neutral glycine (and a saddle point on top of that).
# The zwitterion is not a minimum without a solvent. Nothing was reported; the
# output says "optimisation converged".
#
# **Exercise.** Any free energy "of the zwitterion in the gas phase" computed from
# this result would be meaningless. Write a function that compares a result with
# its starting structure and reports the problems of sections 1 and 2.

# %%
def check(result, start=None, soft=100.0):
    """Print a short diagnosis of a calculation result."""
    # BEGIN SOLUTION
    # HINT: Three things to report: (1) (result.frequencies < 0).sum() imaginary modes, (2) the number of modes between 0 and `soft`, (3) if a starting structure is given, bond_changes(start, result.molecule). Print one line each; also the point group and symmetry number are worth a line.
    nu = result.frequencies
    problems = []
    if (nu < 0).any():
        problems.append(f"{int((nu < 0).sum())} imaginary mode(s): {np.round(nu[nu < 0])} cm⁻¹ -> not a minimum")
    n_soft = int(((nu > 0) & (nu < soft)).sum())
    if n_soft:
        problems.append(f"{n_soft} mode(s) below {soft:g} cm⁻¹ -> harmonic entropy unreliable")
    if start is not None:
        lost, gained = bond_changes(getattr(start, "molecule", start), result.molecule)
        if lost or gained:
            problems.append(f"bonding changed: lost {lost}, gained {gained} -> a different molecule")
    m = result.molecule
    print(f"{m.name or m.formula}: point group {m.point_group()}, σ = {m.symmetry_number}")
    for line in problems or ["no problems found"]:
        print("  -", line)
    # END SOLUTION


check(gas, start)
check(water, start)
check(dimer)
check(minimum)

# %% [markdown]
# ## 3 · A search that did not search
#
# `dock` and `conformers` try a limited number of starting structures. With too
# few, the answer depends on luck. Dock the formic acid dimer with a single
# placement, three times with different random numbers:

# %%
formic = tl.optfreq(tl.Molecule.from_smiles("OC=O", name="formic acid"))


def binding_energies(monomer, number, seeds=(1, 2, 3)):
    """Binding energy (kJ/mol) of the best complex found, for several random seeds."""
    return [
        round((search.dock(monomer.molecule, monomer.molecule, number=number, seed=seed)[0].energy - 2 * monomer.energy) * HARTREE_KJ_PER_MOL, 1)
        for seed in seeds
    ]


pd.DataFrame({number: binding_energies(formic, number) for number in (1, 2, 8, 32)}, index=["seed 1", "seed 2", "seed 3"])

# %% [markdown]
# One of the single-placement runs ends in a complex with one hydrogen bond
# instead of two, 50 kJ/mol above the best. It is a perfectly good minimum; a
# frequency calculation would find nothing wrong with it.
#
# **Exercise.** Repeat for the benzene dimer (`tl.optfreq("c1ccccc1")`). How many
# placements does it take until three seeds agree within 0.5 kJ/mol? What does the
# answer suggest for a complex of two large, flexible molecules?

# %%
# BEGIN SOLUTION
# HINT: Reuse binding_energies with the benzene monomer and numbers such as 1, 2, 4, 8, 32; put the lists into a DataFrame as above.
benzene = tl.optfreq(tl.Molecule.from_smiles("c1ccccc1", name="benzene"))
pd.DataFrame({number: binding_energies(benzene, number) for number in (1, 2, 4, 8, 32)}, index=["seed 1", "seed 2", "seed 3"])
# END SOLUTION

# %% [markdown] solution
# A handful of placements suffices for two small rigid molecules with one dominant
# binding motif. The number of distinct arrangements grows steeply with size and
# flexibility; for such systems a converged search is a project of its own, and
# the result should be reported together with how it was searched.

# %% [markdown]
# ## 4 · A potential too flat for "the structure"
#
# Chloroacetic acid, ClCH₂–COOH. While preparing Part 6, a density functional
# optimisation of this molecule ended with an imaginary mode of 60i cm⁻¹, and four
# attempts to leave the saddle point returned to it. The reason shows in a scan of
# the Cl–C–C=O torsion:

# %%
chloro = tl.Molecule.from_smiles("OC(=O)CCl", name="chloroacetic acid")
ensemble = tl.conformers(chloro)
lowest = tl.optfreq(ensemble.lowest)
angles, energies, structures = tl.scan(lowest, (4, 3, 1, 2), steps=37)

fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
ax.plot(angles, energies, "o-", ms=3)
ax.axhline(R * T0 / 1e3, color="0.5", ls="--", lw=0.8)
ax.set_ylim(0, 4)
ax.set_xlabel("Cl–C–C=O dihedral / degree")
ax.set_ylabel("V / kJ mol$^{-1}$");

# %%
print(ensemble.table().round(2))
for member in ensemble.members:
    result = tl.optfreq(member)
    print(f"{member.name}: lowest modes {np.round(result.frequencies[:2])} cm⁻¹")

# %% [markdown]
# The whole torsion costs less than $k_\mathrm{B}T$ (dashed line). The molecule
# turns almost freely. Whether a particular angle comes out as a shallow minimum
# or a shallow saddle depends on the method and on numerical noise, and neither
# answer describes the motion. Compare what the models of Parts 3 to 5 make of
# this one degree of freedom:

# %%
index, overlap = rotor.torsion_mode(lowest, 1, 3)
inertia = rotor.reduced_inertia(lowest.molecule, 1, 3)
nu = lowest.frequencies[index]
barrier = energies.max()

# BEGIN SOLUTION
# HINT: Four numbers in J/(mol K): thermo.oscillator_entropy(nu, T0) * N_A; thermo.grimme_entropy(nu, T0) * N_A; thermo.hindered_rotor(barrier * 1e3 / N_A, inertia, T0, fold=1).S * N_A; thermo.free_rotor(inertia, T0, sigma=1).S * N_A. Collect them in a pandas Series called models.
models = pd.Series(
    {
        "harmonic oscillator": thermo.oscillator_entropy(nu, T0) * N_A,
        "Grimme interpolation": thermo.grimme_entropy(nu, T0) * N_A,
        "hindered rotor (one cosine, scan barrier)": thermo.hindered_rotor(barrier * 1e3 / N_A, inertia, T0, fold=1).S * N_A,
        "free rotor": thermo.free_rotor(inertia, T0, sigma=1).S * N_A,
    },
    name="S / J/(mol K)",
)
# END SOLUTION
print(f"torsion: mode {index} at {nu:.0f} cm⁻¹ (overlap {overlap:.2f}), scan barrier {barrier:.1f} kJ/mol")
print(f"conformational entropy of the ensemble of harmonic wells: {tl.refine(ensemble).S_conf:.1f} J/(mol K)")
models.round(1)

# %% [markdown]
# **Question.** Which of the four would you use, and what is the harmonic
# treatment of *either* stationary point worth?

# %% [markdown] solution
# A rotor: the barrier is below $k_\mathrm{B}T$, so the free rotor (or the hindered
# rotor with the scanned potential) describes the motion. It carries 12 J/(mol K)
# more than one harmonic well, almost 4 kJ/mol in $G$ from a single mode. The
# generic interpolation moves the wrong way here, because it caps the moment of
# inertia at a value far below that of a CH₂Cl group. The conformer picture
# recovers most of the difference: one harmonic well plus the conformational
# entropy of the ensemble comes close to the rotor value. Two descriptions of the
# same motion, and a reminder not to use both at once. The
# lesson of the failed optimisation is not "try harder to find the minimum" but
# "this mode is not a vibration": take the structure as it is, exclude the torsion
# from the harmonic sum and replace it (`replace={index: ...}`).

# %%
tl.budget.add(
    "flat torsion as a harmonic mode", -(models["harmonic oscillator"] - models["free rotor"]) * T0 / 1e3,
    "chloroacetic acid, Cl-C-C=O", "barrier below k_B T",
)

# %% [markdown]
# ## 5 · A wrong answer that passes every check
#
# Recall 1,2-difluoroethane from Part 5: all structures are true minima, nothing
# changed identity, the search is complete, and the populations are still upside
# down, because the fast method orders the conformers wrongly.

# %%
fast = tl.refine(tl.conformers(tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane")))
kinds = ["gauche" if member.molecule.is_chiral else "anti" for member in fast.members]
print("GFN2-xTB:", dict(zip(kinds, np.round(fast.populations, 2))), "   measured: gauche favoured by 2.4–3.4 kJ/mol")

# %% [markdown]
# No check on a single calculation reveals an error of the method. Only a
# comparison does: with a better method, with a measurement, or with a similar
# case where the answer is known.
#
# ## 6 · Before you trust a free energy
#
# | Check | How | Part |
# |---|---|---|
# | Is it a minimum? | no imaginary modes; otherwise `tl.to_minimum` | 3, 8 |
# | Is a small imaginary mode real? | repeat with a finer grid and tighter convergence | 8 |
# | Is it still the molecule I meant? | compare bonds before and after | 8 |
# | Is it the right minimum? | conformer or docking search, repeated with more starts | 5, 8 |
# | Are there soft modes? | count modes below 100 cm⁻¹; choose and state the model | 3, 4 |
# | Is a mode a rotor? | scan it; compare the barrier with $k_\mathrm{B}T$ | 4, 8 |
# | Is the symmetry number right? | point group of the final structure | 1 |
# | Which defaults did the program apply? | recompute from its wavenumbers | 3 |
# | Is the method good enough for this question? | better method, measurement, known similar case | 2, 5, 6 |

# %%
tl.budget.table().round(2)

# %% [markdown]
# ## What to take away
#
# - "Converged" means the forces vanish. It does not mean minimum, intended molecule, or best structure.
# - Check wavenumbers and bonding after every optimisation; repeat searches with more starting points.
# - When a potential is flat on the scale of $k_\mathrm{B}T$, change the model instead of polishing the structure.
# - Errors of the method survive all internal checks. Validate against something known.

# %% [markdown]
# ## Going further (open)
#
# - **Automate the checklist.** Extend your `check` function: detect likely rotors (soft modes with a large overlap in `rotor.torsion_mode` for every single bond), repeat the docking with another seed and compare, flag chiral conformers without a mirror image in an ensemble.
# - **Where does the zwitterion become stable?** Add explicit water molecules to the glycine zwitterion in the gas phase (`tl.microsolvate`). How many are needed before it survives an optimisation without a continuum?
# - **Provoke a failure.** Find a molecule for which `tl.conformers` returns different lowest conformers for different `number=` values, or a reaction for which GFN2-xTB gives the wrong sign of $\Delta_\mathrm{r}G$. What made it hard?
# - **Tight or loose?** Optimise the benzene dimer with `thermolab.engines.xtb.run(..., level="loose")` and with `"verytight"`. How do the lowest wavenumbers, and with them $G$, respond?
