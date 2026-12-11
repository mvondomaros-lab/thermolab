# %% [markdown]
# # Part 5 · Conformer ensembles
#
# **Goal.** Describe a flexible molecule by all of its conformers instead of one
# structure. After this part you can
#
# - find the conformers of a molecule and compute their populations,
# - compute the conformational entropy and the free energy of the ensemble,
# - explain what symmetry numbers and mirror images do to the populations,
# - estimate the error of working with the lowest conformer only.
#
# With conformers $c = 1,\dots,W$ and their partition functions $q_c$ (all referred
# to a common energy zero),
#
# $$q = \sum_c q_c,\qquad p_c = \frac{q_c}{q},\qquad G = \sum_c p_c G_c - T S_\text{conf},\qquad S_\text{conf} = -N k_\mathrm{B}\sum_c p_c \ln p_c .$$
#
# Each $G_c$ is the free energy the molecule would have if it existed only as
# conformer $c$.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import viz
from thermolab.constants import HARTREE_KJ_PER_MOL, R

warnings.simplefilter("ignore", tl.ThermoWarning)
T0 = 298.15

# %% [markdown]
# ## 1 · n-Butane
#
# Scan the C–C–C–C dihedral angle over a full turn.

# %%
butane = tl.optfreq(tl.Molecule.from_smiles("CCCC", name="butane"))
angles, energies, structures = tl.scan(butane, (0, 1, 2, 3), steps=37)

fig, ax = plt.subplots(figsize=(6, 3.6), layout="constrained")
ax.plot(angles, energies, "o-", ms=3)
ax.axhline(R * T0 / 1e3, color="0.5", ls="--", lw=0.8)
ax.set_xlabel("C–C–C–C dihedral / degree")
ax.set_ylabel("V / kJ mol$^{-1}$");

# %%
viz.view_frames(structures)

# %% [markdown]
# Three minima: *anti* at 180° and two *gauche* minima near ±65°, separated by
# barriers of several $k_\mathrm{B}T$. Each minimum is a conformer with its own
# vibrations. The conformer search finds them without a scan:

# %%
search = tl.conformers(butane)
for member, weight in zip(search.members, search.degeneracies):
    m = member.molecule
    print(f"{m.name}: point group {m.point_group()}, σ = {m.symmetry_number}, chiral: {m.is_chiral}, counted {weight}×")

# %% [markdown]
# The search returns two structures, not three. The two gauche forms are mirror
# images: same energy, same wavenumbers, same $q_c$. A conformer that cannot be
# superimposed on its mirror image therefore counts twice.
#
# `refine` runs the chain of Part 1 for every conformer and returns the ensemble
# with the free energies $G_c$.

# %%
ensemble = tl.refine(search)
print(ensemble)
ensemble.table().round(3)

# %% [markdown]
# **Exercise.** Reproduce the numbers from the definitions. `ensemble.relative`
# holds $G_c - G_\text{min}$ in kJ/mol for anti and gauche; gauche counts twice.

# %%
dG = ensemble.relative[1]
# BEGIN SOLUTION
# HINT: Three Boltzmann factors: 1 for anti and exp(-dG / (R T)) twice for gauche (mind kJ -> J). Normalise to get p; S_conf = -R sum p ln p; G - G_min = -R T ln(sum of the factors).
boltzmann = np.array([1.0, np.exp(-dG * 1e3 / (R * T0)), np.exp(-dG * 1e3 / (R * T0))])  # anti, g+, g-
p = boltzmann / boltzmann.sum()
S_conf = -R * (p * np.log(p)).sum()
G_shift = -R * T0 * np.log(boltzmann.sum()) / 1e3
# END SOLUTION
print(f"p(anti) = {p[0]:.3f}, p(gauche, both) = {p[1:].sum():.3f}")
print(f"S_conf = {S_conf:.2f} J/(mol K),  G - G_min = {G_shift:.2f} kJ/mol")

# %% [markdown]
# Three ways to report "the" free energy of butane:

# %%
pd.Series(
    {
        "lowest conformer only, G_min": 0.0,
        "plain average, Σ p_c G_c": ensemble.G_average - ensemble.G_min,
        "ensemble, Σ p_c G_c − T S_conf": ensemble.G - ensemble.G_min,
    },
    name="relative to G_min / kJ/mol",
).round(2)

# %% [markdown]
# **Question.** The plain average lies *above* $G_\text{min}$, the ensemble value
# *below*. Why can the plain average never be right, and between which bounds must
# the ensemble value lie?

# %% [markdown] solution
# Opening further conformers adds states, so $q$ can only grow and $G$ can only
# fall: $G \le G_\text{min}$. The average adds the cost of populating higher
# conformers but forgets the entropy of having a choice. With $W$ conformers the
# largest possible gain is $N k_\mathrm{B}T \ln W$ (all equally populated), so
# $G_\text{min} - N k_\mathrm{B}T\ln W \le G \le G_\text{min}$.

# %% [markdown]
# ### Temperature

# %%
@interact(T=(50.0, 1000.0, 25.0))
def butane_populations(T=300.0):
    at_T = tl.refine(search, T=T)
    p_anti, p_gauche = at_T.populations
    print(f"T = {T:.0f} K: anti {p_anti:.2f}, gauche {p_gauche:.2f},  S_conf = {at_T.S_conf:.2f} J/(mol K)"
          f"  (limit N k_B ln 3 = {R * np.log(3):.2f}),  G − G_min = {at_T.G - at_T.G_min:.2f} kJ/mol")

# %% [markdown]
# ## 2 · When the method decides the populations: 1,2-difluoroethane
#
# Measurements find the *gauche* conformers 2.4–3.4 kJ/mol **below** anti (the
# "gauche effect"). What does the fast method say?

# %%
dfe_search = tl.conformers(tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane"))
dfe = tl.refine(dfe_search)
for member, dg, p_c in zip(dfe.members, dfe.relative, dfe.populations):
    kind = "gauche" if member.molecule.is_chiral else "anti"
    print(f"{kind:7s} ΔG = {dg:5.2f} kJ/mol   p = {p_c:.2f}")

# %% [markdown]
# The order is reversed. Free energy differences between conformers are of the
# order of $k_\mathrm{B}T$; an error of a few kJ/mol in the electronic energy turns
# the populations upside down. Repeat the analysis with the DFT reference
# structures (`"anti-1,2-difluoroethane"`, `"gauche-1,2-difluoroethane"`).
#
# An `Ensemble` can be built from any list of members and free energies:
# `tl.Ensemble(members, free_energies, T, degeneracies)`.

# %%
# BEGIN SOLUTION
# HINT: tl.reference.load('anti-1,2-difluoroethane') and the gauche analogue, tl.thermochemistry for each, then tl.Ensemble(members, [G values], T0, degeneracies=[1, 2]).
kinds = ("anti", "gauche")
dft = [tl.thermochemistry(tl.reference.load(f"{kind}-1,2-difluoroethane"), vib="grimme") for kind in kinds]
dfe_dft = tl.Ensemble(dft, [t.G for t in dft], T0, degeneracies=[1, 2])
for kind, dg, p_c in zip(kinds, dfe_dft.relative, dfe_dft.populations):
    print(f"{kind:7s} ΔG = {dg:5.2f} kJ/mol   p = {p_c:.2f}")
print(dfe_dft)
# END SOLUTION

# %%
tl.budget.add(
    "conformer energies: xTB instead of DFT",
    (dfe.free_energies[0] - dfe.free_energies[1]) - (dfe_dft.free_energies[0] - dfe_dft.free_energies[1]),
    "1,2-difluoroethane, anti − gauche", "reverses the populations",
)
tl.budget.table().round(2)

# %% [markdown]
# ## 3 · Longer chains
#
# Every additional C–C–C–C torsion roughly triples the number of minima. Search
# the conformers of pentane and hexane (seconds) and, if you have a minute, octane.

# %%
def chain(n):
    """Refined conformer ensemble of the n-alkane with n carbon atoms."""
    return tl.refine(tl.conformers(tl.Molecule.from_smiles("C" * n, name=f"C{n}H{2 * n + 2}")))


alkanes = {n: chain(n) for n in (4, 5, 6)}

# %%
viz.populations(alkanes[6]);

# %%
viz.view_frames([m.molecule for m in alkanes[6].members], interval=700)

# %% [markdown]
# **Exercise.** Tabulate, for each chain: the number of distinct conformers, the
# population of the lowest one, $S_\text{conf}$, the upper bound
# $N k_\mathrm{B}\ln 3$ per torsion, and the error $G - G_\text{min}$ of using the
# lowest conformer only.

# %%
# BEGIN SOLUTION
# HINT: For each ensemble e: len(e), e.degeneracies.sum(), e.populations.max(), e.S_conf, (n - 3) * R * ln 3, e.G - e.G_min. A dict of dicts turned into a DataFrame (and transposed) gives the table.
summary = pd.DataFrame(
    {
        n: {
            "torsions": n - 3,
            "distinct conformers": len(e),
            "counted with mirror images": int(e.degeneracies.sum()),
            "p(lowest)": e.populations.max(),
            "S_conf / J/(mol K)": e.S_conf,
            "bound / J/(mol K)": (n - 3) * R * np.log(3),
            "G − G_min / kJ/mol": e.G - e.G_min,
        }
        for n, e in alkanes.items()
    }
).T
# END SOLUTION
summary.round(2)

# %% [markdown]
# **Questions.**
#
# 1. Why does $S_\text{conf}$ stay below the bound, and why does the gap grow with the chain?
# 2. Extrapolate $G - G_\text{min}$ to a chain with 20 torsions. Compare with the yardstick.
# 3. In an association reaction a flexible guest often freezes into one conformer inside the host. What does the ensemble contribute to the binding free energy?

# %% [markdown] solution
# **Answers.** (1) Gauche states cost about 2.5 kJ/mol each, and neighbouring
# gauche states of opposite sense clash (pentane effect), so the states are not
# equally populated. (2) Roughly 1.1 kJ/mol per torsion: more than 20 kJ/mol, nearly
# four decades in $K$. (3) The free ligand loses its conformational entropy on
# binding; the binding free energy becomes less favourable by $G_\text{min} - G$ of
# the free ligand. Ignoring this overestimates binding.

# %%
tl.budget.add("lowest conformer instead of ensemble", alkanes[6].G_min - alkanes[6].G, "n-hexane", "about 1.1 kJ/mol per torsion")
tl.budget.table().round(2)

# %% [markdown]
# ### Symmetry numbers inside the ensemble
#
# Each conformer has its own point group, hence its own rotational symmetry
# number $\sigma_c$ inside $q_c$. For hexane:

# %%
pd.DataFrame(
    {
        "point group": [m.molecule.point_group() for m in alkanes[6].members],
        "σ": [m.molecule.symmetry_number for m in alkanes[6].members],
        "counted": alkanes[6].degeneracies,
        "ΔG / kJ/mol": alkanes[6].relative.round(2),
        "p": alkanes[6].populations.round(3),
    }
)

# %% [markdown]
# **Question.** The all-anti conformer has the lowest energy but
# not the highest population. Which two entries of the table explain that?

# %% [markdown] solution
# Its symmetry number $\sigma = 2$ halves $q_c$, and it has no distinct mirror
# image. A conformer with one gauche torsion has $\sigma = 1$ and counts twice: a
# factor of 4 in statistical weight, i.e. $N k_\mathrm{B}T\ln 4 = 3.4$ kJ/mol, which
# outweighs the gauche energy.

# %% [markdown]
# ## 4 · Exercise: a molecule of your choice (optional)
#
# Run the analysis for a flexible molecule with heteroatoms, for example 1-butanol
# (`"CCCCO"`), 1,2-ethanediol (`"OCCO"`) or diethyl ether (`"CCOCC"`).
#
# - How many conformers lie within 10 kJ/mol?
# - How large are $S_\text{conf}$ and $G - G_\text{min}$?
# - Which interaction stabilises the lowest conformer? Look at it.

# %%
# BEGIN SOLUTION
# HINT: One line: tl.refine(tl.conformers(tl.Molecule.from_smiles(...))). Print the ensemble and its .table().
diol = tl.refine(tl.conformers(tl.Molecule.from_smiles("OCCO", name="1,2-ethanediol")))
print(diol)
display(diol.table().round(3))
# END SOLUTION

# %%
# BEGIN SOLUTION
# HINT: viz.view(ensemble.lowest) shows the most stable conformer.
viz.view(diol.lowest)
# END SOLUTION

# %% [markdown]
# ## What to take away
#
# - A flexible molecule is an ensemble. Its free energy lies below that of the best conformer by up to $N k_\mathrm{B}T\ln W$.
# - Mirror images and symmetry numbers are part of the count. They follow from the structures.
# - The number of conformers grows exponentially with the number of torsions: about 1 kJ/mol per torsion in $G$ for alkanes.
# - Populations react to errors of a few kJ/mol. The energies of the conformers deserve the best method available, as in Part 2.
#
# **To discuss.** The ensemble treats every conformer as a separate harmonic well
# (Part 3) and the transitions between wells not at all. Part 4 treated one torsion
# as a hindered rotor covering all its wells at once. For butane, are the two
# descriptions of the C–C–C–C torsion consistent? What would be counted twice if
# you used both?

# %% [markdown]
# ## Going further (open)
#
# - **Scaling.** Extend the alkane table to heptane and octane (the search for octane takes about a minute). Does $G - G_\text{min}$ per torsion stay constant? How does the computing time grow, and where would this approach end?
# - **Butane, described twice.** Part 4 treated a torsion as one hindered rotor covering all its wells; this part treats each well as a conformer with a harmonic torsion. Do both for the C–C–C–C torsion of butane (scan, Fourier expansion of the potential, levels; see the open tasks of Part 4) and compare the two free energies. Why must you not combine the conformer sum with the hindered rotor for the same torsion?
# - **A ring.** Methylcyclohexane (`CC1CCCCC1`) has an axial and an equatorial chair; the measured free energy difference is 7.3 kJ/mol. What do you get, and which contribution beyond the energy difference matters? Does the search find twist-boat forms, and are they populated?
# - **Does the method change the ensemble?** Recompute the electronic energies of the hexane conformers with a density functional (`tl.singlepoint(member, engine="pyscf", method="b3lyp-d4/def2-svp")`, about a minute per conformer) and rebuild the ensemble with `tl.Ensemble`. How much do populations and $S_\text{conf}$ change?

# %% [markdown] solution
# **Notes.** Scaling: the number of conformers triples per torsion, so explicit
# enumeration ends at ten to fifteen torsions; beyond that, ensembles are sampled
# (the molecular dynamics part of the course). Butane: the hindered rotor over
# $360°$ already contains all three wells; adding the conformer sum would count
# them twice. The two descriptions agree within a fraction of a kJ/mol when the
# barriers are several $k_\mathrm{B}T$.
