# %% [markdown]
# # Part 5 · Conformer ensembles
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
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
#
# The first cell loads NumPy, `interact` for sliders, ThermoLab with its module
# `viz`, and the gas constant `R` $= N_\mathrm{A}k_\mathrm{B}$ for values per mole.

# %%
import numpy as np
from ipywidgets import interact

import thermolab as tl
from thermolab import viz
from thermolab.constants import R

T = 298.15  # K

# %% [markdown]
# ## n-Butane
#
# Scan the C–C–C–C dihedral angle over a full turn. `tl.scan` turns the dihedral
# step by step and optimises everything else at each step. Atoms 0 to 3 are the
# four carbon atoms (counting starts at 0). The function returns three things at
# once, the angles, the energies and the structures; the line gives each of them a
# name.

# %%
butane = tl.Molecule.from_smiles("CCCC", name="butane")
butane_result = tl.optfreq(butane)
scan_angles, scan_energies, scan_structures = tl.scan(butane_result, (0, 1, 2, 3), steps=37)
viz.torsion(scan_angles, scan_energies);

# %%
viz.view_frames(scan_structures)

# %% [markdown]
# Three minima: *anti* at 180° and two *gauche* minima near ±65°, separated by
# barriers of several $k_\mathrm{B}T$. Each minimum is a conformer with its own
# vibrations. The conformer search finds them without a scan. Its table lists, for
# each conformer found, the point group, the symmetry number $\sigma$, how often the
# conformer is counted, the energy relative to the lowest one and the population.
# The search has electronic energies only: here the column `dG` holds them, and the
# populations follow from them.

# %%
butane_search = tl.conformers(butane)
butane_search.table()

# %% [markdown]
# The search returns two structures, not three. The two gauche forms are mirror
# images: same energy, same wavenumbers, same $q_c$. A conformer that cannot be
# superimposed on its mirror image (point group $C_2$ here, without a mirror plane)
# therefore counts twice.
#
# `tl.refine` runs the chain of Part 1 for every conformer and returns the ensemble
# with the free energies $G_c$. The vibrations are evaluated with the quasi-RRHO
# model of Part 3.

# %%
butane_ensemble = tl.refine(butane_search)
print(butane_ensemble)
butane_ensemble.table(digits=3)

# %% [markdown]
# ### Exercise · Butane by hand
#
# Reproduce the populations, $S_\text{conf}$ and $G - G_\text{min}$ from the
# definitions. Count the three minima separately: anti, gauche(+) and gauche(−).
# Each gets the Boltzmann factor $e^{-(G_c - G_\text{min})/(N k_\mathrm{B}T)}$;
# dividing by the sum of the factors gives the populations $p_c$, and
#
# $$S_\text{conf} = -N k_\mathrm{B}\sum_c p_c \ln p_c,\qquad G - G_\text{min} = -N k_\mathrm{B}T \ln \sum_c e^{-(G_c - G_\text{min})/(N k_\mathrm{B}T)}.$$
#
# `butane_ensemble.relative` holds $G_c - G_\text{min}$ in kJ/mol, first for anti,
# then for gauche. For one mole, $N k_\mathrm{B}$ is `R` (in J/(mol K)) and
# $N k_\mathrm{B}T$ is `RT` (already in kJ/mol). The Boltzmann factor of anti is
# written out; the array `boltzmann` collects the three factors. `np.sum(x)` adds
# all elements of an array. The last two lines print the values of ThermoLab for
# comparison.

# %%
dG_gauche = butane_ensemble.relative[1]  # kJ/mol
RT = R * T / 1000  # N k_B T for one mole, in kJ/mol

factor_anti = np.exp(-0.0 / RT)  # G_c - G_min = 0 for anti
# HINT: The factor of gauche follows the line for anti, with `dG_gauche` in place of `0.0`. The populations are the factors divided by their sum.
# HINT: $S_\text{conf}$ is $-R$ times the sum of $p \ln p$: `np.log(p_butane)` acts on every element, and `np.sum` adds the products. $G - G_\text{min}$ is $-RT$ times the logarithm of the sum of the factors.
factor_gauche = np.exp(-dG_gauche / RT)  # BLANK
boltzmann = np.array([factor_anti, factor_gauche, factor_gauche])  # anti, gauche(+), gauche(−)
p_butane = boltzmann / np.sum(boltzmann)  # BLANK
S_conf_butane = -R * np.sum(p_butane * np.log(p_butane))  # BLANK
dG_ensemble_butane = -RT * np.log(np.sum(boltzmann))  # BLANK

print(f"p(anti) = {p_butane[0]:.3f}")
print(f"p(gauche, both) = {p_butane[1] + p_butane[2]:.3f}")
print(f"S_conf = {S_conf_butane:.2f} J/(mol K)")
print(f"G - G_min = {dG_ensemble_butane:.2f} kJ/mol")
print(f"ThermoLab: S_conf = {butane_ensemble.S_conf:.2f} J/(mol K)")
print(f"ThermoLab: G - G_min = {butane_ensemble.G - butane_ensemble.G_min:.2f} kJ/mol")

# %% [markdown]
# Three ways to report "the"
# free energy of butane, relative to $G_\text{min}$:

# %%
print("lowest conformer only, G_min:     0.00 kJ/mol")
print(f"plain average, Σ p_c G_c:        {butane_ensemble.G_average - butane_ensemble.G_min:5.2f} kJ/mol")
print(f"ensemble, Σ p_c G_c − T S_conf:  {butane_ensemble.G - butane_ensemble.G_min:5.2f} kJ/mol")

# %% [markdown]
# **Question.** The plain average lies *above* $G_\text{min}$, the ensemble value
# *below*. Why can the plain average never be right, and between which bounds must
# the ensemble value lie?

# %% [markdown] answer
# Adding further conformers adds states, so $q$ can only grow and $G$ can only
# fall: $G \le G_\text{min}$. The plain average adds the free energy of the higher
# conformers but omits the entropy of the distribution over conformers,
# $-T S_\text{conf}$. With $W$ conformers the largest possible decrease is
# $N k_\mathrm{B}T \ln W$ (all equally populated), so
# $G_\text{min} - N k_\mathrm{B}T\ln W \le G \le G_\text{min}$.

# %% [markdown]
# ### Temperature
#
# `tl.refine(butane_search, T=T)` evaluates the ensemble at another temperature.

# %%
@interact(T=(50.0, 1000.0, 25.0))
def butane_populations(T=300.0):
    butane_at_T = tl.refine(butane_search, T=T)
    print(f"T = {T:.0f} K")
    print(f"p(anti) = {butane_at_T.populations[0]:.2f}, p(gauche, both) = {butane_at_T.populations[1]:.2f}")
    print(f"S_conf = {butane_at_T.S_conf:.2f} J/(mol K), limit N k_B ln 3 = {R * np.log(3):.2f} J/(mol K)")
    print(f"G − G_min = {butane_at_T.G - butane_at_T.G_min:.2f} kJ/mol")

# %% [markdown]
# **Question.** Towards which populations does the ensemble move at high
# temperature, and why does $S_\text{conf}$ approach $N k_\mathrm{B}\ln 3$?

# %% [markdown] answer
# For $k_\mathrm{B}T \gg G_c - G_\text{min}$ all Boltzmann factors approach 1: the
# three minima become equally populated, $p(\text{anti}) \to 1/3$ and
# $p(\text{gauche, both}) \to 2/3$. Three equal populations give
# $S_\text{conf} = -N k_\mathrm{B}\cdot 3\cdot\tfrac13\ln\tfrac13 = N k_\mathrm{B}\ln 3$.

# %% [markdown]
# ## When the method decides the populations: 1,2-difluoroethane
#
# Measurements find the *gauche* conformers 2.4–3.4 kJ/mol **below** anti (the
# "gauche effect"). What does the fast method say? In the table, anti has the point
# group $C_{2h}$, gauche the point group $C_2$ and the count 2.
# `tl.refine(tl.conformers(...))` performs search and refinement in one line: the
# inner call runs first.

# %%
difluoroethane = tl.Molecule.from_smiles("FCCF", name="1,2-difluoroethane")
dfe_xtb = tl.refine(tl.conformers(difluoroethane))
dfe_xtb.table()

# %% [markdown]
# GFN2-xTB puts anti below gauche: the order is reversed. Free energy differences
# between conformers are of the order of $k_\mathrm{B}T$; an error of a few kJ/mol in
# the electronic energy turns the populations upside down.
#
# ### Exercise · The difluoroethane ensemble with DFT
#
# The reference data contain both conformers optimised with B3LYP-D4/def2-TZVP:
# `tl.reference.load("anti-1,2-difluoroethane")` and the same with `gauche`. An
# ensemble can be built from any list of members and their free energies:
#
# `tl.Ensemble([member_1, member_2], [G_1, G_2], T, degeneracies=[1, 2])`
#
# Square brackets make a list; `degeneracies` says how often each member counts.
# Here the two lists are already given as `dft_members` and `dft_free_energies`.
# Build the DFT ensemble and compare its populations with those of GFN2-xTB. Use
# the quasi-RRHO model (`vib="grimme"`), as `tl.refine` does. You should get a
# population of 0.91 for gauche.

# %%
anti_dft = tl.reference.load("anti-1,2-difluoroethane")
gauche_dft = tl.reference.load("gauche-1,2-difluoroethane")

anti_dft_thermo = tl.thermochemistry(anti_dft, vib="grimme")
# HINT: The thermochemistry of gauche follows the line for anti. The two lists for `tl.Ensemble` are given; they keep anti first.
# HINT: Anti has no distinct mirror image, gauche has one: the degeneracies are `[1, 2]`. Insert `dft_members` and `dft_free_energies` into the pattern of `tl.Ensemble` from the text.
gauche_dft_thermo = tl.thermochemistry(gauche_dft, vib="grimme")  # BLANK
dft_members = [anti_dft_thermo, gauche_dft_thermo]
dft_free_energies = [anti_dft_thermo.G, gauche_dft_thermo.G]  # kJ/mol
dfe_dft = tl.Ensemble(dft_members, dft_free_energies, T, degeneracies=[1, 2])  # BLANK

print(dfe_dft)
dfe_dft.table()

# %% [markdown]
# DFT puts gauche below anti, as measured, and the population of gauche rises from
# about 0.3 to 0.9. The **error budget** receives the change of the free energy
# difference $G(\text{gauche}) - G(\text{anti})$ between the two methods (in the
# GFN2-xTB ensemble, anti is the first member and gauche the second):

# %%
dG_gauche_xtb = dfe_xtb.free_energies[1] - dfe_xtb.free_energies[0]
dG_gauche_dft = gauche_dft_thermo.G - anti_dft_thermo.G
print(f"G(gauche) − G(anti): GFN2-xTB {dG_gauche_xtb:.2f} kJ/mol, B3LYP-D4 {dG_gauche_dft:.2f} kJ/mol")

tl.budget.add(
    "conformer energies: xTB instead of DFT", dG_gauche_xtb - dG_gauche_dft,
    "1,2-difluoroethane, G(gauche) − G(anti)", "reverses the populations",
    part=5,
)
tl.budget.table()

# %% [markdown]
# ## Longer chains
#
# Every additional C–C–C–C torsion roughly triples the number of minima. Pentane
# has two such torsions, hexane three. The search and refinement take seconds.

# %%
pentane = tl.Molecule.from_smiles("CCCCC", name="pentane")
pentane_ensemble = tl.refine(tl.conformers(pentane))

hexane = tl.Molecule.from_smiles("CCCCCC", name="hexane")
hexane_ensemble = tl.refine(tl.conformers(hexane))

viz.populations(hexane_ensemble);

# %% [markdown]
# The bars show the populations of the hexane conformers, with $G_c - G_\text{min}$
# in kJ/mol above each bar. The movie shows the conformers in the same order.

# %%
viz.view_frames(hexane_ensemble.members, interval=700)

# %% [markdown]
# ### Exercise · Longer chains
#
# Each torsion has three minima, so $S_\text{conf}$ cannot exceed
# $N k_\mathrm{B}\ln 3$ per torsion. Compute this bound and the error
# $G - G_\text{min}$ of using the lowest conformer only, for pentane and hexane.
# The lines for butane are written out. `len(ensemble)` is the number of distinct
# conformers, and `ensemble.populations.max()` the largest population (column
# `largest p`; which conformer it belongs to is the subject of the section
# *Symmetry numbers inside the ensemble*).

# %%
S_bound_butane = 1 * R * np.log(3)  # one torsion
dG_ensemble_butane = butane_ensemble.G - butane_ensemble.G_min
# HINT: The bound is the number of torsions times $R \ln 3$: pentane has 2, hexane 3.
# HINT: $G - G_\text{min}$ follows the line for butane, with `pentane_ensemble` and `hexane_ensemble`.
S_bound_pentane = 2 * R * np.log(3)  # BLANK
S_bound_hexane = 3 * R * np.log(3)  # BLANK
dG_ensemble_pentane = pentane_ensemble.G - pentane_ensemble.G_min  # BLANK
dG_ensemble_hexane = hexane_ensemble.G - hexane_ensemble.G_min  # BLANK

print("         conformers  largest p  S_conf / J/(mol K)  bound / J/(mol K)  G − G_min / kJ/mol")
print(f"butane   {len(butane_ensemble):10d}  {butane_ensemble.populations.max():9.2f}  {butane_ensemble.S_conf:18.2f}  {S_bound_butane:17.2f}  {dG_ensemble_butane:18.2f}")
print(f"pentane  {len(pentane_ensemble):10d}  {pentane_ensemble.populations.max():9.2f}  {pentane_ensemble.S_conf:18.2f}  {S_bound_pentane:17.2f}  {dG_ensemble_pentane:18.2f}")
print(f"hexane   {len(hexane_ensemble):10d}  {hexane_ensemble.populations.max():9.2f}  {hexane_ensemble.S_conf:18.2f}  {S_bound_hexane:17.2f}  {dG_ensemble_hexane:18.2f}")

# %% [markdown]
# **Questions.**
#
# 1. Why does $S_\text{conf}$ stay below the bound, and why does the gap grow with the chain?
# 2. Extrapolate $G - G_\text{min}$ to a chain with 20 torsions. Compare with 5.7 kJ/mol, one factor of 10 in $K$.
# 3. In an association reaction a flexible guest often freezes into one conformer inside the host. What does the ensemble contribute to the binding free energy?

# %% [markdown] answer
# 1. The bound assumes equal populations. Each gauche torsion lies about
#    2.7 kJ/mol higher in $G$, and neighbouring gauche torsions of opposite sense clash
#    (pentane effect), so the states are not equally populated. The more
#    torsions, the more such unfavourable combinations.
# 2. About 1.1 kJ/mol per torsion: more than 20 kJ/mol for 20 torsions, nearly
#    four factors of 10 in $K$.
# 3. The free guest loses its conformational free energy on binding: the binding
#    free energy becomes less favourable by $G_\text{min} - G$ of the free guest.
#    A calculation with the lowest conformer only overestimates the binding.

# %%
tl.budget.add(
    "lowest conformer instead of ensemble", -dG_ensemble_hexane,
    "n-hexane", "about 1.1 kJ/mol per torsion",
    part=5,
)
tl.budget.table()

# %% [markdown]
# ### Symmetry numbers inside the ensemble
#
# Each conformer has its own point group, hence its own rotational symmetry
# number $\sigma_c$ inside $q_c$ and thus inside $G_c$. The table of hexane:

# %%
hexane_ensemble.table(digits=3)

# %% [markdown]
# **Question.** The all-anti conformer (first row) has the lowest $G_c$ but not the
# highest population. Which entries of the table explain that?

# %% [markdown] answer
# The row with $G_c - G_\text{min} \approx 1.0$ kJ/mol: a conformer with one
# terminal gauche torsion, point group $C_1$, $\sigma = 1$, counted 2. Its population
# relative to all-anti is $2\,e^{-1.0/2.48} \approx 1.3$. Two factors of 2 favour it.
# The symmetry number $\sigma = 2$ of all-anti halves its $q_c$; this is contained in
# $G_c$ ($N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol) and reduces the difference of $G_c$ to
# 1.0 kJ/mol. The mirror image doubles the count of the gauche conformer. Together
# they give a factor of 4, $N k_\mathrm{B}T\ln 4 = 3.4$ kJ/mol, more than the
# 2.7 kJ/mol of the gauche torsion.

# %% [markdown]
# ## Exercise · A molecule of your choice (optional)
#
# Run the analysis for a flexible molecule with heteroatoms, for example
# 1,2-ethanediol (`"OCCO"`) or diethyl ether (`"CCOCC"`).
#
# - How many conformers lie within 10 kJ/mol?
# - How large are $S_\text{conf}$ and $G - G_\text{min}$?
# - Which interaction stabilises the lowest conformer? Look at it.
#
# Change the first two lines for another molecule.

# %%
my_smiles = "OCCO"
my_name = "1,2-ethanediol"

my_molecule = tl.Molecule.from_smiles(my_smiles, name=my_name)
# HINT: The same two steps as for pentane: `tl.conformers`, then `tl.refine`; here in two lines.
# HINT: $G - G_\text{min}$ follows `dG_ensemble_hexane` in the previous exercise, with `my_ensemble`.
my_search = tl.conformers(my_molecule)  # BLANK
my_ensemble = tl.refine(my_search)  # BLANK
my_dG_ensemble = my_ensemble.G - my_ensemble.G_min  # BLANK

print(f"S_conf = {my_ensemble.S_conf:.2f} J/(mol K)")
print(f"G − G_min = {my_dG_ensemble:.2f} kJ/mol")
viz.view(my_ensemble.lowest)
my_ensemble.table()

# %% [markdown] answer
# For 1,2-ethanediol the search finds three conformers, all within 10 kJ/mol;
# $S_\text{conf} = 10.5$ J/(mol K) and $G - G_\text{min} = -2.2$ kJ/mol. The lowest
# conformer is gauche about the C–C bond: one hydroxyl hydrogen points to the other
# oxygen atom (H···O about 2.4 Å), an intramolecular hydrogen bond.

# %% [markdown]
# ## What to take away
#
# - A flexible molecule is an ensemble. Its free energy lies below that of the best conformer by up to $N k_\mathrm{B}T\ln W$.
# - Mirror images and symmetry numbers are part of the count. They follow from the structures.
# - The number of conformers grows exponentially with the number of torsions: about 1 kJ/mol per torsion in $G$ for alkanes.
# - Populations react to errors of a few kJ/mol. The energies of the conformers need the best method available, as in Part 2.
#
# **To discuss.** The ensemble treats every conformer as a separate harmonic well
# (Part 3) and the transitions between wells not at all. Part 4 treated one torsion
# as a hindered rotor covering all its wells at once. For butane, are the two
# descriptions of the C–C–C–C torsion consistent? What would be counted twice if
# you used both? The notes under *Going further* take this up.

# %% [markdown]
# ## Going further (open)
#
# - **Scaling.** Extend the alkane table to heptane and octane (the search for octane takes about a minute). Does $G - G_\text{min}$ per torsion stay constant? How does the computing time grow, and where would this approach end?
# - **Butane, described twice.** Part 4 treated a torsion as one hindered rotor covering all its wells; this part treats each well as a conformer with a harmonic torsion. Do both for the C–C–C–C torsion of butane (scan, Fourier expansion of the potential, levels; see the open tasks of Part 4) and compare the two free energies. Why must you not combine the conformer sum with the hindered rotor for the same torsion?
# - **A ring.** Methylcyclohexane (`CC1CCCCC1`) has an axial and an equatorial chair; the measured free energy difference is 7.3 kJ/mol. What do you get, and which contribution beyond the energy difference matters? Does the search find twist-boat forms, and are they populated?
# - **Does the method change the ensemble?** Recompute the electronic energies of the hexane conformers with a density functional (`tl.singlepoint(member, engine="pyscf", method="b3lyp-d4/def2-svp")`, about a minute per conformer) and rebuild the ensemble with `tl.Ensemble`. How much do populations and $S_\text{conf}$ change?

# %% [markdown] answer: Notes on these questions
# Scaling: the number of conformers triples per torsion, so explicit enumeration
# ends at ten to fifteen torsions; beyond that, ensembles are sampled (molecular
# dynamics, in the lecture). Butane: the hindered rotor over $360°$ already
# contains all three wells; adding the conformer sum would count them twice. The
# two descriptions agree within a fraction of a kJ/mol when the barriers are
# several $k_\mathrm{B}T$.
