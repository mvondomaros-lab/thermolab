# %% [markdown]
# # Part 4: Molecules with methyl groups
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Compute the entropy of toluene, find out why it disagrees with the measurement,
# and build a better model. After this part you can
#
# - test the suspects of a wrong entropy with short calculations,
# - obtain a torsion potential from a relaxed scan and read off its barrier $V_0$,
# - compute the partition function of a hindered rotor from its energy levels and place it between oscillator and free rotor,
# - replace a normal mode in the thermochemistry by a better model.
#
# The first cell loads NumPy, ThermoLab with its modules `rotor` (torsions), `thermo`
# (formulas) and `viz` (pictures), and constants.

# %%
import numpy as np

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import N_A

T = 298.15  # K

# %% [markdown]
# ## The entropy of toluene
#
# Toluene is benzene with a methyl group. Its measured entropy in the gas at 298 K and 1 bar is
# 321 J/(mol K). The chain of Part 1:

# %%
toluene_result = tl.optfreq(tl.Molecule.from_smiles("Cc1ccccc1", name="toluene"))
toluene_harmonic = tl.thermochemistry(toluene_result)
print(f"S = {toluene_harmonic.S:.1f} J/(mol K), measured 321")
print(f"T times the error: {T * (toluene_harmonic.S - 321) / 1000:.1f} kJ/mol")

# %% [markdown]
# For water in Part 1 the same chain was within 1 J/(mol K). Here the entropy is 23 J/(mol K)
# too large; $T$ times this error is 7.0 kJ/mol, more than a factor of 10 in $K$.
#
# ### Exercise: Suspects
#
# Which part of the model causes the error? Translation and rotation need only mass and geometry,
# which GFN2-xTB gives well. Test the two remaining suspects:
#
# 1. **The symmetry number.** The program found $\sigma = 1$. If the methyl group is regarded as a ball, the molecule has $\sigma = 2$. Compute $S$ with the option `sigma=2`.
# 2. **The softest vibration.** Compute the harmonic entropy of the lowest mode with `thermo.oscillator_entropy` (Part 3), and compare it with a freely rotating methyl group, 15.1 J/(mol K).

# %%
# HINT: The option is written as in Part 1: `tl.thermochemistry(toluene_result, sigma=2)`; its entropy is `.S`.
# HINT: The lowest wavenumber is `toluene_result.frequencies[0]`; `thermo.oscillator_entropy(nu, T)` is per molecule: if the cell prints 0.0, the factor `N_A` is missing.
S_sigma2 = tl.thermochemistry(toluene_result, sigma=2).S  # BLANK
S_lowest = thermo.oscillator_entropy(toluene_result.frequencies[0], T) * N_A  # BLANK

print(f"with σ = 2:        S = {S_sigma2:.1f} J/(mol K)")
print(f"lowest mode alone: S = {S_lowest:.1f} J/(mol K), at {toluene_result.frequencies[0]:.0f} cm⁻¹")
viz.modes(toluene_result)

# %% [markdown]
# **Question.** Which suspect explains the error?

# %% [markdown] answer
# The lowest mode. It contributes 31 J/(mol K), twice as much as a freely rotating methyl group.
# The 3D view shows the methyl group turning against the ring: a rotation about a bond, for which
# the harmonic oscillator is a poor model. The symmetry number removes only 6 of the 23 J/(mol K);
# it will come back as part of the rotor model.

# %% [markdown]
# ## A simpler molecule: ethane
#
# In ethane only one motion is soft: the two methyl groups turn against each other about the C–C bond,
# between the atoms 0 and 1. This *torsion* is the mode with the lowest wavenumber. A rotor
# model needs two things from the calculation: which mode is the torsion
# (`rotor.torsion_mode`; an overlap of 1 means a pure rotation about the bond), and the moment of
# inertia $I_r$ of the two halves turning against each other (`rotor.reduced_inertia`).

# %%
ethane_result = tl.optfreq(tl.Molecule.from_smiles("CC", name="ethane"))
ethane_index, ethane_overlap = rotor.torsion_mode(ethane_result, 0, 1)
ethane_I_r = rotor.reduced_inertia(ethane_result.molecule, 0, 1)  # kg m²
print(f"torsion: {ethane_result.frequencies[ethane_index]:.0f} cm⁻¹, overlap {ethane_overlap:.2f}")
print(f"I_r = {ethane_I_r:.2e} kg m²")
viz.view(ethane_result, mode=ethane_index)

# %% [markdown]
# A relaxed scan turns the H–C–C–H dihedral angle of the atoms 2, 0, 1, 5 over a full turn, in
# steps of 10°, and optimises everything else at each step. `viz.fit_barrier` fits the model
# potential
#
# $$V(\varphi) = \frac{V_0}{2}\left(1-\cos 3\varphi\right)$$
#
# to the scan. **Estimate the barrier** $V_0$ in kJ/mol. Two facts help:
#
# - At the top of the barrier the two methyl groups are eclipsed: each C–H bond of one group faces a C–H bond of the other.
# - Organic chemistry assigns about 4 kJ/mol to each such eclipsed pair of C–H bonds.

# %%
my_estimate = None  # kJ/mol

angles, energies, structures = tl.scan(ethane_result, (2, 0, 1, 5), steps=37, span=360)
V0_ethane = viz.fit_barrier(angles, energies, fold=3)  # kJ/mol
tl.estimate("rotation barrier of ethane", my_estimate, V0_ethane, "kJ/mol", tolerance=1.5)

# %% [markdown] answer: How to estimate it
# Ethane has three eclipsed pairs: $3 \times 4 = 12$ kJ/mol, which is also the measured value.
# GFN2-xTB gives 10.6 kJ/mol, about four times $k_\mathrm{B}T$.

# %% [markdown] answer: Under the hood: the input of a relaxed scan
# `tl.scan` writes the structure and a short input file, here for ethane:
#
# ```
# $constrain
#  force constant=1.0
#  dihedral: 3,1,2,6,60.0
# $scan
#  1: 60.0,420.0,37
# $end
# ```
#
# and starts xtb with it:
#
# ```
# xtb ethane.xyz --opt tight --input scan.inp --gfn 2
# ```
#
# xtb counts atoms from 1, so the dihedral angle of the atoms 2, 0, 1, 5 becomes `3,1,2,6`; the
# scan starts at its current value, 60°. `$constrain` holds this angle fixed, and `$scan` moves the
# fixed value from 60° to 420° in 37 steps. At each step xtb optimises all other coordinates. It
# writes the structures and energies to the file `xtbscan.log`; ThermoLab reads them and counts the
# energies from the lowest point, in kJ/mol.

# %% [markdown]
# The view shows the scan with the fitted potential and, next to it, the structure at the marked
# point, seen along the C–C bond. The slider moves the marker along the scan; the button plays the
# whole turn.

# %%
viz.scan(angles, energies, structures, barrier=V0_ethane, fold=3, along=(0, 1))

# %% [markdown]
# One full turn passes three minima of equal energy, 120° apart, and three maxima. In each minimum
# the two methyl groups are staggered; the three minima differ only in which hydrogen atom faces
# which.

# %% [markdown]
# ## Energy levels and entropy
#
# The levels of a rotor in this potential follow from the Schrödinger equation with the
# moment of inertia $I_r$; the partition function is the sum over them, divided by the symmetry
# number $\sigma_r = 3$ of the rotor: the hydrogen atoms of a methyl group are indistinguishable,
# so the three minima of the scan are one and the same structure.
# Three models for the same motion, each per molecule in SI units (barrier in J):
#
# - `thermo.torsion_wavenumber(barrier_J, inertia, fold=3)`: the harmonic wavenumber of the curvature at the bottom of the well, for the oscillator;
# - `thermo.hindered_rotor(barrier_J, inertia, T, fold=3)`: the hindered rotor from its levels;
# - `thermo.free_rotor(inertia, T, sigma=3)`: the free rotor, $V_0 = 0$.
#
# The last two return a contribution; its entropy per molecule is `.S`.
#
# ### Exercise: Three models for one barrier
#
# How much entropy does the torsion of ethane contribute in each model? The cell computes the
# oscillator from the curvature of the fitted potential at its minimum. Complete the lines for
#
# 1. the hindered rotor,
# 2. the free rotor.
#
# Before you run the cell: which of the three models gives the most entropy, which the least?

# %%
barrier_J = V0_ethane * 1000 / N_A  # J per molecule
nu_well = thermo.torsion_wavenumber(barrier_J, ethane_I_r, fold=3)  # cm⁻¹
S_oscillator = thermo.oscillator_entropy(nu_well, T) * N_A

# HINT: Both rotors give a contribution whose entropy per molecule is `.S`; times `N_A` gives J/(mol K).
# HINT: `thermo.hindered_rotor(barrier_J, ethane_I_r, T, fold=3).S * N_A`, and `thermo.free_rotor(ethane_I_r, T, sigma=3).S * N_A`.
S_hindered = thermo.hindered_rotor(barrier_J, ethane_I_r, T, fold=3).S * N_A  # BLANK
S_free = thermo.free_rotor(ethane_I_r, T, sigma=3).S * N_A  # BLANK

print(f"wavenumber of the well: {nu_well:.0f} cm⁻¹ (Hessian: {ethane_result.frequencies[ethane_index]:.0f} cm⁻¹)")
print(f"oscillator:     S = {S_oscillator:.1f} J/(mol K)")
print(f"hindered rotor: S = {S_hindered:.1f} J/(mol K)")
print(f"free rotor:     S = {S_free:.1f} J/(mol K)")

# %% [markdown]
# The curvature of the scan and the Hessian agree: near the minimum, the torsion of ethane is a
# vibration. The hindered rotor lies a little above the oscillator, because the well is wider
# than a parabola.
#
# ### Moving the barrier
#
# A torsion cannot have more entropy than a free rotation, which meets no barrier at all. The
# oscillator does not know this limit: the lower the barrier, the lower its wavenumber and the
# larger its entropy. Below which barrier does it give more entropy than even a free rotation?
#
# The slider sets $V_0$ for a rotor with the moment of inertia of ethane. Left: the potential and
# its levels; the dashed line is $k_\mathrm{B}T$. Right: the entropy of the torsion in three models.
# The two bars are the oscillator and the hindered rotor; the horizontal line is the free rotor,
# which does not change with $V_0$. You do not need to understand the code of this cell.
#
# **Find the barrier** at which the oscillator bar reaches the line of the free rotor: lower $V_0$
# from 15 kJ/mol. Compare only the oscillator bar with the line. The bar of the hindered rotor is
# not part of this task.

# %%
@viz.sliders(barrier=(0.1, 15.0, 0.1))
def levels(barrier=15.0):
    viz.rotor_models(barrier, ethane_I_r, fold=3, V_max=16)

# %% [markdown] answer
# At about 2.2 kJ/mol, just below $k_\mathrm{B}T = 2.5$ kJ/mol; the oscillator then has the
# wavenumber 134 cm⁻¹. This is the barrier of your hunt: below it, the oscillator gives more entropy
# than a free rotation can have. The hindered rotor stays below the line at every barrier and
# approaches it as $V_0$ goes to 0. The levels show the change: deep in the wells they are evenly
# spaced like those of an oscillator, three at a time; above the barrier they spread apart like
# those of a free rotor. The barrier of your hunt hardly depends on the moment of inertia: it lies
# near $0.9\,k_\mathrm{B}T$ for any methyl group. (Compared with the hindered rotor, the better model,
# the oscillator gives too much entropy already from 2.5 kJ/mol down.)

# %% [markdown]
# ### The rotor in the thermochemistry
#
# The option `replace=` takes a mode out of the harmonic sum and puts another contribution in its
# place. The curly braces pair the number of the mode with its new contribution.

# %%
ethane_rotor = thermo.hindered_rotor(V0_ethane * 1000 / N_A, ethane_I_r, T, fold=3)
ethane_hindered = tl.thermochemistry(ethane_result, replace={ethane_index: ethane_rotor})
print(f"S = {ethane_hindered.S:.1f} J/(mol K), harmonic {tl.thermochemistry(ethane_result).S:.1f}, measured 229.2")

# %% [markdown]
# For ethane the rotor raises $S$ by 1.7 J/(mol K) and reproduces the measured value.
#
# ## Back to toluene
#
# In toluene the threefold methyl group meets the twofold ring, and the potential repeats every
# 60°: $n = 6$.
#
# **Question.** Which symmetry number $\sigma_r$ must the rotor get?

# %% [markdown] answer
# $\sigma_r = 6$. One full turn of the methyl group passes six equivalent minima: three because its
# hydrogen atoms are indistinguishable, two because the ring looks the same from both sides. This is
# where the symmetry number of the first suspect comes back: the rotor takes it over, and the
# molecule as a whole keeps $\sigma = 1$.

# %% [markdown]
# The scan runs over one period, with the atoms 2 (ring), 1 (ring), 0 (methyl carbon) and 7
# (methyl hydrogen). The vertical axis again reaches up to $k_\mathrm{B}T$. The scan has worked: the
# barrier is printed above the picture.

# %%
toluene_index, toluene_overlap = rotor.torsion_mode(toluene_result, 1, 0)
toluene_I_r = rotor.reduced_inertia(toluene_result.molecule, 1, 0)  # kg m²
toluene_angles, toluene_energies, toluene_structures = tl.scan(toluene_result, (2, 1, 0, 7), steps=13, span=60)
V0_toluene = np.max(toluene_energies)  # kJ/mol, the highest point of the scan
print(f"torsion: mode {toluene_index}, overlap {toluene_overlap:.2f}; V0 = {V0_toluene:.3f} kJ/mol (measured 0.06)")
viz.scan(toluene_angles, toluene_energies, toluene_structures)

# %% [markdown]
# **Question.** Compare the calculated and the measured barrier of toluene with
# $k_\mathrm{B}T = 2.5$ kJ/mol and with the barrier of your hunt. Which of the three models fits the methyl group of toluene?

# %% [markdown] answer
# The free rotor, and the hindered rotor, which is nearly the same here. Both barriers are far below
# $k_\mathrm{B}T$ and far below the 2.2 kJ/mol at which the oscillator gives as much entropy as the
# free rotor: the methyl group of toluene rotates almost freely.

# %% [markdown]
# ### Exercise: The repair
#
# Does the rotor model remove the error of 23 J/(mol K)? Follow the two lines for ethane:
#
# 1. Build the hindered rotor of toluene.
# 2. Put it in place of the torsion mode of toluene.
#
# `thermo.hindered_rotor` sets $\sigma_r$ equal to `fold`.
#
# The cell then compares the result with the measurement and with Grimme's correction from Part 3.

# %%
# HINT: The rotor follows `ethane_rotor`, with the barrier and the moment of inertia of toluene. The potential of toluene has `fold=6`; with 3 the entropy comes out 6 J/(mol K) too large.
# HINT: The thermochemistry follows `ethane_hindered`: `tl.thermochemistry(toluene_result, replace={toluene_index: toluene_rotor})`.
toluene_rotor = thermo.hindered_rotor(V0_toluene * 1000 / N_A, toluene_I_r, T, fold=6)  # BLANK
toluene_hindered = tl.thermochemistry(toluene_result, replace={toluene_index: toluene_rotor})  # BLANK

toluene_grimme = tl.thermochemistry(toluene_result, vib="grimme")
print(f"harmonic:       S = {toluene_harmonic.S:.1f} J/(mol K)")
print(f"Grimme:         S = {toluene_grimme.S:.1f} J/(mol K)")
print(f"hindered rotor: S = {toluene_hindered.S:.1f} J/(mol K)")
print("measured:       S = 321")

# %% [markdown]
# **Question.** Grimme's correction knows nothing about the molecule except the wavenumber. How good
# is it here, compared with the rotor model?

# %% [markdown] answer
# The hindered rotor is 1 J/(mol K) away from the measurement, 0.3 kJ/mol in $G$; the barrier of
# GFN2-xTB is five times too small, which hardly matters this far below
# $k_\mathrm{B}T$. Grimme's correction removes only half of the error: it uses neither the true moment of
# inertia nor $\sigma_r$.

# %%
tl.budget.add(
    "methyl torsion: harmonic instead of hindered rotor", toluene_harmonic.G - toluene_hindered.G, "toluene"
)
tl.budget.add(
    "methyl torsion: quasi-RRHO (Grimme) instead of hindered rotor", toluene_grimme.G - toluene_hindered.G,
    "toluene",
)
tl.budget.plot();

# %% [markdown]
# ### Exercise: The methyl groups of 2-butene (optional)
#
# In Part 2 the softest mode of (Z)-2-butene lay at 81 cm⁻¹, a turn of the methyl groups.
# Scan one methyl torsion in each isomer and compare the barriers with the 2.2 kJ/mol of your
# hunt. In both isomers the dihedral angle is formed by the atoms 4, 0, 1, 2. The (Z) isomer is
# written out.

# %%
z_result = tl.optfreq(tl.Molecule.from_smiles(r"C/C=C\C", name="(Z)-2-butene"))
e_result = tl.optfreq(tl.Molecule.from_smiles("C/C=C/C", name="(E)-2-butene"))
z_angles, z_energies, z_structures = tl.scan(z_result, (4, 0, 1, 2), steps=13, span=120)

# HINT: Follow the line for (Z), with `e_result` and names that begin with `e_`.
# HINT: The barrier is the highest point of the scan, `np.max(e_energies)`, as for toluene.
e_angles, e_energies, e_structures = tl.scan(e_result, (4, 0, 1, 2), steps=13, span=120)  # BLANK
V0_e = np.max(e_energies)  # BLANK

print(f"(Z): V0 = {np.max(z_energies):.1f} kJ/mol")
print(f"(E): V0 = {V0_e:.1f} kJ/mol")

# %% [markdown]
# **Question.** With these barriers, what is the error of the harmonic $\Delta_\mathrm{r}S$ of
# (Z) → (E): too positive or too negative?

# %% [markdown] answer
# Too negative. The barrier of (Z), 1.2 kJ/mol, lies below the barrier of your hunt, 2.2 kJ/mol, so
# the oscillator gives (Z) too much entropy. For (E), with 5.3 kJ/mol, it gives too little, as for ethane. The crowded methyl
# groups of (Z) raise the energy of the minimum more than that of the top. A barrier
# only 1.5 kJ/mol higher would reverse the error of (Z): so close to the barrier of your hunt, the
# quality of the scan matters.

# %% [markdown]
# ## What to take away
#
# - A wrong result is found by testing suspects one at a time: here a mode that was no vibration.
# - A torsion is described by $I_r$, $V_0$ and $n$. Compare $V_0$ with $k_\mathrm{B}T$: well above, the oscillator fits; below about $0.9\,k_\mathrm{B}T$, the rotation is nearly free and the oscillator gives too much entropy.
# - The hindered rotor reproduces measured entropies; the general corrections of Part 3 are a rough substitute.
# - The explicit treatment needs a scan per rotor and assumes that the rotors are independent. With several coupled torsions and minima of different energy, the better picture is an ensemble of conformers: Part 5.

# %% [markdown]
# ## Going further (open)
#
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### A twofold rotor
#
# The OH group of phenol (`Oc1ccccc1`) turns in a twofold potential. Scan it and compare oscillator,
# hindered rotor and free rotor. Which $\sigma_r$ must the rotor get?

# %% [markdown] answer: Notes: A twofold rotor
# **Start.** The hydrogen atom of the OH group is atom 7:
#
# ```python
# phenol_result = tl.optfreq(tl.Molecule.from_smiles("Oc1ccccc1", name="phenol"))
# phenol_angles, phenol_energies, _ = tl.scan(phenol_result, (2, 1, 0, 7), steps=19, span=180)
# ```
#
# `rotor.torsion_mode(phenol_result, 1, 0)` and `rotor.reduced_inertia(phenol_result.molecule, 1, 0)`
# as for toluene; `fold=2` for the hindered rotor and `sigma=2` for the free rotor.
#
# **Result.** The torsion is mode 3 at 432 cm⁻¹ (overlap 0.91), and $V_0 = 23.7$ kJ/mol. The entropy
# of the torsion in J/(mol K):
#
# | oscillator | hindered rotor | free rotor |
# |---|---|---|
# | 3.6 | 4.5 | 12.8 |
#
# **Explanation.** The barrier is ten times $k_\mathrm{B}T$: the OH group stays in its two wells,
# and the oscillator is nearly right. $\sigma_r = 2$: the two minima of one turn are the same
# structure, turned by 180° about the C–O bond, because the ring looks the same from both sides.
# With $\sigma_r = 1$ the rotor would get $N k_\mathrm{B}\ln 2 = 5.8$ J/(mol K) too much.

# %% [markdown]
# ### Methanol
#
# The measured barrier of methanol, 4.5 kJ/mol, lies between those of toluene and ethane. Scan it
# (bond 1–0, dihedral 5, 1, 0, 2) and compare the three models.

# %% [markdown] answer: Notes: Methanol
# **Start.** `tl.scan(methanol_result, (5, 1, 0, 2), steps=13, span=120)`, with
# `methanol_result = tl.optfreq(tl.Molecule.from_smiles("CO", name="methanol"))`; then as for
# ethane, with the bond 1, 0.
#
# **Result.** The torsion is mode 0 at 373 cm⁻¹ (overlap 0.97). GFN2-xTB gives $V_0 = 6.7$ kJ/mol.
# The entropy of the torsion in J/(mol K):
#
# | oscillator | hindered rotor | free rotor | hindered rotor, measured $V_0$ |
# |---|---|---|---|
# | 4.5 | 6.5 | 8.5 | 7.5 |
#
# **Explanation.** With $V_0 \approx 2.7\,k_\mathrm{B}T$ the hindered rotor lies halfway between
# oscillator and free rotor; neither limit fits. The barrier of GFN2-xTB is 50 % too high, which
# costs 1 J/(mol K), or 0.3 kJ/mol in $G$.

# %% [markdown]
# ### A potential that is not a single cosine
#
# The central torsion of butane (`CCCC`, dihedral 0, 1, 2, 3) has three minima, *anti* and two
# *gauche*, and barriers of two different heights. Scan it over 360°, expand $V(\varphi)$ in a
# Fourier series and build the Hamiltonian matrix in the basis $e^{im\varphi}$ yourself (the source
# of `thermo.rotor_levels` shows the pattern for one cosine term). How much entropy do the levels
# give, compared with the harmonic torsion?

# %% [markdown] answer: Notes: A potential that is not a single cosine
# **Start.** With $V(\varphi) = \sum_k c_k e^{ik\varphi}$, the matrix elements are
# $\langle m|H|m'\rangle = \frac{\hbar^2 m^2}{2I_r}\delta_{mm'} + c_{m-m'}$. `np.fft.fft` gives the
# $c_k$ from 72 equally spaced points; the 73rd point of the scan repeats the first. `HBAR` comes from
# `thermolab.constants`.
#
# ```python
# butane_result = tl.optfreq(tl.Molecule.from_smiles("CCCC", name="butane"))
# angles, energies, _ = tl.scan(butane_result, (0, 1, 2, 3), steps=73, span=360)
# I_r = rotor.reduced_inertia(butane_result.molecule, 1, 2)
# c = np.fft.fft(energies[:-1] * 1000 / N_A) / 72         # c_k in J
# m = np.arange(-80, 81)
# hamiltonian = np.diag(HBAR**2 * m**2 / (2 * I_r)).astype(complex)
# for k in range(-6, 7):
#     hamiltonian += c[k] * np.eye(len(m), k=-k)          # c_(m - m')
# levels = np.linalg.eigvalsh(hamiltonian)
# butane_levels = thermo.levels_contribution(levels, T, sigma=1)
# ```
#
# **Result.** *Gauche* lies 2.5 kJ/mol above *anti* (at about ±67°); the barriers are 10.7 kJ/mol between
# *anti* and *gauche* and 20.7 kJ/mol between the two *gauche* forms. Terms up to $k = 6$ reproduce
# the scan within 0.05 kJ/mol. The torsion is mode 0 at 109 cm⁻¹ (overlap 0.76). Its entropy in
# J/(mol K):
#
# | oscillator | levels | free rotor |
# |---|---|---|
# | 13.7 | 25.3 | 31.5 |
#
# With `replace={0: butane_levels}` the entropy of butane rises from 301.1 to 312.6 J/(mol K).
#
# **Explanation.** The oscillator describes only the *anti* well. The levels cover all three wells,
# and at 298 K the *gauche* forms are populated: the entropy gains a part from the mixture of
# three forms, at most $N k_\mathrm{B}\ln 3 = 9.1$ J/(mol K). A molecule with several minima is
# better described as an ensemble of conformers: Part 5.

# %% [markdown]
# ### Two rotors at once
#
# Propane (`CCC`) carries two methyl groups. Find the torsion mode of each with `rotor.torsion_mode`
# and replace both by hindered rotors. What does the overlap say about the assumption that the two
# rotors are independent?

# %% [markdown] answer: Notes: Two rotors at once
# **Start.** `propane_result = tl.optfreq(tl.Molecule.from_smiles("CCC", name="propane"))`, then
# `rotor.torsion_mode(propane_result, 1, 0)` and `rotor.torsion_mode(propane_result, 1, 2)`.
# The barrier comes from a scan of one methyl group, `tl.scan(propane_result, (2, 1, 0, 3), steps=13,
# span=120)`.
#
# **Result.** Both calls return mode 0 (208 cm⁻¹) with an overlap of 0.72. Mode 1 (258 cm⁻¹,
# `viz.view(propane_result, mode=1)`) is the second torsion. Both modes turn both methyl groups: they
# are the two combinations of the two methyl turns, with the same sign and with opposite signs.
# $V_0 = 11.1$ kJ/mol. The entropy in J/(mol K):
#
# | | mode 0 | mode 1 | propane |
# |---|---|---|---|
# | oscillator | 8.6 | 7.0 | 268.8 |
# | hindered rotor in both modes | 9.6 | 9.6 | 272.4 |
#
# Tabulated: 270 J/(mol K).
#
# **Explanation.** An overlap of 0.72, close to $1/\sqrt2 = 0.71$, means that each normal mode moves
# both methyl groups with equal amplitude. The two combinations have different wavenumbers: the
# methyl groups are coupled, through the potential and through the frame against which both turn.
# The one-dimensional models neglect this coupling. Here the two rotors raise $S$ by 3.6 J/(mol K) and
# overshoot the tabulated value by about 2 J/(mol K), 0.7 kJ/mol in $G$.
