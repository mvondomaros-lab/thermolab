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
# Translation and rotation need only mass and geometry, which GFN2-xTB gives well. Two suspects
# remain.
#
# - **The symmetry number.** The program found $\sigma = 1$. If the methyl group is regarded as a ball, the molecule has $\sigma = 2$. Compute $S$ with the option `sigma=2`.
# - **The softest vibration.** Compute the harmonic entropy of the lowest mode with `thermo.oscillator_entropy` (Part 3), and compare it with a freely rotating methyl group, 15.1 J/(mol K).

# %%
# HINT: The option is written as in Part 1: `tl.thermochemistry(toluene_result, sigma=2)`; its entropy is `.S`.
# HINT: The lowest wavenumber is `toluene_result.frequencies[0]`; `thermo.oscillator_entropy(nu, T)` is per molecule: if the cell prints 0.0, the factor `N_A` is missing.
S_sigma2 = tl.thermochemistry(toluene_result, sigma=2).S  # BLANK
S_lowest = thermo.oscillator_entropy(toluene_result.frequencies[0], T) * N_A  # BLANK

print(f"with σ = 2:        S = {S_sigma2:.1f} J/(mol K)")
print(f"lowest mode alone: S = {S_lowest:.1f} J/(mol K), at {toluene_result.frequencies[0]:.0f} cm⁻¹")
viz.view(toluene_result, mode=0)

# %% [markdown]
# **Question.** Which suspect explains the error?

# %% [markdown] answer
# The lowest mode: it carries 31 J/(mol K), twice as much as a methyl group could have even if it
# rotated freely. The 3D view shows why: it is the methyl group turning against the ring, not a
# vibration. The symmetry number removes only 6 of the 23 J/(mol K); it will come back as part of
# the rotor model.

# %% [markdown]
# A turning group needs a model of its own. Ethane, with a clear barrier, shows how to build it.
#
# ## Ethane: the barrier
#
# The softest mode of ethane is the torsion about the C–C bond, between the atoms 0 and 1. The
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
# A relaxed scan turns the H–C–C–H dihedral angle of the atoms 2, 0, 1, 5 step by step over one
# period of 120° and optimises everything else at each step. `viz.fit_barrier` fits the model
# potential
#
# $$V(\varphi) = \frac{V_0}{2}\left(1-\cos 3\varphi\right)$$
#
# to the scan. Estimate the barrier $V_0$ first.

# %%
my_estimate = None  # kJ/mol

angles, energies, structures = tl.scan(ethane_result, (2, 0, 1, 5), steps=25, span=120)
V0_ethane = viz.fit_barrier(angles, energies, fold=3)  # kJ/mol
tl.estimate("rotation barrier of ethane", my_estimate, V0_ethane, "kJ/mol")

# %% [markdown] answer: How to estimate it
# At the top of the barrier the C–H bonds of the two halves are eclipsed. Organic chemistry
# assigns about 4 kJ/mol to each eclipsed pair of C–H bonds, and ethane has three: 12 kJ/mol,
# which is also the measured value.

# %%
viz.torsion(angles, energies, barrier=V0_ethane, fold=3)
viz.view_frames(structures)

# %% [markdown]
# The barrier is about four times $k_\mathrm{B}T$ (dashed line).
#
# ## Energy levels and entropy
#
# The levels of a rotor in this potential follow from the Schrödinger equation with the
# moment of inertia $I_r$; the partition function is the sum over them, divided by the symmetry
# number $\sigma_r = 3$ of the rotor (three indistinguishable positions of a methyl group).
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
# Complete the lines for the hindered and the free rotor of ethane. You should get about 7.6 and
# 12.1 J/(mol K).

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
# The slider sets $V_0$ for a rotor with the moment of inertia of ethane. The picture shows the
# potential and the levels; the dashed line is $k_\mathrm{B}T$. You do not need to understand the code
# of this cell.
#
# **Find the barrier** at which the oscillator gives exactly as much entropy as the free rotor:
# lower $V_0$ until the two printed values agree.

# %%
@viz.sliders(barrier=(0.1, 15.0, 0.1))
def levels(barrier=10.6):
    barrier_J = barrier * 1000 / N_A
    nu = thermo.torsion_wavenumber(barrier_J, ethane_I_r, fold=3)
    print(f"oscillator ({nu:.0f} cm⁻¹): S = {thermo.oscillator_entropy(nu, T) * N_A:5.2f} J/(mol K)")
    print(f"hindered rotor:       S = {thermo.hindered_rotor(barrier_J, ethane_I_r, T, fold=3).S * N_A:5.2f} J/(mol K)")
    print(f"free rotor:           S = {thermo.free_rotor(ethane_I_r, T, sigma=3).S * N_A:5.2f} J/(mol K)")
    ax = viz.rotor_levels(barrier, ethane_I_r, fold=3)
    ax.set_ylim(0, 16)

# %% [markdown] answer
# At about 2.2 kJ/mol, just below $k_\mathrm{B}T = 2.5$ kJ/mol; the wavenumber is then about
# 130 cm⁻¹. Below this barrier the oscillator gives more entropy than a free rotation could have,
# and the hindered rotor is already close to the free rotor. The levels show the change: deep in
# the wells they are evenly spaced like those of an oscillator, three at a time; above the barrier
# they spread apart like those of a free rotor. The crossing barrier hardly depends on the moment
# of inertia: it lies near $0.9\,k_\mathrm{B}T$ for any methyl group.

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
# For ethane the rotor changes little, and it hits the measured value.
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
# where the symmetry number of the first suspect comes back: the rotor carries it, and the
# molecule as a whole keeps $\sigma = 1$.

# %% [markdown]
# The scan runs over one period, with the atoms 2 (ring), 1 (ring), 0 (methyl carbon) and 7
# (methyl hydrogen).

# %%
toluene_index, toluene_overlap = rotor.torsion_mode(toluene_result, 1, 0)
toluene_I_r = rotor.reduced_inertia(toluene_result.molecule, 1, 0)  # kg m²
toluene_angles, toluene_energies, toluene_structures = tl.scan(toluene_result, (2, 1, 0, 7), steps=13, span=60)
V0_toluene = np.max(toluene_energies)  # kJ/mol, the highest point of the scan
print(f"torsion: mode {toluene_index}, overlap {toluene_overlap:.2f}; V0 = {V0_toluene:.3f} kJ/mol (measured 0.06)")

# %% [markdown]
# Both barriers are far below the 2.2 kJ/mol of your hunt: the methyl group of toluene rotates
# freely.
#
# ### Exercise: The repair
#
# Build the hindered rotor of toluene and put it in place of its torsion mode, following the two
# lines for ethane. Then compare with the measurement, and with Grimme's repair from Part 3.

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
# **Question.** What remains wrong, and how good is the generic repair?

# %% [markdown] answer
# The hindered rotor is 1 J/(mol K) away from the measurement, 0.3 kJ/mol in $G$; the barrier of
# GFN2-xTB is five times too small, but both barriers are far below $k_\mathrm{B}T$ and give the same
# free rotor. Grimme's repair removes only half of the error: it knows neither the true moment of
# inertia nor $\sigma_r$.

# %%
tl.budget.add(
    "methyl torsion: harmonic instead of hindered rotor", toluene_harmonic.G - toluene_hindered.G,
    "toluene", part=4,
)
tl.budget.add(
    "methyl torsion: quasi-RRHO (Grimme) instead of hindered rotor", toluene_grimme.G - toluene_hindered.G,
    "toluene", part=4,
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
# **Question.** For which isomer does the harmonic oscillator give the methyl groups too much
# entropy, and what does that mean for $\Delta_\mathrm{r}S$ of (Z) → (E)?

# %% [markdown] answer
# For (Z): its barrier of 1.2 kJ/mol lies below the crossing, so the oscillator gives more than the
# rotor. For (E), with 5.3 kJ/mol, the oscillator gives less, as for ethane. The crowded methyl
# groups of (Z) raise the energy of the minimum more than that of the top. The two errors do not
# cancel in $\Delta_\mathrm{r}S$; they add up.

# %% [markdown]
# ## What to take away
#
# - A wrong result is found by testing suspects one at a time: here a mode that was no vibration.
# - A torsion is described by $I_r$, $V_0$ and $n$. Compare $V_0$ with $k_\mathrm{B}T$: well above, the oscillator fits; below about $0.9\,k_\mathrm{B}T$, the rotation is free and the oscillator gives too much entropy.
# - The hindered rotor reproduces measured entropies; the generic repair of Part 3 only imitates it.
# - The explicit treatment needs a scan per rotor and assumes that the rotors are independent. With several coupled torsions and minima of different energy, the better picture is an ensemble of conformers: Part 5.

# %% [markdown]
# ## Going further (open)
#
# - **A twofold rotor.** The OH group of phenol (`Oc1ccccc1`) turns in a twofold potential. Scan it and compare oscillator, hindered rotor and free rotor. Which $\sigma_r$ must the rotor get?
# - **Methanol.** Its measured barrier, 4.5 kJ/mol, lies between those of toluene and ethane. Scan it (bond 1–0, dihedral 5, 1, 0, 2) and compare the three models.
# - **A potential that is not a single cosine.** For hydrogen peroxide (`OO`) the potential has two different barriers. Expand your scanned $V(\varphi)$ in a Fourier series and build the Hamiltonian matrix in the basis $e^{im\varphi}$ yourself (`thermo.rotor_levels` shows the pattern for one cosine term).
# - **Two rotors at once.** Propane and acetone carry two methyl groups. Replace both torsion modes. How large is the overlap of each mode with a single-rotor motion, and what does that say about the assumption of independence?

# %% [markdown] answer: Notes on these questions
# Phenol: the two minima are equivalent through the twofold symmetry of the ring, so
# $\sigma_r = n = 2$; with $\sigma_r = 1$ the entropy would be too high by $N k_\mathrm{B}\ln 2$.
# Methanol: the hindered rotor lies above the oscillator, closer to it than to the free rotor.
# General potential: with $V(\varphi) = \sum_k c_k e^{ik\varphi}$ the matrix elements are
# $H_{mm'} = \frac{\hbar^2 m^2}{2I_r}\delta_{mm'} + c_{m-m'}$. Two rotors: the normal modes are the
# in-phase and out-of-phase combinations, with an overlap near 0.7 with a single-rotor motion; the
# one-dimensional models neglect the coupling.
