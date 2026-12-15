# %% [markdown]
# # Part 4 · Internal rotation
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Treat one soft mode as what it is: the rotation of a methyl group
# against the rest of the molecule in a periodic potential. After this part you can
#
# - obtain a torsion potential from a relaxed scan and extract barrier $V_0$ and periodicity $n$,
# - compute the partition function of a hindered rotor from its energy levels,
# - place the hindered rotor between its two limits, harmonic oscillator and free rotor,
# - replace a normal mode in the thermochemistry by a better model and quantify the effect.
#
# The model is
#
# $$\hat H = -\frac{\hbar^2}{2 I_r}\frac{\mathrm{d}^2}{\mathrm{d}\varphi^2} + \frac{V_0}{2}\left(1-\cos n\varphi\right),$$
#
# with the reduced moment of inertia $I_r$ and the characteristic temperature
# $\Theta_r = \hbar^2/(2 I_r k_\mathrm{B})$.
#
# The first cell loads what this part needs:
#
# - NumPy, pandas for tables, matplotlib for plots, and `interact` for sliders;
# - ThermoLab as `tl`, with its modules `rotor` (bonds, torsion modes, moments of inertia), `thermo` (formulas) and `viz` (pictures);
# - the constants $k_\mathrm{B}$, $N_\mathrm{A}$, $R = N_\mathrm{A}k_\mathrm{B}$ and the Hartree in kJ/mol (table at the end of Part 0).
#
# `T` is the temperature used throughout, 298.15 K.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, K_B, N_A, R

T = 298.15  # K

# %% [markdown]
# ## Ethane: the motion
#
# The softest mode of ethane is the torsion about the C–C bond.

# %%
ethane = tl.Molecule.from_smiles("CC", name="ethane")
ethane_result = tl.optfreq(ethane)
print("lowest modes / cm⁻¹:", np.round(ethane_result.frequencies[:4]))
viz.view(ethane_result, mode=0)

# %% [markdown]
# `rotor.torsion_mode(result, 0, 1)` finds the normal mode that belongs to the
# rotation about the bond between atoms 0 and 1 (atoms are numbered from 0; here the
# two carbon atoms). It returns two values, which the next cell names
# `ethane_torsion_index` (the number of the mode) and `ethane_overlap` (1 for a pure
# rotation about the bond). `rotor.reduced_inertia` computes $I_r$ in kg m².

# %%
ethane_torsion_index, ethane_overlap = rotor.torsion_mode(ethane_result, 0, 1)
ethane_I_r = rotor.reduced_inertia(ethane_result.molecule, 0, 1)  # kg m²
ethane_nu_torsion = ethane_result.frequencies[ethane_torsion_index]  # cm⁻¹
print(f"torsion: mode {ethane_torsion_index} at {ethane_nu_torsion:.0f} cm⁻¹, overlap {ethane_overlap:.2f}")
print(f"I_r = {ethane_I_r:.2e} kg m²,  Θ_r = {thermo.rotor_temperature(ethane_I_r):.1f} K")

# %% [markdown]
# For two identical methyl groups turning against each other,
# $I_r = I_\mathrm{CH_3}/2$: each group contributes its moment of inertia about the
# bond axis, combined like a reduced mass.
#
# ## The potential
#
# A relaxed scan turns one H–C–C–H dihedral angle step by step and optimises
# everything else. One period of 120° is enough. The dihedral angle is given by four
# atom numbers. To find them, list the atoms and the bonds: `enumerate` pairs each
# element symbol with its number, and `rotor.bonds` lists the bonded pairs.

# %%
print(list(enumerate(ethane_result.molecule.symbols)))
print("bonds:", rotor.bonds(ethane_result.molecule))

# %% [markdown]
# Atoms 2, 0, 1, 5 form an H–C–C–H dihedral angle. `tl.scan` returns the angles in
# degree, the energies relative to the lowest point in kJ/mol, and the structures.
# `viz.fit_barrier` fits $V_0$ of the model potential with periodicity $n = 3$ to
# the scan; `viz.torsion` plots both.

# %%
angles, energies, structures = tl.scan(ethane_result, (2, 0, 1, 5), steps=25, span=120)
V0_ethane = viz.fit_barrier(angles, energies, fold=3)  # kJ/mol
viz.torsion(angles, energies, barrier=V0_ethane, fold=3)
print(f"V0 = {V0_ethane:.1f} kJ/mol (measured 12.0 kJ/mol);  N k_B T = {N_A * K_B * T / 1000:.1f} kJ/mol")

# %%
viz.view_frames(structures)

# %% [markdown]
# **Question.** The barrier is about four times $k_\mathrm{B}T$ at room temperature.
# Is the torsion of ethane closer to a vibration or to a rotation? Does the harmonic
# wavenumber fit the curvature of this potential? For
# $V = V_0(1-\cos n\varphi)/2$ the curvature at the minimum is $n^2V_0/2$;
# `thermo.torsion_wavenumber` turns it into a wavenumber. Like all functions of
# `thermo`, it takes the barrier in J per molecule: `V0_ethane * 1000 / N_A`
# converts kJ/mol (1000 J per kJ, $N_\mathrm{A}$ molecules per mole).

# %%
nu_from_scan = thermo.torsion_wavenumber(V0_ethane * 1000 / N_A, ethane_I_r, fold=3)
print(f"from the scan: {nu_from_scan:.0f} cm⁻¹,  from the Hessian: {ethane_nu_torsion:.0f} cm⁻¹")

# %% [markdown] answer
# Closer to a vibration: with $V_0 \approx 4\,k_\mathrm{B}T$ the molecule spends most
# of its time near the bottom of a well, but the upper populated levels already feel
# that the well is softer than a parabola. The curvature of the scanned potential
# gives nearly the same wavenumber as the Hessian, so near the minimum the harmonic
# description fits.

# %% [markdown]
# ## Energy levels and partition function
#
# The levels follow from diagonalising $\hat H$ in the basis $e^{im\varphi}$. Deep in
# the wells they are evenly spaced like those of an oscillator (three wells: each
# level threefold); above the barrier they approach the free-rotor pattern $\propto m^2$.
# The slider sets $V_0$ in kJ/mol. You do not need to understand the code of this
# cell: it only draws the slider and the picture.

# %%
@interact(barrier=(0.0, 30.0, 0.5))
def levels(barrier=12.0):
    viz.rotor_levels(barrier, ethane_I_r, fold=3)
    plt.ylim(0, 40)
    plt.title(f"V0 = {barrier:.1f} kJ/mol; dashed: k_B T")

# %% [markdown]
# The partition function is the direct sum over the levels, divided by the
# symmetry number $\sigma_r = 3$ of the rotor (three indistinguishable orientations
# of the methyl group):
#
# $$q_\text{hr} = \frac{1}{\sigma_r}\sum_j e^{-E_j/k_\mathrm{B}T}.$$
#
# Three models for the same mode, each evaluated per molecule in SI units (barrier
# in J per molecule, moment of inertia in kg m²); `fold` is the periodicity $n$:
#
# - harmonic oscillator: `thermo.oscillator_entropy(nu, T)` at the wavenumber `nu` of the curvature;
# - hindered rotor: `thermo.hindered_rotor(barrier_J, inertia, T, fold=fold)` computes the levels and returns the contribution of the rotor, divided by $\sigma_r = n$; its entropy per molecule is `.S`;
# - free rotor ($V_0 = 0$): `thermo.free_rotor(inertia, T, sigma=fold)`, again with `.S`. Without `sigma=fold` it would count every orientation as distinct ($\sigma_r = 1$).
#
# ### Exercise · Three models for one barrier
#
# Complete the function `three_models`, which returns the entropies of the three
# models in a dictionary (pairs of names and values, as in Part 2). The barrier enters
# in kJ/mol and is converted to J per molecule in the first line. The lines for the
# oscillator and for the hindered rotor are written out; write the lines for its
# entropy and for the free rotor, following them. For ethane you should get about
# 6.1, 7.6 and 12.1 J/(mol K).

# %%
# HINT: The entropy per molecule is `.S` of the contribution; times `N_A` gives J/(mol K), as in the line for `S_oscillator`.
# HINT: The free rotor needs no barrier: `thermo.free_rotor` takes `inertia`, `T` and `sigma=fold`. Its entropy follows the pattern of `S_hindered`.
def three_models(barrier, inertia, fold, T=T):
    """Entropies in J/(mol K) of one torsion as oscillator, hindered rotor and free rotor; barrier in kJ/mol."""
    barrier_J = barrier * 1000 / N_A  # J per molecule
    nu = thermo.torsion_wavenumber(barrier_J, inertia, fold)  # cm⁻¹
    S_oscillator = thermo.oscillator_entropy(nu, T) * N_A
    hindered = thermo.hindered_rotor(barrier_J, inertia, T, fold=fold)
    S_hindered = hindered.S * N_A  # BLANK
    free = thermo.free_rotor(inertia, T, sigma=fold)  # BLANK
    S_free = free.S * N_A  # BLANK
    return {"harmonic oscillator": S_oscillator, "hindered rotor": S_hindered, "free rotor": S_free}


ethane_models = three_models(V0_ethane, ethane_I_r, 3)
print(f"harmonic oscillator: S = {ethane_models['harmonic oscillator']:.2f} J/(mol K)")
print(f"hindered rotor:      S = {ethane_models['hindered rotor']:.2f} J/(mol K)")
print(f"free rotor:          S = {ethane_models['free rotor']:.2f} J/(mol K)")

# %% [markdown]
# The next cell plots the three entropies against the barrier height from 0.05 to
# 40 kJ/mol. `np.geomspace` gives barriers evenly spaced on a logarithmic axis. The
# square brackets build a list with the dictionary of `three_models` for every
# barrier `b`; `pd.DataFrame` turns it into a table with one row per barrier and one
# column per model, and `curves.plot(logx=True)` draws each column. The vertical
# lines mark ethane (solid) and $N k_\mathrm{B}T$ (dotted).

# %%
barriers = np.geomspace(0.05, 40, 60)  # kJ/mol
curves = pd.DataFrame([three_models(b, ethane_I_r, 3) for b in barriers], index=barriers)

ax = curves.plot(logx=True, figsize=(5.8, 3.8))
ax.axvline(V0_ethane, color="0.5", lw=0.8)
ax.axvline(N_A * K_B * T / 1000, color="0.5", lw=0.8, ls=":")
ax.set_ylim(0, 30)
ax.set_xlabel("$V_0$ / kJ mol$^{-1}$")
ax.set_ylabel("S / J mol$^{-1}$ K$^{-1}$");

# %% [markdown]
# **Question.** Where does each limit hold, and where does ethane lie?

# %% [markdown] answer
# For $V_0 \ll k_\mathrm{B}T$ the hindered rotor is a free rotor; the oscillator
# entropy diverges there. For $V_0 \gg k_\mathrm{B}T$ the hindered rotor follows the
# oscillator with a small positive offset: the wells are softer than parabolas, so
# the levels lie closer together. Ethane lies in between, nearer to the oscillator.

# %% [markdown]
# ## Put the rotor into the thermochemistry
#
# `replace={ethane_torsion_index: ethane_rotor}` is a dictionary: it takes the mode
# with this number out of the harmonic sum and puts the contribution `ethane_rotor`
# in its place.

# %%
ethane_rotor = thermo.hindered_rotor(V0_ethane * 1000 / N_A, ethane_I_r, T, fold=3)
ethane_harmonic = tl.thermochemistry(ethane_result)
ethane_hindered = tl.thermochemistry(ethane_result, replace={ethane_torsion_index: ethane_rotor})

ethane_hindered.table()

# %%
dG_ethane_rotor = ethane_hindered.G - ethane_harmonic.G
print(f"ΔS = {ethane_hindered.S - ethane_harmonic.S:.2f} J/(mol K),  ΔG = {dG_ethane_rotor:.2f} kJ/mol")
print(f"S = {ethane_hindered.S:.1f} J/(mol K) (harmonic {ethane_harmonic.S:.1f}, measured 229.2)")

# %% [markdown]
# ## Three methyl groups, three regimes
#
# | molecule | measured barrier / kJ mol⁻¹ | periodicity |
# |---|---|---|
# | ethane | 12.0 | 3 |
# | methanol | 4.5 | 3 |
# | toluene | 0.06 | 6 |
#
# In toluene the threefold methyl group meets the twofold ring: the potential
# repeats every 60° and nearly vanishes. All six minima per turn are equivalent,
# three through the methyl group and two through the ring, so $\sigma_r = 6$:
# `thermo.hindered_rotor` uses $\sigma_r = n$. With this choice the rotor with a high
# barrier reduces to the oscillator of a single well.
#
# ### Exercise · Analysis of a methyl rotor
#
# The function `analyse` performs the whole analysis for a methyl group attached
# through the bond `i`–`j` (`j` is the methyl carbon): optimisation, torsion mode,
# $I_r$, a scan over one period, and the entropy of the torsion in several models.
# The barrier is the highest point of the scan; `barrier_J` is the same barrier in
# J per molecule. Complete the three lines that put the hindered rotor into the
# thermochemistry. They follow the three lines for ethane in *Put the rotor into the
# thermochemistry*, with the names used inside the function:
#
# | for ethane | inside `analyse` |
# |---|---|
# | `V0_ethane * 1000 / N_A` | `barrier_J` |
# | `ethane_I_r` | `inertia` |
# | `fold=3` | `fold=fold` |
# | `ethane_result` | `result` |
# | `ethane_torsion_index` | `mode_index` |
# | `ethane_harmonic` | `harmonic_thermo` |
#
# The cell then runs the analysis for the three molecules and prints one line for
# each; for toluene you should get $S \approx 9$ J/(mol K) for the hindered rotor and
# $\Delta G \approx +5$ kJ/mol. The dihedral angles were found as for ethane.

# %%
# HINT: `methyl_rotor` follows `ethane_rotor`, `rotor_thermo` follows `ethane_hindered`, and `dG_rotor` follows `dG_ethane_rotor`. Write each with the names of the right column of the table.
# HINT: `thermo.hindered_rotor` takes `barrier_J`, `inertia`, `T` and `fold=fold`. In `replace=`, the dictionary pairs `mode_index` with `methyl_rotor`. `dG_rotor` is $G$ of `rotor_thermo` minus $G$ of `harmonic_thermo`.
def analyse(smiles, name, i, j, dihedral, fold):
    """Scan the methyl torsion about the bond i-j and compare the models. Returns a dictionary."""
    molecule = tl.Molecule.from_smiles(smiles, name=name)
    result = tl.optfreq(molecule)
    mode_index, overlap = rotor.torsion_mode(result, i, j)
    nu = result.frequencies[mode_index]  # cm⁻¹
    inertia = rotor.reduced_inertia(result.molecule, i, j)  # kg m²
    scan_angles, scan_energies, scan_structures = tl.scan(result, dihedral, steps=13, span=360 / fold)
    barrier = np.max(scan_energies)  # kJ/mol
    barrier_J = barrier * 1000 / N_A  # J per molecule

    S_harmonic = thermo.oscillator_entropy(nu, T) * N_A
    S_grimme = thermo.grimme_entropy(nu, T) * N_A
    free = thermo.free_rotor(inertia, T, sigma=fold)
    S_free = free.S * N_A
    harmonic_thermo = tl.thermochemistry(result)

    methyl_rotor = thermo.hindered_rotor(barrier_J, inertia, T, fold=fold)  # BLANK
    rotor_thermo = tl.thermochemistry(result, replace={mode_index: methyl_rotor})  # BLANK
    dG_rotor = rotor_thermo.G - harmonic_thermo.G  # BLANK
    S_hindered = methyl_rotor.S * N_A
    print(f"{name}: S hindered = {S_hindered:.2f} J/(mol K), ΔG = {dG_rotor:.2f} kJ/mol")

    return {
        "ν / cm⁻¹": nu,
        "overlap": overlap,
        "Θ_r / K": thermo.rotor_temperature(inertia),
        "V0 / kJ/mol": barrier,
        "S harmonic": S_harmonic,
        "S grimme": S_grimme,
        "S hindered": S_hindered,
        "S free": S_free,
        "ΔG / kJ/mol": dG_rotor,
    }


ethane_row = analyse("CC", "ethane", 0, 1, (2, 0, 1, 5), 3)
methanol_row = analyse("CO", "methanol", 1, 0, (5, 1, 0, 2), 3)
toluene_row = analyse("Cc1ccccc1", "toluene", 1, 0, (2, 1, 0, 7), 6)

methyl_table = pd.DataFrame([ethane_row, methanol_row, toluene_row], index=["ethane", "methanol", "toluene"])
methyl_table.round(2)

# %% [markdown]
# The table has one row per molecule, built by `pd.DataFrame` from the three
# dictionaries; `methyl_table.round(2)` shows it with two decimals. Entropies are in
# J/(mol K). The warning concerns the torsion of toluene, the mode that the rotor
# replaces. The row for ethane differs slightly from the section above: `analyse`
# takes the highest point of a coarser scan (13 points) instead of the fitted $V_0$.
#
# **Questions.**
#
# 1. For which molecules is the harmonic oscillator acceptable, and for which is it wrong by almost a factor of ten in $K$?
# 2. Compare the hindered-rotor entropies with Grimme's interpolation. How well does the generic repair do?
# 3. The calculated barriers differ from the measured ones. How sensitive is the entropy to the barrier? Use the curves of *Three models for one barrier*.

# %% [markdown] answer
# 1. Ethane and methanol: errors of about 0.5 kJ/mol. Toluene: the harmonic mode at
#    13 cm⁻¹ carries about 31 J/(mol K), the rotor about 9; the difference is more than
#    5 kJ/mol in $G$.
# 2. The interpolation removes about half of the error for toluene. It knows neither
#    the true moment of inertia nor $\sigma_r$, so about 11 J/(mol K) remain; for
#    ethane and methanol it changes nothing.
# 3. Near ethane's barrier, a change of the barrier by 30 % changes the entropy by
#    about 1.5 J/(mol K), that is $G$ by less than 0.5 kJ/mol. The barrier need not be
#    very accurate; the model has to be right.

# %%
tl.budget.add(
    "methyl torsion: harmonic instead of hindered rotor", -toluene_row["ΔG / kJ/mol"], "toluene",
    "nearly free rotor; ethane and methanol: < 1 kJ/mol",
    part=4,
)
tl.budget.table()

# %% [markdown]
# ## Exercise · The methyl groups of 2-butene (optional)
#
# In Part 2 the entropy difference between (Z)- and (E)-2-butene rested on the
# methyl torsions. Run `analyse` for one methyl group of each isomer and compare the
# barriers. In both isomers atom 0 is a methyl carbon, atom 1 the carbon of the
# double bond next to it, atom 2 the other carbon of the double bond and atom 4 a
# hydrogen atom of the methyl group, as the listing shows. The line for the (Z) isomer is written out. In SMILES, `/`
# and `\` mark the arrangement at the double bond (see Part 2).

# %%
butene = tl.Molecule.from_smiles(r"C/C=C\C", name="(Z)-2-butene")
print(list(enumerate(butene.symbols)))
print("bonds:", rotor.bonds(butene))

# %%
# HINT: The (E) isomer has the SMILES `"C/C=C/C"`; the atom numbers are the same as for (Z).
# HINT: Copy the line for `z_row` and change the SMILES string and the name.
z_row = analyse(r"C/C=C\C", "(Z)-2-butene", 1, 0, (4, 0, 1, 2), 3)
e_row = analyse("C/C=C/C", "(E)-2-butene", 1, 0, (4, 0, 1, 2), 3)  # BLANK

butene_table = pd.DataFrame([z_row, e_row], index=["(Z)-2-butene", "(E)-2-butene"])
print(f"(E): V0 = {e_row['V0 / kJ/mol']:.2f} kJ/mol")
butene_table.round(2)

# %% [markdown]
# **Question.** Is the harmonic treatment equally good for both isomers, and what
# does that mean for $\Delta_\mathrm{r}S$?

# %% [markdown] answer
# The barrier of the (Z) isomer is clearly lower. The absolute energies of the two
# scans (not shown) say why: the (Z) isomer lies 6.4 kJ/mol above the (E) isomer at
# the minimum of the torsion, but only 2.3 kJ/mol at its top; the crowded methyl
# groups raise the energy of the minimum more than that of the top. The torsion of
# the (Z) isomer lies close to the free-rotor limit, and the harmonic oscillator
# overestimates its entropy (by about 0.7 J/(mol K)); for the (E) isomer it
# underestimates it (by about 1.4 J/(mol K)). The errors do not cancel in
# $\Delta_\mathrm{r}S$ but add up: about 2 J/(mol K) per methyl group, about
# 4 J/(mol K) for the two methyl groups, as much as $\Delta_\mathrm{r}S$ itself. Note
# also the overlap well below 1: the two methyl torsions of each isomer couple, and
# a one-dimensional rotor is itself a model.

# %% [markdown]
# ## What to take away
#
# - A torsion is described by three numbers: $I_r$, $V_0$ and $n$. Compare $V_0$ with $k_\mathrm{B}T$ to see which limit applies.
# - The hindered rotor interpolates physically between oscillator and free rotor; the generic quasi-RRHO repair imitates this without knowing the motion.
# - For barriers of several $k_\mathrm{B}T$ the harmonic oscillator is adequate. For nearly free rotors it is wrong by several kJ/mol per rotor.
# - The explicit treatment needs a scan per rotor and assumes that the rotors are independent. With many coupled torsions, the better picture is an ensemble of conformers: Part 5.

# %% [markdown]
# ## Going further (open)
#
# - **A twofold rotor.** The OH group of phenol (`Oc1ccccc1`) turns in a twofold potential with a barrier of about 14 kJ/mol. Scan it, and compare oscillator, hindered rotor and free rotor. Which symmetry number must the rotor get so that, for a high barrier, it reduces to the harmonic oscillator of one well? Compare with the symmetry number of the point group of phenol.
# - **A potential that is not a single cosine.** For hydrogen peroxide (`OO`) or for the C–C–C–C torsion of butane the potential has several different minima. Generalise the level calculation: expand your scanned $V(\varphi)$ in a Fourier series and build the Hamiltonian matrix in the basis $e^{im\varphi}$ yourself (the function `thermo.rotor_levels` shows the pattern for one cosine term). Compare the resulting entropy with the single-cosine model.
# - **Two rotors at once.** Propane, dimethyl ether and acetone carry two methyl groups on one centre. Treat both as independent hindered rotors and replace both modes. How good is the overlap of each torsion mode with a pure single-rotor motion, and what does that tell you about the assumption of independence?
# - **Temperature.** Plot the entropy of the toluene methyl rotor in the three models from 50 to 1000 K. At which temperature would even ethane's torsion count as a free rotor?

# %% [markdown] answer: Notes on these questions
# Phenol: the two minima are equivalent through the twofold symmetry of the ring,
# which the point group of the planar minimum ($C_s$, $\sigma = 1$) does not
# contain. The rotor therefore carries it: $\sigma_r = n = 2$, the default of
# `thermo.hindered_rotor` with `fold=2`. With $\sigma_r = 1$ both wells would be
# counted as distinct and $S$ would be too high by $N k_\mathrm{B}\ln 2$. General
# potential: with $V(\varphi) = \sum_k c_k e^{ik\varphi}$ the matrix elements are
# $H_{mm'} = \frac{\hbar^2 m^2}{2I_r}\delta_{mm'} + c_{m-m'}$. Two rotors: the
# normal modes are the in-phase and out-of-phase combinations, so the overlap with a
# single-rotor motion is near 0.7; the one-dimensional models neglect the coupling.
