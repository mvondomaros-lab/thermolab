# %% [markdown]
# # Part 3 · Soft modes and quasi-RRHO
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Find out where the harmonic oscillator fails, what the common repairs
# do, and how much they change $G$. After this part you can
#
# - explain why modes with $h\nu < k_\mathrm{B}T$ dominate the vibrational entropy,
# - apply the interpolation of Grimme and the frequency raising of Truhlar and state what each assumes,
# - recognise structures that are not minima,
# - quantify the uncertainty that soft modes add to an association free energy.
#
# The first cell loads what this part needs:
#
# - NumPy, pandas for tables, and `interact` for sliders;
# - ThermoLab as `tl`, with its modules `thermo` (formulas) and `viz` (pictures);
# - the constants $k_\mathrm{B}$, $N_\mathrm{A}$, $R = N_\mathrm{A}k_\mathrm{B}$ and the Hartree in kJ/mol (table at the end of Part 0).
#
# `T` is the temperature used throughout, 298.15 K.

# %%
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, K_B, N_A, R

T = 298.15  # K

# %% [markdown]
# ## The entropy of one mode
#
# For a harmonic oscillator with $x = \Theta_\text{vib}/T$
#
# $$\frac{S}{N k_\mathrm{B}} = \frac{x}{e^{x}-1} - \ln\!\left(1-e^{-x}\right)\;\xrightarrow{\;x\ll1\;}\;1 + \ln\frac{T}{\Theta_\text{vib}}.$$
#
# The entropy grows without bound as the wavenumber goes to zero.
# `thermo.oscillator_entropy(nu, T)` evaluates the formula per molecule in J/K. The
# `for` loop runs the indented lines once for each wavenumber `nu_example` in the list.

# %%
for nu_example in [3000, 1000, 300, 100, 50, 20, 10]:
    S_mode = thermo.oscillator_entropy(nu_example, T) * N_A  # J/(mol K)
    print(f"{nu_example} cm⁻¹:  S = {S_mode:.2f} J/(mol K),  -TS = {-T * S_mode / 1000:.2f} kJ/mol")

# %% [markdown]
# ### Exercise · Free energy of one mode
#
# Confirm the rule of thumb from the exercises of the lecture: for a soft mode,
# halving the wavenumber lowers $G$ by $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol.
#
# The free energy of one mode is $G = U - TS$. `thermo.oscillator_energy(nu, T)`
# returns $U$ including the zero-point energy, `thermo.oscillator_entropy(nu, T)`
# returns $S$, both per molecule in SI units. Compute $G$ at 40 and at 20 cm⁻¹.
# The lines for $U$ and $S$ at 40 cm⁻¹ are written out.

# %%
# HINT: $G = U - TS$. `U_40` is in kJ/mol, `S_40` in J/(mol K): divide `T * S_40` by 1000.
# HINT: The three lines for 20 cm⁻¹ follow the three lines for 40 cm⁻¹, with `20.0` instead of `40.0`.
U_40 = thermo.oscillator_energy(40.0, T) * N_A / 1000  # kJ/mol
S_40 = thermo.oscillator_entropy(40.0, T) * N_A  # J/(mol K)
G_40 = U_40 - T * S_40 / 1000  # BLANK
U_20 = thermo.oscillator_energy(20.0, T) * N_A / 1000  # BLANK
S_20 = thermo.oscillator_entropy(20.0, T) * N_A  # BLANK
G_20 = U_20 - T * S_20 / 1000  # BLANK
NkT_ln2 = N_A * K_B * T * np.log(2) / 1000  # kJ/mol

print(f"G(40 cm⁻¹) = {G_40:.2f} kJ/mol")
print(f"G(20 cm⁻¹) = {G_20:.2f} kJ/mol")
print(f"G(20 cm⁻¹) - G(40 cm⁻¹) = {G_20 - G_40:.2f} kJ/mol")
print(f"N k_B T ln 2 = {NkT_ln2:.2f} kJ/mol")

# %% [markdown]
# A soft mode whose wavenumber is uncertain by a factor of two (12 or 25 cm⁻¹ are
# both plausible outcomes of the same calculation) makes $G$ uncertain by 1.7 kJ/mol.
# Six such modes: 10 kJ/mol.
#
# ## Two repairs
#
# Soft modes are rarely harmonic vibrations. They are hindered rotations and
# large-amplitude motions whose true entropy stays finite.
#
# **Grimme (2012).** Read each mode also as a free rotor with the moment of inertia
# $I = h/(8\pi^2 c\tilde\nu)$, capped by an average molecular value. Interpolate the
# entropy between oscillator and rotor with
# $w = 1/\left(1 + (\tilde\nu_0/\tilde\nu)^4\right)$.
#
# **Truhlar (2011).** Evaluate the oscillator entropy at $\max(\tilde\nu, \tilde\nu_0)$.
#
# Both keep the harmonic energy and change only the entropy. Both contain a
# parameter, the wavenumber $\tilde\nu_0$, usually 100 cm⁻¹. The slider `cutoff`
# sets $\tilde\nu_0$, the slider `T_slider` the temperature. You do not need to
# understand the code of this cell: it only draws the sliders and the picture.

# %%
@interact(cutoff=(20.0, 300.0, 10.0), T_slider=(100.0, 600.0, 25.0))
def models(cutoff=100.0, T_slider=300.0):
    ax = viz.entropy_models(T=T_slider, cutoff=cutoff)
    ax.set_ylim(0, 45)

# %% [markdown]
# **Questions.**
#
# 1. Where do the models agree, and where does the choice matter?
# 2. Which model gives the lower entropy below $\tilde\nu_0$? What does that imply for a computed association free energy?
# 3. What happens to the difference between the models when you lower $\tilde\nu_0$ to 50 cm⁻¹ (the default of the program xtb)?

# %% [markdown] answer
# 1. Above about $2\tilde\nu_0$ all models coincide; below, they differ by several
#    J/(mol K) per mode.
# 2. Truhlar's raising: it keeps the entropy of every soft mode at the value of
#    $\tilde\nu_0$. Complexes with many soft modes therefore come out least stable
#    with this model.
# 3. Fewer modes are affected and the corrections shrink. The parameter is part of
#    the result and has to be reported.

# %% [markdown]
# ## Association creates soft modes
#
# Two nonlinear molecules have $2\times 6$ translations and rotations; their complex
# has 6. The six lost motions become **six new vibrations** of the molecules against
# each other. How soft they are depends on the binding.
#
# ### A stiff complex: the formic acid dimer
#
# `tl.dock(a, b)` searches for a low-energy arrangement of two molecules: it
# optimises a few dozen random relative placements and returns the best. The complex
# is then optimised and its frequencies computed as usual.

# %%
acid = tl.Molecule.from_smiles("OC=O", name="formic acid")
acid_result = tl.optfreq(acid)
acid_pair = tl.dock(acid_result, acid_result)
acid_dimer_result = tl.optfreq(acid_pair)
print(acid_dimer_result, " point group:", acid_dimer_result.molecule.point_group())
viz.view(acid_dimer_result)

# %%
print("six lowest modes of the dimer / cm⁻¹:", np.round(acid_dimer_result.frequencies[:6]))
print("lowest modes of the monomer / cm⁻¹:  ", np.round(acid_result.frequencies[:3]))

# %% [markdown]
# The function `association` sets up the reaction $2\,\mathrm{M} \rightarrow \mathrm{D}$.
# The values after `=` in its first line are defaults: `association(acid_result,
# acid_dimer_result)` uses the harmonic model, `association(acid_result,
# acid_dimer_result, vib="grimme")` uses Grimme's.
#
# The table is built with `pd.DataFrame` from a dictionary: each key is a column
# title, each list holds the values of that column, and `index` names the rows.
# `acid_models.round(1)` shows it with one decimal.

# %%
def association(monomer, dimer, vib="harmonic", cutoff=100.0, T=T):
    """Reaction 2 M -> D; vib, cutoff and T are passed on to tl.thermochemistry."""
    monomer_thermo = tl.thermochemistry(monomer, vib=vib, cutoff=cutoff, T=T)
    dimer_thermo = tl.thermochemistry(dimer, vib=vib, cutoff=cutoff, T=T)
    return tl.Reaction("2 M -> D", {"M": monomer_thermo, "D": dimer_thermo})


acid_harmonic = association(acid_result, acid_dimer_result)
acid_grimme = association(acid_result, acid_dimer_result, vib="grimme")
acid_truhlar = association(acid_result, acid_dimer_result, vib="truhlar")

acid_models = pd.DataFrame(
    {
        "harmonic": [acid_harmonic.dH, acid_harmonic.dS, acid_harmonic.dG],
        "grimme": [acid_grimme.dH, acid_grimme.dS, acid_grimme.dG],
        "truhlar": [acid_truhlar.dH, acid_truhlar.dS, acid_truhlar.dG],
    },
    index=["ΔH / kJ/mol", "ΔS / J/(mol K)", "ΔG / kJ/mol"],
)
acid_models.round(1)

# %% [markdown]
# Measured for the dimerisation in the gas phase: $\Delta H \approx -60$ kJ/mol and
# $\Delta S \approx -150$ J/(mol K). Two hydrogen bonds make the new modes stiff,
# and the three models agree within 1 kJ/mol. The warning above names the one mode
# of the dimer below 100 cm⁻¹, which the harmonic model treats as an oscillator.
#
# **Question.** $\Delta S$ is large and negative although six new vibrations appear.
# Which motions lose entropy? The table of the reaction shows it.

# %%
acid_harmonic.table(digits=1)

# %% [markdown] answer
# Translation and rotation: the complex has the translation and rotation of one
# molecule instead of two, which changes $S$ by about $-150$ and $-70$ J/(mol K).
# The six new vibrations give back only about 55 J/(mol K).

# %% [markdown]
# ### A soft complex: the benzene dimer
#
# No hydrogen bonds, only dispersion. Repeat the analysis.

# %%
benzene = tl.Molecule.from_smiles("c1ccccc1", name="benzene")
benzene_result = tl.optfreq(benzene)
benzene_pair = tl.dock(benzene_result, benzene_result)
benzene_dimer_result = tl.optfreq(benzene_pair)
print("six lowest modes / cm⁻¹:", np.round(benzene_dimer_result.frequencies[:6]))
viz.view(benzene_dimer_result)

# %% [markdown]
# ### Exercise · The benzene dimer
#
# Compute the association of benzene with the three models, as for formic acid.
# The harmonic line is written out.

# %%
# HINT: Follow the cell for formic acid: the same function `association`, with `benzene_result` and `benzene_dimer_result`.
# HINT: The model is chosen with `vib="grimme"` or `vib="truhlar"`.
benzene_harmonic = association(benzene_result, benzene_dimer_result)
benzene_grimme = association(benzene_result, benzene_dimer_result, vib="grimme")  # BLANK
benzene_truhlar = association(benzene_result, benzene_dimer_result, vib="truhlar")  # BLANK

benzene_models = pd.DataFrame(
    {
        "harmonic": [benzene_harmonic.dH, benzene_harmonic.dS, benzene_harmonic.dG],
        "grimme": [benzene_grimme.dH, benzene_grimme.dS, benzene_grimme.dG],
        "truhlar": [benzene_truhlar.dH, benzene_truhlar.dS, benzene_truhlar.dG],
    },
    index=["ΔH / kJ/mol", "ΔS / J/(mol K)", "ΔG / kJ/mol"],
)
benzene_models.round(1)

# %% [markdown]
# The enthalpy is the same in all three columns; the free energy differs by more
# than 10 kJ/mol, two factors of 10 in $K$. Look at the modes one by one:
# `.mode_table()` returns one row per mode, and `.head(8)` shows the first eight rows.

# %%
benzene_dimer_grimme = tl.thermochemistry(benzene_dimer_result, vib="grimme")
benzene_dimer_modes = benzene_dimer_grimme.mode_table()
benzene_dimer_modes.head(8)

# %% [markdown]
# The same modes on the curves of the models (`nu_dimer[nu_dimer > 0]` keeps the
# wavenumbers greater than zero):

# %%
nu_dimer = benzene_dimer_result.frequencies
ax = viz.entropy_models(marks=nu_dimer[nu_dimer > 0])
ax.set_title("modes of the benzene dimer on the harmonic curve");

# %% [markdown]
# ### A structure that is not a minimum
#
# The cells for the benzene dimer gave warnings. Here they are again (the semicolon
# at the end suppresses the display of the result):

# %%
tl.thermochemistry(benzene_dimer_result);

# %% [markdown]
# A mode with imaginary wavenumber (listed as a negative number) means negative
# curvature: along this direction the energy goes down, the structure is a saddle
# point, and the mode has no partition function. ThermoLab leaves it out and tells
# you; some programs leave it out silently, others treat it as a real mode.
#
# Tiny imaginary wavenumbers (a few cm⁻¹) on a flat surface are usually
# numerical noise of the optimisation. A large one is a genuine saddle point.
#
# Planar ammonia is a saddle point. The next cell builds it from coordinates in Å
# (nitrogen at the origin, the hydrogen atoms 1 Å away, 120° apart) and computes
# its frequencies.

# %%
planar_nh3 = tl.Molecule(
    ("N", "H", "H", "H"),
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.5, 0.866, 0.0], [-0.5, -0.866, 0.0]],
    name="planar NH3",
)
nh3_saddle = tl.optfreq(planar_nh3)
print("point group:", nh3_saddle.molecule.point_group())
print("wavenumbers / cm⁻¹:", np.round(nh3_saddle.frequencies))
viz.view(nh3_saddle, mode=0)

# %% [markdown]
# ### Exercise · From the saddle point to the minimum
#
# The imaginary mode shows the way downhill. `nh3_saddle.modes[0]` holds the
# displacement of every atom along it (square brackets: `.modes` is an array); the
# first two lines of the next cell move the atoms by 0.3 times this displacement.
# Optimise the displaced structure and compute its frequencies with `tl.optfreq`, so
# that the cell can check that it is a minimum. Then compute the height of the
# inversion barrier of ammonia in this model: the electronic energy of the saddle
# point minus that of the minimum (`.energy`, in Hartree; multiply the difference by
# `HARTREE_KJ_PER_MOL` for kJ/mol). You should get about 26 kJ/mol (measured: 24 kJ/mol).

# %%
displaced_coords = nh3_saddle.molecule.coords + 0.3 * nh3_saddle.modes[0]  # Å
nh3_displaced = tl.Molecule(("N", "H", "H", "H"), displaced_coords, name="NH3")

# HINT: Optimisation and frequencies: `tl.optfreq`, as for every molecule so far. The barrier is the energy of the saddle point minus that of the minimum.
# HINT: The energies (`.energy`) are in Hartree; `HARTREE_KJ_PER_MOL` converts the difference to kJ/mol.
nh3_minimum = tl.optfreq(nh3_displaced)  # BLANK
barrier_nh3 = (nh3_saddle.energy - nh3_minimum.energy) * HARTREE_KJ_PER_MOL  # BLANK

print("point group:", nh3_minimum.molecule.point_group())
print("wavenumbers / cm⁻¹:", np.round(nh3_minimum.frequencies))
print(f"inversion barrier = {barrier_nh3:.1f} kJ/mol")

# %% [markdown]
# ## How robust is the answer?
#
# Two experiments on the benzene dimer.
#
# **(a) The parameter.** Vary $\tilde\nu_0$ and watch $\Delta G$. You do not need to
# understand the code of this cell: it only draws the slider and prints the numbers.

# %%
@interact(cutoff=(25.0, 200.0, 25.0))
def cutoff_dependence(cutoff=100.0):
    for model in ["harmonic", "grimme", "truhlar"]:
        reaction = association(benzene_result, benzene_dimer_result, vib=model, cutoff=cutoff)
        print(f"{model}: ΔG = {reaction.dG:.2f} kJ/mol")

# %% [markdown]
# The harmonic value does not depend on $\tilde\nu_0$. Between 25 and 200 cm⁻¹ the
# value of Grimme's model changes by about 5 kJ/mol, that of Truhlar's by about
# 18 kJ/mol: the parameter is as much part of the result as the model.

# %% [markdown]
# **(b) The wavenumbers themselves.** Soft modes are numerically delicate. Suppose
# every mode below 100 cm⁻¹ is uncertain by ±30 %.
#
# ### Exercise · Scaled soft modes
#
# The function `scaled_association(factor, vib)` returns $\Delta G$ of the
# dimerisation with all real modes of the dimer below 100 cm⁻¹ multiplied by
# `factor`. Its first three lines prepare the wavenumbers `nu`: `soft` is `True`
# for each real mode below 100 cm⁻¹, and `nu[soft]` are these modes.
# `tl.thermochemistry(result, frequencies=nu)` uses the wavenumbers `nu` instead
# of those of `result`. Write the two lines for the thermochemistry of dimer and
# monomer, both with the model `vib=vib`; the cell then computes $\Delta G$ for the
# factors 0.7, 1.0 and 1.3.

# %%
# HINT: The dimer gets the scaled wavenumbers `nu`; the monomer stays as it is. Both use the model `vib`.
# HINT: Dimer: `tl.thermochemistry(benzene_dimer_result, ...)` with `frequencies=nu` and `vib=vib`. Monomer: as in `association`, with `benzene_result`.
def scaled_association(factor, vib):
    """ΔG (kJ/mol) of the benzene dimerisation with the dimer's modes below 100 cm⁻¹ multiplied by factor."""
    nu = benzene_dimer_result.frequencies.copy()  # a copy: the stored result stays unchanged
    soft = (nu > 0) & (nu < 100)
    nu[soft] = factor * nu[soft]
    dimer_thermo = tl.thermochemistry(benzene_dimer_result, frequencies=nu, vib=vib)  # BLANK
    monomer_thermo = tl.thermochemistry(benzene_result, vib=vib)  # BLANK
    scaled = tl.Reaction("2 M -> D", {"M": monomer_thermo, "D": dimer_thermo})
    return scaled.dG


scaled_models = pd.DataFrame(
    {
        "harmonic": [scaled_association(0.7, "harmonic"), scaled_association(1.0, "harmonic"), scaled_association(1.3, "harmonic")],
        "grimme": [scaled_association(0.7, "grimme"), scaled_association(1.0, "grimme"), scaled_association(1.3, "grimme")],
        "truhlar": [scaled_association(0.7, "truhlar"), scaled_association(1.0, "truhlar"), scaled_association(1.3, "truhlar")],
    },
    index=["× 0.7", "× 1.0", "× 1.3"],
)
scaled_models.round(2)

# %% [markdown]
# The quasi-RRHO models do two things: they shift the result, and they make it
# **less sensitive** to the soft wavenumbers. The second effect is their main merit.
#
# Add the effect of the harmonic model and of the choice of the repair to the error
# budget, each as "X instead of Y" with the change of $\Delta G$ caused by X.

# %%
tl.budget.add(
    "soft modes: harmonic instead of quasi-RRHO (Grimme)", benzene_harmonic.dG - benzene_grimme.dG,
    "benzene dimer", "intermolecular modes below 100 1/cm",
    part=3,
)
tl.budget.add(
    "soft modes: Truhlar instead of Grimme", benzene_truhlar.dG - benzene_grimme.dG,
    "benzene dimer", "both with 100 1/cm",
    part=3,
)
tl.budget.table()

# %% [markdown]
# ## The example of the lecture: a guest in its host
#
# In the lecture, bromobenzene slipped into the ring-shaped, fourfold charged host
# CBPQT⁴⁺ in water. The numbers there, in kJ/mol: binding energy −92, solvation +11,
# thermal contribution +59, sum −23; measured −21. The thermal part split into
# translation +44, rotation +27 and vibration −12.
#
# Host, guest and complex (84 atoms) are part of the reference data, computed with
# GFN2-xTB in a continuum model of water (`level=` and `solvent=` select them). They
# take ten minutes of computing, so they are loaded instead of recomputed. In the
# next cell, `len` counts the modes and `np.sum(nu < 100)` counts those below 100 cm⁻¹.

# %%
host_result = tl.reference.load("CBPQT", level="gfn2-xtb", solvent="water")
guest_result = tl.reference.load("bromobenzene", level="gfn2-xtb", solvent="water")
complex_result = tl.reference.load("bromobenzene@CBPQT", level="gfn2-xtb", solvent="water")

binding = (complex_result.energy - host_result.energy - guest_result.energy) * HARTREE_KJ_PER_MOL
print(f"binding energy (with solvation): {binding:.1f} kJ/mol")

nu_host = host_result.frequencies
nu_guest = guest_result.frequencies
nu_complex = complex_result.frequencies
print(f"host:    {len(nu_host)} modes, {np.sum(nu_host < 100)} below 100 cm⁻¹, lowest {nu_host[0]:.0f} cm⁻¹")
print(f"guest:   {len(nu_guest)} modes, {np.sum(nu_guest < 100)} below 100 cm⁻¹, lowest {nu_guest[0]:.0f} cm⁻¹")
print(f"complex: {len(nu_complex)} modes, {np.sum(nu_complex < 100)} below 100 cm⁻¹, lowest {nu_complex[0]:.0f} cm⁻¹")
viz.view(complex_result)

# %% [markdown]
# ### Exercise · Host and guest
#
# Compute the thermal contribution to the binding free energy,
# $\Delta G - \Delta E$, with the three vibrational models. The function
# `host_guest(vib)` sets up the reaction host + guest → complex; complete it
# following `association`. `.dE` of a reaction is the difference of the electronic
# energies, here the binding energy above. The harmonic lines are written out.

# %%
# HINT: In `host_guest`, guest and complex follow the line for the host, with `guest_result` and `complex_result`.
# HINT: The thermal contributions follow `thermal_harmonic`, with `hg_grimme` and `hg_truhlar`.
def host_guest(vib):
    """Reaction host + guest -> complex with the vibrational model vib."""
    host_thermo = tl.thermochemistry(host_result, vib=vib)
    guest_thermo = tl.thermochemistry(guest_result, vib=vib)  # BLANK
    complex_thermo = tl.thermochemistry(complex_result, vib=vib)  # BLANK
    return tl.Reaction("H + G -> C", {"H": host_thermo, "G": guest_thermo, "C": complex_thermo})


hg_harmonic = host_guest("harmonic")
hg_grimme = host_guest("grimme")
hg_truhlar = host_guest("truhlar")

thermal_harmonic = hg_harmonic.dG - hg_harmonic.dE
thermal_grimme = hg_grimme.dG - hg_grimme.dE  # BLANK
thermal_truhlar = hg_truhlar.dG - hg_truhlar.dE  # BLANK

print(f"harmonic: thermal contribution {thermal_harmonic:.1f} kJ/mol, ΔG = {hg_harmonic.dG:.1f} kJ/mol")
print(f"grimme:   thermal contribution {thermal_grimme:.1f} kJ/mol, ΔG = {hg_grimme.dG:.1f} kJ/mol")
print(f"truhlar:  thermal contribution {thermal_truhlar:.1f} kJ/mol, ΔG = {hg_truhlar.dG:.1f} kJ/mol")

# %% [markdown]
# The split into the kinds of motion, with Grimme's model: the table of the
# reaction is complex minus host minus guest.

# %%
hg_grimme.table()

# %% [markdown]
# **Questions.**
#
# 1. Compare the column $G$ with the numbers of the lecture. Which of the three thermal terms are reliable, and which one depends on the model?
# 2. How large is the spread between the three models on the scale of 5.7 kJ/mol? The harmonic model gives the most favourable binding: why?
# 3. The binding energy including solvation is about 20 kJ/mol weaker than in the lecture ($-92 + 11 = -81$ kJ/mol). Which parts of the calculation are responsible?

# %% [markdown] answer
# 1. Translation (+47) and rotation (+28) reproduce the lecture (+44, +27): they
#    follow from masses and geometry alone. The vibrational term (−14 with Grimme's
#    model, −12 in the lecture) comes from the new soft modes of the guest in the
#    host and changes with the model.
# 2. The thermal contribution is 48, 58 and 63 kJ/mol: a spread of 15 kJ/mol, almost
#    three factors of 10 in $K$. The harmonic model assigns the soft modes (down to
#    7 cm⁻¹) a very large entropy, which favours the complex.
# 3. The electronic energy and the solvation model (Parts 2 and 6): GFN2-xTB with a
#    simple continuum model instead of a density functional with a better solvation model.

# %%
tl.budget.add(
    "soft modes of a host-guest complex: harmonic instead of quasi-RRHO (Grimme)", thermal_harmonic - thermal_grimme,
    "bromobenzene in CBPQT(4+)", "18 modes below 100 1/cm",
    part=3,
)
tl.budget.table()

# %% [markdown]
# ## Exercise · Your own complex (optional)
#
# Choose a molecule, dock two copies of it, and determine the association free
# energy with all three models. Suggestions: water (`O`), methanol (`CO`), ammonia
# (`N`), acetic acid (`CC(=O)O`). Change the first line for another molecule and
# `my_T` for another temperature; pass `T=my_T` to each call of `association`, so
# that the reactions are evaluated at this temperature.
#
# - How many modes of the dimer lie below 100 cm⁻¹?
# - How large is the spread between the models compared with 5.7 kJ/mol?
# - Is the complex stable at 1 bar and 298 K according to your calculation? At which temperature does $\Delta G$ change sign?

# %%
my_smiles = "O"  # water
my_T = 298.15  # K

my_molecule = tl.Molecule.from_smiles(my_smiles)
# HINT: Follow the cell for benzene: `tl.optfreq`, then `tl.dock` with the result twice, then `tl.optfreq` of the pair.
# HINT: The three reactions follow the exercise on the benzene dimer, each with `T=my_T` as a further option.
my_result = tl.optfreq(my_molecule)  # BLANK
my_pair = tl.dock(my_result, my_result)  # BLANK
my_dimer_result = tl.optfreq(my_pair)  # BLANK
my_harmonic = association(my_result, my_dimer_result, T=my_T)  # BLANK
my_grimme = association(my_result, my_dimer_result, vib="grimme", T=my_T)  # BLANK
my_truhlar = association(my_result, my_dimer_result, vib="truhlar", T=my_T)  # BLANK

print("six lowest modes of the dimer / cm⁻¹:", np.round(my_dimer_result.frequencies[:6]))
print(f"T = {my_T:.0f} K")
print(f"harmonic: ΔG = {my_harmonic.dG:.1f} kJ/mol")
print(f"grimme:   ΔG = {my_grimme.dG:.1f} kJ/mol")
print(f"truhlar:  ΔG = {my_truhlar.dG:.1f} kJ/mol")
viz.view(my_dimer_result)

# %% [markdown] answer
# The answers depend on the molecule; for water, the default: the lowest mode of the
# dimer lies at about 120 cm⁻¹, none below 100 cm⁻¹, and the three models agree
# within 0.2 kJ/mol. $\Delta G \approx +12$ kJ/mol, so the dimer is not stable at
# 1 bar and 298 K; with $\Delta H \approx -14$ kJ/mol and
# $\Delta S \approx -88$ J/(mol K), $\Delta G$ changes sign near 165 K.

# %% [markdown]
# ## The free energy printed by the program (optional)
#
# Programs print a free energy of their own: one model, with defaults chosen by the
# program. xtb is an example. Every `tl.optfreq` result carries further output of
# the program in the dictionary `extra`; under the key `"program_thermo"` it holds
# xtb's own thermochemistry, again a dictionary.

# %%
toluene = tl.Molecule.from_smiles("Cc1ccccc1", name="toluene")
toluene_result = tl.optfreq(toluene)
print("lowest modes / cm⁻¹:", np.round(toluene_result.frequencies[:3], 1))
toluene_program = toluene_result.extra["program_thermo"]
toluene_program

# %% [markdown]
# ### Exercise · Reproduce the program's value
#
# Reproduce xtb's $G - N\varepsilon_\text{el}$ for toluene from the wavenumbers
# (`.G_thermal` of a thermochemistry). The dictionary above names the pressure and
# the model. Compute it once with the program's $\tilde\nu_0$ and once with
# $\tilde\nu_0 = 100$ cm⁻¹. The harmonic value at 1 bar and the program's value are
# written out.

# %%
xtb_G_thermal = toluene_program["G - E / Eh"] * HARTREE_KJ_PER_MOL  # kJ/mol
toluene_harmonic = tl.thermochemistry(toluene_result)  # harmonic, 1 bar

# HINT: `tl.thermochemistry` accepts `p=` (in Pa), `vib=` and `cutoff=` ($\nu_0$ in cm⁻¹). Take the values from the dictionary.
# HINT: The pressure is `101325.0` Pa, the model `vib="grimme"` with `cutoff=50.0`. The second line differs only in the cutoff.
toluene_xtb_model = tl.thermochemistry(toluene_result, p=101325.0, vib="grimme", cutoff=50.0)  # BLANK
toluene_cutoff100 = tl.thermochemistry(toluene_result, p=101325.0, vib="grimme", cutoff=100.0)  # BLANK

print(f"harmonic, 1 bar:          G - Nε_el = {toluene_harmonic.G_thermal:.2f} kJ/mol")
print(f"Grimme, 50 cm⁻¹, 1 atm:   G - Nε_el = {toluene_xtb_model.G_thermal:.2f} kJ/mol")
print(f"Grimme, 100 cm⁻¹, 1 atm:  G - Nε_el = {toluene_cutoff100.G_thermal:.2f} kJ/mol")
print(f"xtb:                      G - Nε_el = {xtb_G_thermal:.2f} kJ/mol")

# %% [markdown]
# **Questions.** How far is the program's value from the harmonic one at 1 bar? Why
# does $\tilde\nu_0$ hardly matter for toluene?

# %% [markdown] answer
# xtb reports at 1 atm and applies Grimme's interpolation with
# $\tilde\nu_0 = 50$ cm⁻¹ without being asked: about 3 kJ/mol away from the harmonic
# value, because of one methyl torsion at 13 cm⁻¹. This torsion lies far below both
# 50 and 100 cm⁻¹, so its weight $w$ is close to zero for either value. The
# remaining 0.03 kJ/mol come from the moment of inertia that caps the rotor. Other
# programs use other models or parameters by default; their output or documentation
# says which. A free energy copied from one output and compared with one from
# another program mixes two models.

# %% [markdown]
# ## What to take away
#
# - The vibrational entropy lives in the soft modes; the harmonic value diverges as $\tilde\nu \to 0$.
# - Association turns six translations and rotations into six vibrations. Their softness decides whether the harmonic model is good (hydrogen-bonded dimer) or off by 10 kJ/mol (dispersion-bound dimer).
# - Quasi-RRHO models cap the entropy of soft modes and make $G$ robust against their wavenumbers. Model and $\tilde\nu_0$ belong to the reported result.
# - Imaginary modes signal a saddle point. Check for them before trusting any number.
# - The free energy a program prints is one model with its own defaults. Recompute it from the wavenumbers under assumptions you state.
#
# **To discuss.** The quasi-RRHO models replace a soft vibration by "something like
# a rotor" without asking what the motion is. For which soft modes could you do
# better by modelling the motion explicitly? Part 4 does this for a methyl group.

# %% [markdown]
# ## Going further (open)
#
# - **Build your own repair.** Write a function that returns the entropy of a mode in a model of your design (another switching function, a different cap for the moment of inertia, a cutoff that depends on temperature) and apply it to the benzene dimer with `thermo.oscillator_entropy`, `thermo.free_rotor_entropy` and the wavenumbers in `benzene_dimer_result.frequencies`. What would you have to know to decide which model is right?
# - **Where does the dimer exist?** Find the temperature at which $\Delta G$ of the benzene dimer changes sign at 1 bar, and at $10^{-3}$ bar. Under which conditions can such complexes be observed at all?
# - **A larger complex.** Dock a pair such as benzene and hexafluorobenzene (`Fc1c(F)c(F)c(F)c(F)c1F`), or the base pair adenine–thymine (`Nc1ncnc2[nH]cnc12`, `Cc1c[nH]c(=O)[nH]c1=O`); set up the reaction A + B → C as in `host_guest`. How many soft modes appear, how large is the spread between the models, and does `dock` find the arrangement you expect? Increase `number=` and see whether the result changes.
# - **Dimers of acids.** Compare formic, acetic (`CC(=O)O`) and benzoic acid (`OC(=O)c1ccccc1`) dimers. The binding energies are similar; are the free energies?

# %% [markdown] answer: Notes on these questions
# Deciding between the models needs the true level structure of the soft motions,
# that is the anharmonic potential along them (Part 4 does this for one rotor) or
# sampling by molecular dynamics. The benzene dimer is bound in $\Delta G$ only at
# low temperature and is observed in cold molecular beams. For larger partners the
# docking search is a sample: several runs with larger `number` are needed before a
# "lowest" structure can be trusted.
