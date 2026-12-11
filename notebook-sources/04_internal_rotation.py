# %% [markdown]
# # Part 4 · Internal rotation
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

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import rotor, thermo, viz
from thermolab.constants import N_A, R

T0 = 298.15

# %% [markdown]
# ## 1 · Ethane: the motion
#
# The softest mode of ethane is the torsion about the C–C bond.

# %%
ethane = tl.optfreq(tl.Molecule.from_smiles("CC", name="ethane"))
print("lowest modes / cm⁻¹:", np.round(ethane.frequencies[:4]))
viz.view(ethane, mode=0)

# %% [markdown]
# `rotor.torsion_mode` identifies the normal mode that belongs to the rotation
# about a given bond (atoms are numbered from 0; the two carbon atoms are 0 and 1).

# %%
index, overlap = rotor.torsion_mode(ethane, 0, 1)
I_r = rotor.reduced_inertia(ethane.molecule, 0, 1)
print(f"torsion = mode {index} at {ethane.frequencies[index]:.0f} cm⁻¹ (overlap {overlap:.2f})")
print(f"I_r = {I_r:.2e} kg m²,  Θ_r = {thermo.rotor_temperature(I_r):.1f} K")

# %% [markdown]
# For two identical methyl groups turning against each other,
# $I_r = I_\mathrm{CH_3}/2$: each group contributes its moment of inertia about the
# bond axis, combined like a reduced mass.
#
# ## 2 · The potential
#
# A relaxed scan turns one H–C–C–H dihedral angle step by step and optimises
# everything else. One period of 120° is enough.

# %%
symbols = ethane.molecule.symbols
print(list(enumerate(symbols)))
print("bonds:", rotor.bonds(ethane.molecule))

# %%
angles, energies, structures = tl.scan(ethane, (2, 0, 1, 5), steps=25, span=120)
V0 = viz.fit_barrier(angles, energies, fold=3)
viz.torsion(angles, energies, barrier=V0, fold=3)
print(f"V0 = {V0:.1f} kJ/mol  (measured 12.0 kJ/mol);  k_B T = {R * T0 / 1e3:.1f} kJ/mol")

# %%
viz.view_frames(structures)

# %% [markdown]
# **Question.** The barrier is about $4.5\,k_\mathrm{B}T$ at room temperature. Is the
# torsion of ethane closer to a vibration or to a rotation? Does the harmonic
# wavenumber fit the curvature of this potential? For
# $V = V_0(1-\cos n\varphi)/2$ the curvature at the minimum is $n^2V_0/2$.

# %%
nu_from_scan = thermo.torsion_wavenumber(V0 * 1e3 / N_A, I_r, fold=3)
print(f"from the scan: {nu_from_scan:.0f} cm⁻¹,  from the Hessian: {ethane.frequencies[index]:.0f} cm⁻¹")

# %% [markdown]
# ## 3 · Energy levels and partition function
#
# The levels follow from diagonalising $\hat H$ in the basis $e^{im\varphi}$. Deep in
# the wells they are evenly spaced like those of an oscillator (three wells: each
# level threefold); above the barrier they approach the free-rotor pattern $\propto m^2$.

# %%
@interact(barrier=(0.0, 30.0, 0.5))
def levels(barrier=12.0):
    viz.rotor_levels(barrier, I_r, fold=3)
    plt.ylim(0, 40)
    plt.title(f"V0 = {barrier:.1f} kJ/mol; dashed: k_B T")

# %% [markdown]
# The partition function is the direct sum over the levels, divided by the
# symmetry number $\sigma_r = 3$ of the rotor (three indistinguishable orientations
# of the methyl group):
#
# $$q_\text{hr} = \frac{1}{\sigma_r}\sum_j e^{-E_j/k_\mathrm{B}T}.$$
#
# Three models for the same mode:

# %%
def three_models(barrier, inertia, fold, T=T0):
    """Entropy (J/(mol K)) of oscillator, hindered rotor and free rotor for one torsion."""
    nu = thermo.torsion_wavenumber(max(barrier, 1e-6) * 1e3 / N_A, inertia, fold)
    return {
        "harmonic oscillator": thermo.oscillator_entropy(nu, T) * N_A,
        "hindered rotor": thermo.hindered_rotor(barrier * 1e3 / N_A, inertia, T, fold=fold).S * N_A,
        "free rotor": thermo.free_rotor(inertia, T, sigma=fold).S * N_A,
    }


three_models(V0, I_r, 3)

# %% [markdown]
# **Exercise.** Plot the three entropies against the barrier height from 0.05 to
# 40 kJ/mol (logarithmic axis). Mark ethane. Where does each limit hold?

# %%
barriers = np.geomspace(0.05, 40, 60)
# BEGIN SOLUTION
# HINT: Call three_models(b, I_r, 3) for every barrier in `barriers` and collect the dicts in a pandas DataFrame; .plot(logx=True) draws all three curves.
curves = pd.DataFrame([three_models(b, I_r, 3) for b in barriers], index=barriers)
ax = curves.plot(logx=True, figsize=(5.8, 3.8), style=["-", "-", "--"], color=["#228833", "#EE6677", "#AA3377"])
ax.axvline(V0, color="0.5", lw=0.8)
ax.axvline(R * T0 / 1e3, color="0.5", lw=0.8, ls=":")
ax.set_ylim(0, 30)
ax.set_xlabel("$V_0$ / kJ mol$^{-1}$")
ax.set_ylabel("S / J mol$^{-1}$ K$^{-1}$");
# END SOLUTION

# %% [markdown] solution
# For $V_0 \ll k_\mathrm{B}T$ the hindered rotor is a free rotor; the oscillator
# entropy diverges there. For $V_0 \gg k_\mathrm{B}T$ the hindered rotor follows the
# oscillator with a small positive offset: the wells are softer than parabolas, so
# the levels lie closer together. Ethane sits in between, nearer to the oscillator.

# %% [markdown]
# ## 4 · Put the rotor into the thermochemistry
#
# `replace={index: contribution}` takes one mode out of the harmonic sum and puts
# another model in its place.

# %%
hindered = thermo.hindered_rotor(V0 * 1e3 / N_A, I_r, T0, fold=3)
harmonic = tl.thermochemistry(ethane)
improved = tl.thermochemistry(ethane, replace={index: hindered})

improved.table().round(2)

# %%
print(f"ΔS = {improved.S - harmonic.S:+.2f} J/(mol K),  ΔG = {improved.G - harmonic.G:+.2f} kJ/mol")
print(f"S = {improved.S:.1f} J/(mol K)  (harmonic {harmonic.S:.1f}, measured 229.2)")

# %% [markdown]
# ## 5 · Three methyl groups, three regimes
#
# | molecule | measured barrier / kJ mol⁻¹ | periodicity |
# |---|---|---|
# | ethane | 12.0 | 3 |
# | methanol | 4.5 | 3 |
# | toluene | 0.06 | 6 |
#
# In toluene the threefold methyl group meets the twofold ring: the potential
# repeats every 60° and nearly vanishes.
#
# **Exercise.** Complete the function below so that it performs the whole analysis
# for a methyl group attached through the bond `i`–`j` (`j` is the methyl carbon),
# then run it for the three molecules.

# %%
def analyse(smiles, name, i, j, dihedral, fold):
    """Scan a methyl torsion and compare the three models. Returns a dict of results."""
    result = tl.optfreq(tl.Molecule.from_smiles(smiles, name=name))
    index, overlap = rotor.torsion_mode(result, i, j)
    inertia = rotor.reduced_inertia(result.molecule, i, j)
    angles, energies, _ = tl.scan(result, dihedral, steps=13, span=360 / fold)
    # BEGIN SOLUTION
    # HINT: Barrier: energies.max(). Rotor: thermo.hindered_rotor(barrier * 1e3 / N_A, inertia, T0, fold=fold). Then tl.thermochemistry(result) and tl.thermochemistry(result, replace={index: rotor}). Return a dict with the keys used in the table below.
    barrier = energies.max()
    rotor_part = thermo.hindered_rotor(barrier * 1e3 / N_A, inertia, T0, fold=fold)
    harmonic = tl.thermochemistry(result)
    improved = tl.thermochemistry(result, replace={index: rotor_part})
    return {
        "molecule": name,
        "ν / cm⁻¹": result.frequencies[index],
        "Θ_r / K": thermo.rotor_temperature(inertia),
        "V0 / kJ/mol": barrier,
        "S harmonic": thermo.oscillator_entropy(result.frequencies[index], T0) * N_A,
        "S hindered": rotor_part.S * N_A,
        "S free": thermo.free_rotor(inertia, T0, sigma=fold).S * N_A,
        "ΔG / kJ/mol": improved.G - harmonic.G,
    }
    # END SOLUTION


import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # toluene's torsion is far below 100 1/cm
    comparison = pd.DataFrame(
        [
            analyse("CC", "ethane", 0, 1, (2, 0, 1, 5), 3),
            analyse("CO", "methanol", 1, 0, (5, 1, 0, 2), 3),
            analyse("Cc1ccccc1", "toluene", 1, 0, (2, 1, 0, 7), 6),
        ]
    ).set_index("molecule")
comparison.round(2)

# %% [markdown]
# (To find the atoms of a dihedral, list them with `enumerate(molecule.symbols)` and
# `rotor.bonds(molecule)`, or look at the structure with `viz.view`.)
#
# **Questions.**
#
# 1. For which molecule is the harmonic oscillator acceptable, for which is it wrong by almost a factor of ten in $K$?
# 2. Compare the hindered-rotor entropies with what Grimme's interpolation gives for the same modes (`thermo.grimme_entropy(nu, T0) * N_A`). How well does the generic repair do?
# 3. The calculated barriers differ from the measured ones. How sensitive is the entropy to the barrier? Use the curve from section 3.

# %%
# BEGIN SOLUTION
# HINT: thermo.grimme_entropy(wavenumbers, T0) * N_A, with the wavenumbers from the column 'ν / cm⁻¹' of `comparison`.
comparison["S grimme"] = thermo.grimme_entropy(comparison["ν / cm⁻¹"].to_numpy(), T0) * N_A
comparison[["ν / cm⁻¹", "S harmonic", "S grimme", "S hindered", "S free"]].round(1)
# END SOLUTION

# %% [markdown] solution
# **Answers.** (1) Ethane and methanol: errors of about 0.5 kJ/mol. Toluene: the
# harmonic mode at roughly 10–15 cm⁻¹ carries about 30 J/(mol K), the rotor about 9;
# the difference is more than 5 kJ/mol in $G$. (2) The interpolation removes about half of
# the error for toluene. It knows neither the true moment of inertia nor $\sigma_r$,
# so about 10 J/(mol K) remain; for ethane and methanol it changes nothing. (3) In the intermediate regime the entropy changes by
# roughly 1 J/(mol K) when the barrier changes by 30 %: the barrier need not be very
# accurate, the model has to be right.

# %%
tl.budget.add(
    "methyl torsion as harmonic oscillator", -comparison.loc["toluene", "ΔG / kJ/mol"], "toluene",
    "nearly free rotor; ethane and methanol: < 1 kJ/mol",
)
tl.budget.table().round(2)

# %% [markdown]
# ## 6 · Exercise: the methyl groups of 2-butene (optional)
#
# In Part 2 the entropy difference between (Z)- and (E)-2-butene rested on the
# methyl torsions. Scan one methyl group in each isomer and compare the barriers.
# (The measured barriers are about 3 kJ/mol for (Z) and 8 kJ/mol for (E).)
# Is the harmonic treatment equally good for both isomers, and what does that mean
# for $\Delta_\mathrm{r}S$?

# %%
# BEGIN SOLUTION
# HINT: For each isomer: optfreq, then rotor.torsion_mode(result, 1, 0), rotor.reduced_inertia(molecule, 1, 0), tl.scan(result, (H, 0, 1, 2), steps=13, span=120) with H a hydrogen bonded to carbon 0, and three_models(energies.max(), inertia, 3).
for name, smiles in (("Z", r"C/C=C\C"), ("E", "C/C=C/C")):
    result = tl.optfreq(tl.Molecule.from_smiles(smiles, name=f"({name})-2-butene"))
    m = result.molecule
    hydrogen = next(b for a, b in rotor.bonds(m) if a == 0 and m.symbols[b] == "H")
    index, overlap = rotor.torsion_mode(result, 1, 0)
    inertia = rotor.reduced_inertia(m, 1, 0)
    angles, energies, _ = tl.scan(result, (hydrogen, 0, 1, 2), steps=13, span=120)
    models = three_models(energies.max(), inertia, 3)
    print(f"({name}) V0 = {energies.max():.1f} kJ/mol, torsion at {result.frequencies[index]:.0f} cm⁻¹ "
          f"(overlap {overlap:.2f}): " + ", ".join(f"{k} {v:.1f}" for k, v in models.items()))
# END SOLUTION

# %% [markdown] solution
# The barrier of the (Z) isomer is clearly lower (the crowded methyl groups raise
# the energy of the minimum more than that of the top), so its torsions are further
# from the harmonic limit. The error of the harmonic model does not cancel between
# the isomers. Note also the overlap below 1: the two methyl torsions couple, and a
# one-dimensional rotor is itself a model.

# %% [markdown]
# ## What to take away
#
# - A torsion is described by three numbers: $I_r$, $V_0$ and $n$. Compare $V_0$ with $k_\mathrm{B}T$ to see which limit applies.
# - The hindered rotor interpolates physically between oscillator and free rotor; the generic quasi-RRHO repair imitates this without knowing the motion.
# - For barriers of several $k_\mathrm{B}T$ the harmonic oscillator is fine. For nearly free rotors it is wrong by several kJ/mol per rotor.
# - The explicit treatment needs a scan per rotor and assumes that the rotors are independent. With many coupled torsions, the better picture is an ensemble of conformers: Part 5.

# %% [markdown]
# ## Going further (open)
#
# - **A twofold rotor.** The OH group of phenol (`Oc1ccccc1`) turns in a twofold potential with a barrier of about 14 kJ/mol. Scan it, and compare oscillator, hindered rotor and free rotor. Which symmetry number does the rotor get, and why is it not the periodicity of the potential here?
# - **A potential that is not a single cosine.** For hydrogen peroxide (`OO`) or for the C–C–C–C torsion of butane the potential has several different minima. Generalise the level calculation: expand your scanned $V(\varphi)$ in a Fourier series and build the Hamiltonian matrix in the basis $e^{im\varphi}$ yourself (the function `thermo.rotor_levels` shows the pattern for one cosine term). Compare the resulting entropy with the single-cosine model.
# - **Two rotors at once.** Propane, dimethyl ether and acetone carry two methyl groups on one centre. Treat both as independent hindered rotors and replace both modes. How good is the overlap of each torsion mode with a pure single-rotor motion, and what does that tell you about the assumption of independence?
# - **Temperature.** Plot the entropy of the toluene methyl rotor in the three models from 50 to 1000 K. At which temperature would even ethane's torsion count as a free rotor?

# %% [markdown] solution
# **Notes.** Phenol: the two minima are equivalent by symmetry of the frame, the
# rotating OH group itself has no internal symmetry, so $\sigma_r = 1$ for the rotor
# (the overall symmetry number of the molecule takes care of equivalent frames);
# use `sigma=1` with `fold=2`. General potential: with
# $V(\varphi) = \sum_k c_k e^{ik\varphi}$ the matrix elements are
# $H_{mm'} = \frac{\hbar^2 m^2}{2I_r}\delta_{mm'} + c_{m-m'}$. Two rotors: the
# normal modes are the in-phase and out-of-phase combinations, so the overlap with
# a single-rotor motion is near 0.7; the one-dimensional models neglect the
# coupling.
