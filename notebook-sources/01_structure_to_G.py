# %% [markdown]
# # Part 1 · From structure to $G$
#
# **Goal.** Follow one molecule, water, through the complete chain
#
# $$\text{structure}\;\rightarrow\;\text{optimisation}\;\rightarrow\;\text{frequencies}\;\rightarrow\;\text{partition functions}\;\rightarrow\;G$$
#
# and see which number enters where. After this part you can
#
# - run the chain for any small molecule and read every line of the result,
# - reproduce each contribution to $S$ and $G$ from its formula,
# - say what temperature, pressure, symmetry number and atomic masses change.
#
# The model is the one from the lecture: an **ideal gas** of **rigid rotors** with
# **harmonic** vibrations in their **electronic ground state**,
#
# $$q = q_\text{trans}\,q_\text{rot}\,q_\text{vib}\,q_\text{el},\qquad G = N\varepsilon_\text{el} - N k_\mathrm{B} T \ln\frac{q}{N}.$$

# %%
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import AMU, H, K_B, N_A, R

# %% [markdown]
# ## 1 · A structure
#
# A SMILES string defines which atoms are bonded. `from_smiles` turns it into a
# rough three-dimensional guess: good enough to start from, not a result.

# %%
guess = tl.Molecule.from_smiles("O", name="water")
print(guess.to_xyz())
viz.view(guess)

# %% [markdown]
# ## 2 · Optimisation
#
# The electronic-structure method supplies the potential energy surface
# $\varepsilon_\text{el}(\text{nuclear positions})$. Optimisation moves the nuclei
# to its nearest minimum. Everything that follows refers to this minimum.

# %%
optimised = tl.optimize(guess)
print(optimised)
for label, m in (("guess", guess), ("optimised", optimised.molecule)):
    print(f"{label:10s} r(OH) = {m.distance(0, 1):.4f} Å, angle(HOH) = {m.angle(1, 0, 2):.2f}°")

# %% [markdown]
# Measured: $r(\mathrm{OH}) = 0.958$ Å and $104.5°$. The energy is the electronic
# energy $\varepsilon_\text{el}$ in Hartree ($1\,E_\mathrm{h} = 2625.5$ kJ/mol).
# Its absolute value depends on the method; only differences between structures
# treated with the same method mean something.

# %% [markdown]
# ## 3 · Frequencies
#
# The second derivatives of the energy at the minimum (the Hessian) give the
# normal modes and their wavenumbers $\tilde\nu$. A nonlinear molecule of $n$ atoms
# has $3n - 6$ of them. `optfreq` performs steps 2 and 3 together.

# %%
result = tl.optfreq(guess)
print(result)
print("wavenumbers / cm⁻¹:", np.round(result.frequencies, 1))

# %% [markdown]
# Measured fundamentals of water: 1595, 3657 and 3756 cm⁻¹. Look at the motions:

# %%
@interact(mode=(0, len(result.frequencies) - 1))
def show_mode(mode=0):
    print(f"{result.frequencies[mode]:.0f} cm⁻¹")
    viz.view(result, mode=mode)

# %% [markdown]
# Whether a mode is thermally excited is decided by its characteristic
# temperature $\Theta_\text{vib} = h c \tilde\nu / k_\mathrm{B}$ compared with $T$.

# %%
pd.DataFrame(
    {"wavenumber / cm⁻¹": result.frequencies, "Θ_vib / K": thermo.vibrational_temperature(result.frequencies)}
).round(0)

# %% [markdown]
# **Question.** Which of these modes contributes noticeably to the heat capacity at
# 298 K? At which temperature would the bending mode reach half of its classical
# value $k_\mathrm{B}$?

# %% [markdown]
# ## 4 · Partition functions
#
# One call evaluates all four factors at $T = 298.15$ K and $p = 1$ bar:

# %%
th = tl.thermochemistry(result)
th

# %%
th.table().round(2)

# %% [markdown]
# Read the table row by row.
#
# - **electronic energy**: $N\varepsilon_\text{el}$, by far the largest number, and the only one that needs quantum chemistry.
# - **translation, rotation, vibration**: mean energy (in the column $H$), entropy, and their combination in $G$. The vibrational energy contains the zero-point energy, counted once.
# - **pV**: $pV = N k_\mathrm{B} T$ belongs to the gas as a whole and turns $U$ into $H$.
#
# The picture shows the same numbers without the electronic energy:

# %%
viz.contributions(th, quantity="G");

# %% [markdown]
# ### Do it yourself: translation
#
# The package is not a black box. Reproduce the translational entropy from
#
# $$\Lambda = \frac{h}{\sqrt{2\pi m k_\mathrm{B} T}},\qquad \frac{q_\text{trans}}{N} = \frac{k_\mathrm{B}T}{p\,\Lambda^3},\qquad S_\text{trans} = N k_\mathrm{B}\left(\ln\frac{q_\text{trans}}{N} + \frac{5}{2}\right).$$
#
# Write one line per formula and call the results `wavelength`, `q_per_N` and
# `S_trans`. The constants `H` ($h$), `K_B` ($k_\mathrm{B}$) and `R` ($N_\mathrm{A}k_\mathrm{B}$, which
# gives the entropy per mole) are imported above, in SI units; `np.sqrt`, `np.log`
# and `np.pi` come from NumPy, and `**3` is the third power. Part 0 has a short
# introduction to the Python used here and a table of the constants.

# %%
T, p = 298.15, 1.0e5
m = th.molecule.mass * AMU  # mass of one molecule in kg

# BEGIN SOLUTION
# HINT: Three lines, one per formula. The first one reads: wavelength = H / np.sqrt(2 * np.pi * m * K_B * T). Then q_per_N = K_B * T / (p * ...) with the third power written as wavelength**3, and S_trans = R * (np.log(...) + 2.5).
wavelength = H / np.sqrt(2 * np.pi * m * K_B * T)
q_per_N = K_B * T / (p * wavelength**3)
S_trans = R * (np.log(q_per_N) + 2.5)
# END SOLUTION

print(f"Λ = {wavelength * 1e12:.2f} pm, q/N = {q_per_N:.3e}, S_trans = {S_trans:.2f} J/(mol K)")
print(f"thermolab: {th['translation'].S * N_A:.2f} J/(mol K)")

# %% [markdown]
# ### Do it yourself: rotation
#
# For a nonlinear rigid rotor with principal moments of inertia $I_a$
#
# $$q_\text{rot} = \frac{\sqrt{\pi}}{\sigma}\prod_{a=1}^{3}\sqrt{\frac{8\pi^2 I_a k_\mathrm{B}T}{h^2}},\qquad S_\text{rot} = N k_\mathrm{B}\left(\ln q_\text{rot} + \frac{3}{2}\right).$$
#
# Call the results `q_rot` and `S_rot`. `moments` is an array with the three
# $I_a$: an expression containing it is evaluated for all three at once, and
# `np.prod(...)` multiplies the three results.

# %%
moments = th.molecule.moments_of_inertia()  # kg m²
sigma = th.molecule.symmetry_number
print("point group:", th.molecule.point_group(), " σ =", sigma)
print("Θ_rot / K:", np.round(thermo.rotational_temperatures(moments), 1))

# BEGIN SOLUTION
# HINT: The three factors at once: factors = np.sqrt(8 * np.pi**2 * moments * K_B * T / H**2). Then q_rot = np.sqrt(np.pi) / sigma * np.prod(factors) and S_rot = R * (np.log(q_rot) + 1.5).
q_rot = np.sqrt(np.pi) / sigma * np.prod(np.sqrt(8 * np.pi**2 * moments * K_B * T / H**2))
S_rot = R * (np.log(q_rot) + 1.5)
# END SOLUTION

print(f"q_rot = {q_rot:.1f}, S_rot = {S_rot:.2f} J/(mol K)")
print(f"thermolab: {th['rotation'].S * N_A:.2f} J/(mol K)")

# %% [markdown]
# **Question.** $\Theta_\text{rot}$ of water is a few tens of kelvin. Why is the
# classical formula for $q_\text{rot}$ justified at room temperature, and for which
# molecule from the lecture would you hesitate?

# %% [markdown]
# ### Compare with the measurement
#
# The calorimetric entropy of water vapour at 298.15 K and 1 bar is
# $188.8\ \mathrm{J\,mol^{-1}\,K^{-1}}$.

# %%
print(f"S = {th.S:.1f} J/(mol K)  (measured 188.8)")

# %% [markdown]
# ## 5 · Play: temperature and pressure
#
# Move the sliders and watch which bars respond.

# %%
@interact(T=(100.0, 2000.0, 50.0), log10_p=(3.0, 7.0, 0.5))
def explore(T=300.0, log10_p=5.0):
    state = tl.thermochemistry(result, T=T, p=10**log10_p)
    ax = viz.contributions(state, quantity="-TS")
    ax.set_ylim(-520, 20)
    ax.set_title(f"T = {T:.0f} K, p = {10**log10_p / 1e5:g} bar:  S = {state.S:.1f} J/(mol K)")

# %% [markdown]
# **Questions.**
#
# 1. Only one contribution depends on pressure. Which one, and why?
# 2. By how much does $G$ change per decade of pressure at 300 K? Compare with the yardstick of 5.7 kJ/mol.
# 3. From which temperature on does vibration contribute visibly to $-TS$?

# %% [markdown] solution
# **Answers.** (1) Translation: $q_\text{trans} \propto V = N k_\mathrm{B}T/p$; the
# internal motions do not know the volume. (2) $N k_\mathrm{B} T \ln 10 = 5.7$ kJ/mol
# per decade: a decade of pressure is a decade of $K$ for a reaction that changes the
# number of molecules by one. (3) Above roughly 800 K, when $T$ approaches a fraction
# of $\Theta_\text{vib} = 2215$ K of the bend.

# %% [markdown]
# ## 6 · Exercises
#
# ### 6.1 Symmetry number
#
# Benzene has $\sigma = 12$. An optimisation that ends slightly off the symmetric
# structure can make a program assign a lower point group and hence a smaller
# $\sigma$.
#
# 1. Compute benzene and check point group and $\sigma$.
# 2. Evaluate the thermochemistry once more with $\sigma = 1$. How do $H$, $S$ and $G$ change? Compare with $N k_\mathrm{B} T \ln 12$.

# %%
benzene = tl.optfreq(tl.Molecule.from_smiles("c1ccccc1", name="benzene"))
print(benzene.molecule.point_group(), benzene.molecule.symmetry_number)

# BEGIN SOLUTION
# HINT: tl.thermochemistry(benzene) uses the detected sigma; tl.thermochemistry(benzene, sigma=1) overrides it. Call the two results correct and wrong and print the differences of .H, .S and .G.
correct = tl.thermochemistry(benzene)
wrong = tl.thermochemistry(benzene, sigma=1)
print(f"ΔH = {wrong.H - correct.H:.2f} kJ/mol, ΔS = {wrong.S - correct.S:.2f} J/(mol K), "
      f"ΔG = {wrong.G - correct.G:.2f} kJ/mol")
print(f"N k_B T ln 12 = {R * 298.15 * np.log(12) / 1e3:.2f} kJ/mol")
# END SOLUTION

# %% [markdown]
# The first line of the error budget: a wrong symmetry number for benzene.

# %%
tl.budget.add("symmetry number", wrong.G - correct.G, "benzene, σ = 1 instead of 12", "exact: N k_B T ln σ")
tl.budget.table()

# %% [markdown]
# ### 6.2 A linear molecule
#
# Compute CO₂. How many vibrational modes does it have, and which pairs are
# degenerate? Compare the rotational rows of the tables of CO₂ and water.

# %%
# BEGIN SOLUTION
# HINT: Same three steps as for water: tl.Molecule.from_smiles('O=C=O'), tl.optfreq, tl.thermochemistry. result.frequencies holds the wavenumbers, .table() the contributions.
co2 = tl.optfreq(tl.Molecule.from_smiles("O=C=O", name="CO2"))
print(co2.molecule.shape, co2.molecule.point_group(), np.round(co2.frequencies))
th_co2 = tl.thermochemistry(co2)
display(th_co2.table().round(2))
print(f"S = {th_co2.S:.1f} J/(mol K)  (measured 213.8)")
# END SOLUTION

# %% [markdown] solution
# A linear molecule has $3n - 5 = 4$ modes; the bend is doubly degenerate. It has
# two rotational degrees of freedom, so the rotational energy is $N k_\mathrm{B}T$
# instead of $\tfrac32 N k_\mathrm{B}T$. The soft bend (about 600 cm⁻¹) already
# carries a few J/(mol K) of vibrational entropy.

# %% [markdown]
# ### 6.3 Isotopes
#
# Replace both hydrogen atoms of water by deuterium (mass 2.0141 u). The potential
# energy surface, and with it the Hessian, stays the same; only the masses change.
# Which contributions change, and in which direction?

# %%
heavy = result.molecule.with_masses({1: 2.014102, 2: 2.014102})
d2o = tl.frequencies(heavy)  # same geometry, new masses
print(np.round(d2o.frequencies), "cm⁻¹")

# BEGIN SOLUTION
# HINT: tl.thermochemistry(d2o) gives the heavy molecule; subtracting two tables (th_d2o.table() - th.table()) shows which rows change.
th_d2o = tl.thermochemistry(d2o)
display((th_d2o.table() - th.table()).round(2))
print(f"ZPE: {th.ZPE:.1f} -> {th_d2o.ZPE:.1f} kJ/mol;  S(D2O) = {th_d2o.S:.1f} J/(mol K)  (measured 198.3)")
# END SOLUTION

# %% [markdown] solution
# All three motions respond: a larger mass shortens $\Lambda$, larger moments of
# inertia raise $q_\text{rot}$, and lower wavenumbers ($\tilde\nu \propto 1/\sqrt{\mu}$)
# cut the zero-point energy by about 14 kJ/mol. The zero-point term dominates the
# change of $G$: this is the origin of equilibrium isotope effects.

# %% [markdown]
# ### 6.4 Your molecule (optional)
#
# Pick a small molecule (ammonia `N`, methane `C`, ethene `C=C`, hydrogen cyanide
# `C#N`, …), run the chain, and compare the entropy with a measured value. Measured
# standard entropies in J/(mol K): NH₃ 192.8, CH₄ 186.3, C₂H₄ 219.3, HCN 201.8.

# %%
# BEGIN SOLUTION
# HINT: Loop over (SMILES, measured value) pairs; tl.optfreq accepts a SMILES string directly.
for smiles, measured in (("N", 192.8), ("C", 186.3), ("C=C", 219.3), ("C#N", 201.8)):
    r = tl.optfreq(smiles)
    t = tl.thermochemistry(r)
    print(f"{smiles:4s} {r.molecule.point_group():5s} σ = {r.molecule.symmetry_number:2d}  "
          f"S = {t.S:6.1f}  measured {measured}")
# END SOLUTION

# %% [markdown]
# ## What to take away
#
# - The chain structure → optimisation → frequencies → partition functions is the
#   same for every molecule and every program.
# - Translation and rotation need only mass, geometry and $\sigma$; they dominate
#   the entropy of small rigid molecules and are reproduced to within about
#   1 J/(mol K).
# - Vibrations enter $G$ mainly through the zero-point energy as long as all modes
#   are stiff ($\Theta_\text{vib} \gg T$).
# - A wrong symmetry number costs $N k_\mathrm{B}T\ln\sigma$, up to 6 kJ/mol for benzene.
#
# **To discuss.** The entropies above agree with measurements although the method is
# cheap. Which of the quantities in the table would you trust least for comparing
# two different molecules, and why? Part 2 takes this up.

# %% [markdown]
# ## Going further (open)
#
# For those who are done early. No prescribed path; pick what interests you.
#
# - **When does the classical rotor fail?** For H₂, $\Theta_\text{rot} \approx 85$ K. Compare the classical $q_\text{rot} = T/(\sigma\Theta_\text{rot})$ with the direct sum $\sum_J (2J+1)\,e^{-J(J+1)\Theta_\text{rot}/T}$ (divided by $\sigma$) between 20 and 500 K. From which temperature on do they agree within 1 %? What does that mean for the entropy of H₂ at 77 K?
# - **A heat capacity curve.** Compute $C_p$ of water vapour from 100 to 3000 K (`thermochemistry(...).Cp`) and identify the plateaus and steps. Measured at 298 K: 33.6 J/(mol K). Where does the model have to fail at high temperature, and why?
# - **Entropy and size.** For a homologous series of your choice (alkanes `C`, `CC`, `CCC`, …; or the halomethanes), plot $S$ against the number of atoms and separate the contributions. Which contribution grows fastest? Why are your values for the longer chains too low?
# - **Isotope fractionation.** Compute $K$ of $\mathrm{H_2O + HD \rightleftharpoons HDO + H_2}$ at 300 K. Which contribution decides the direction, and where does the symmetry number enter?

# %% [markdown] solution
# **Notes.** Rotor: agreement within 1 % needs $T$ of several $\Theta_\text{rot}$; at
# 77 K the classical formula is poor for H₂ (and nuclear spin statistics, ortho and
# para hydrogen, matter in addition). Heat capacity: translation and rotation give
# $4\,N k_\mathrm{B}$ at 298 K (33.3 J/(mol K)); the bend adds the small rest, the
# stretches switch on above 1000 K; the harmonic model ignores anharmonicity and
# dissociation. Series: vibrations grow fastest; flexible chains have several
# conformers and soft torsions (Parts 4 and 5). Isotopes: the zero-point energy
# decides; $\sigma$ changes from 2 to 1 for both HDO and HD.
