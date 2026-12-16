# %% [markdown]
# # Part 1: From structure to $G$
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Follow one molecule, water, through the complete chain
#
# $$\text{structure}\;\rightarrow\;\text{optimisation}\;\rightarrow\;\text{frequencies}\;\rightarrow\;\text{partition functions}\;\rightarrow\;G$$
#
# and see which number enters where. After this part you can
#
# - run the chain for any small molecule and read the result,
# - reproduce each contribution to $S$ and $G$ from its formula,
# - say what temperature, pressure, symmetry and mass change.
#
# The model is the one from the lecture: an **ideal gas** of **rigid rotors** with
# **harmonic** vibrations in their **electronic ground state**,
#
# $$q = q_\text{trans}\,q_\text{rot}\,q_\text{vib}\,q_\text{el},\qquad G = N\varepsilon_\text{el} - N k_\mathrm{B} T \ln\frac{q}{N}.$$
#
# The first cell loads NumPy, ThermoLab with its module `viz` (pictures), and
# constants (table at the end of Part 0).

# %%
import numpy as np

import thermolab as tl
from thermolab import viz
from thermolab.constants import AMU, C_CM, H, K_B, N_A, R

# %% [markdown]
# ## A structure
#
# A SMILES string defines which atoms are bonded; `"O"` is water (rules and
# examples in the box *SMILES* at the end of Part 0). `from_smiles` turns it into a rough
# three-dimensional guess: good enough to start from, not a result. The printout
# is in xyz format: the number of atoms, a comment line, then each element with
# its coordinates x, y, z in Å.

# %%
water_guess = tl.Molecule.from_smiles("O", name="water")
print(water_guess.to_xyz())
viz.view(water_guess)

# %% [markdown]
# ## Optimisation
#
# The electronic-structure method, here the semiempirical method GFN2-xTB, supplies
# the potential energy surface
# $\varepsilon_\text{el}(\text{nuclear positions})$. Optimisation moves the nuclei
# to its nearest minimum. Everything that follows refers to this minimum.
# `water_optimised.molecule` is the optimised structure; `distance(0, 1)` is the
# distance between atoms 0 and 1 and `angle(1, 0, 2)` the angle at atom 0 (atoms
# counted from 0, in the order of the xyz printout).

# %%
water_optimised = tl.optimize(water_guess)
print(water_optimised)
print(f"guess:     r(OH) = {water_guess.distance(0, 1):.4f} Å, angle(HOH) = {water_guess.angle(1, 0, 2):.2f}°")
print(f"optimised: r(OH) = {water_optimised.molecule.distance(0, 1):.4f} Å, angle(HOH) = {water_optimised.molecule.angle(1, 0, 2):.2f}°")

# %% [markdown]
# Measured: $r(\mathrm{OH}) = 0.958$ Å and $104.5°$. The bond length is now right, the
# angle a little too large: GFN2-xTB is fast, not exact. The energy is the electronic
# energy $\varepsilon_\text{el}$ in Hartree ($1\,E_\mathrm{h} = 2625.5$ kJ/mol).

# %% [markdown]
# ## Frequencies
#
# The second derivatives of the energy at the minimum (the Hessian) give the
# normal modes and their wavenumbers $\tilde\nu$. A nonlinear molecule of $n$ atoms
# has $3n - 6$ of them, water has three. `optfreq` performs the optimisation and this
# step together.

# %%
water_result = tl.optfreq(water_guess)
print("wavenumbers / cm⁻¹:", np.round(water_result.frequencies))

# %% [markdown] answer: Under the hood: what ThermoLab runs
# `tl.optfreq` writes the structure to a file and starts the program xtb. You could do the same in
# a terminal:
#
# ```
# xtb water.xyz --gfn 2 --ohess tight
# ```
#
# `--gfn 2` selects the method GFN2-xTB, `--ohess` stands for "optimise, then compute the
# Hessian", and `tight` sets how small the forces must be at the end. ThermoLab reads the final
# structure, the energy and the Hessian from the output and calculates the wavenumbers and all
# thermodynamic quantities itself.

# %% [markdown]
# Measured: 1595, 3657 and 3756 cm⁻¹. `water_result.frequencies` is an *array*: it
# holds several numbers. Arithmetic acts on each of them, and `[0]` selects the first
# one (counting starts at 0). Move the slider to see the three motions. You do not need
# to understand the code of this cell.

# %%
@viz.sliders(mode=[0, 1, 2])
def show_mode(mode=0):
    print(f"mode {mode}: {water_result.frequencies[mode]:.0f} cm⁻¹")
    viz.view(water_result, mode=mode)

# %% [markdown]
# ### Exercise: Zero-point energy
#
# Even at $T = 0$ every mode keeps the energy $\tfrac12 h c \tilde\nu$. The zero-point
# energy of one mole of water is the sum over its modes,
#
# $$\text{ZPE} = N_\mathrm{A}\,\tfrac12\, h c \sum_a \tilde\nu_a .$$
#
# `np.sum(...)` adds the numbers of an array. `H` is $h$, and `C_CM` is $c$ in cm/s, so
# that wavenumbers in cm⁻¹ can be used directly. Compute the zero-point energy in J/mol.

# %%
# HINT: The sum is `np.sum(water_result.frequencies)`.
# HINT: The formula has four more factors: one half, $h$, $c$ and $N_\mathrm{A}$. Write `*` between all of them. If the cell prints 0.0, the last one is missing.
zero_point_energy = 0.5 * H * C_CM * np.sum(water_result.frequencies) * N_A  # BLANK

print(f"zero-point energy of water: {zero_point_energy / 1000:.1f} kJ/mol")

# %% [markdown]
# That is nine times 5.7 kJ/mol, the energy that changes $K$ by a factor of 10. In a
# reaction only the change of the zero-point energy counts; Part 2 shows how much remains.
#
# ## When do vibrations contribute to the heat capacity?
#
# The energy levels of a harmonic oscillator are separated by $h c\tilde\nu$. For the modes of
# water this is much more than $k_\mathrm{B}T$ at 298 K, so nearly all molecules are in the
# vibrational ground state. The heat capacity of a mode shows at which temperature its excited
# levels become populated. It rises from 0 at low temperature to the classical value
# $k_\mathrm{B}$ at high temperature:
#
# $$c = k_\mathrm{B}\,\frac{x^2 e^x}{(e^x-1)^2},\qquad x = \frac{\Theta_\text{vib}}{T},\qquad \Theta_\text{vib} = \frac{h c \tilde\nu}{k_\mathrm{B}} .$$
#
# **Find the temperature** at which the bending mode of water reaches half of the classical
# value: change `T_try` and run the cell again until the result is 0.50 $k_\mathrm{B}$.

# %%
T_try = 300.0  # K: change this value and run the cell again

theta_bend = H * C_CM * water_result.frequencies[0] / K_B  # K
x = theta_bend / T_try
heat_capacity = x**2 * np.exp(x) / (np.exp(x) - 1) ** 2
print(f"T = {T_try:.0f} K: heat capacity of the bend = {heat_capacity:.2f} k_B")

# %% [markdown] answer
# At about 740 K. $\Theta_\text{vib}$ of the bend is about 2200 K: the heat capacity of a mode
# reaches half of its classical value at roughly a third of $\Theta_\text{vib}$. At 298 K the bend
# contributes only 0.03 $k_\mathrm{B}$, and the two stretches practically nothing.

# %% [markdown]
# ## Partition functions
#
# One call evaluates all four factors at $T = 298.15$ K and $p = 1$ bar.
# `water_thermo.table()` shows the contributions to $H$, $S$ and $G$.

# %%
water_thermo = tl.thermochemistry(water_result)
water_thermo.table()

# %% [markdown]
# Find your zero-point energy in the table. The other rows:
#
# - **electronic energy**: $N\varepsilon_\text{el}$, the only row that needs quantum chemistry directly.
# - **translation, rotation, vibration**: thermal energy (column $H$), entropy, and both combined in $G$.
# - **electronic degeneracy**: zero for water; a radical with $g = 2$ gains $N k_\mathrm{B}\ln 2$ in $S$.
# - **pV**: $pV = N k_\mathrm{B} T$ turns $U$ into $H$.
#
# **Question.** The electronic energy is about $-13\,000$ kJ/mol. Why does such a large
# number do no harm when you compute a reaction?

# %% [markdown] answer
# It is measured from separated atomic cores and valence electrons, so it is the
# complete energy of all valence electrons. A reaction conserves the atoms, and most of this energy is the
# same on both sides. Differences of tens to hundreds of kJ/mol remain, provided that all
# molecules are computed with the same method.

# %% [markdown]
# ### Exercise: Translation
#
# Reproduce the translational entropy from
#
# $$\Lambda = \frac{h}{\sqrt{2\pi m k_\mathrm{B} T}},\qquad \frac{q_\text{trans}}{N} = \frac{k_\mathrm{B}T}{p\,\Lambda^3},\qquad S_\text{trans} = N k_\mathrm{B}\left(\ln\frac{q_\text{trans}}{N} + \frac{5}{2}\right).$$
#
# The first formula is written out as an example; write the other two. `R` is
# $N_\mathrm{A}k_\mathrm{B}$, which gives the entropy per mole. Compare your result with
# the row *translation* of the table.

# %%
T = 298.15  # K
p = 1.0e5  # Pa
m = water_thermo.molecule.mass * AMU  # mass of one molecule in kg

wavelength = H / np.sqrt(2 * np.pi * m * K_B * T)
# HINT: Translate the second formula symbol by symbol, as in the line for the wavelength: $k_\mathrm{B}$ is `K_B`, $\Lambda^3$ is `wavelength**3`. The denominator $p\,\Lambda^3$ needs parentheses.
# HINT: For the entropy, $N k_\mathrm{B}$ becomes `R` (one mole); ln is `np.log`, and 5/2 can be written as `2.5`.
q_per_N = K_B * T / (p * wavelength**3)  # BLANK
S_trans = R * (np.log(q_per_N) + 2.5)  # BLANK

print(f"Λ = {wavelength * 1e12:.2f} pm")
print(f"q_trans/N = {q_per_N:.3e}")
print(f"S_trans = {S_trans:.2f} J/(mol K)")

# %% [markdown]
# ### Exercise: Rotation
#
# For a nonlinear rigid rotor with principal moments of inertia $I_a$
#
# $$q_\text{rot} = \frac{\sqrt{\pi}}{\sigma}\prod_{a=1}^{3}\sqrt{\frac{8\pi^2 I_a k_\mathrm{B}T}{h^2}},\qquad S_\text{rot} = N k_\mathrm{B}\left(\ln q_\text{rot} + \frac{3}{2}\right).$$
#
# `moments` is an array with the three $I_a$. The line for `factors` computes the
# three square roots at once; `np.prod(factors)` multiplies them. Write the lines for
# $q_\text{rot}$ and $S_\text{rot}$, and compare with the row *rotation*.

# %%
moments = water_thermo.molecule.moments_of_inertia()  # kg m²
sigma = water_thermo.molecule.symmetry_number

factors = np.sqrt(8 * np.pi**2 * moments * K_B * T / H**2)
# HINT: `q_rot` is the square root of $\pi$, divided by $\sigma$, times the product of the three factors.
# HINT: The entropy follows the pattern of `S_trans` in the previous exercise, with `1.5` instead of `2.5`.
q_rot = np.sqrt(np.pi) / sigma * np.prod(factors)  # BLANK
S_rot = R * (np.log(q_rot) + 1.5)  # BLANK

print(f"q_rot = {q_rot:.1f}")
print(f"S_rot = {S_rot:.2f} J/(mol K)")

# %% [markdown]
# You have now rebuilt almost the whole entropy of water by hand: translation and
# rotation, from nothing but the mass and the geometry.
#
# ## Temperature and pressure
#
# The picture shows the contributions to the entropy. The sliders set $T$ and $p$. The pale bars
# change; the dark bars stay at 300 K and 1 bar for comparison. Before you move the pressure:
# which bar will respond?

# %%
at_300K = tl.thermochemistry(water_result, T=300.0)


@viz.sliders(T=(100.0, 2000.0, 50.0), p_bar=[0.01, 0.1, 1, 10, 100])
def explore(T=300.0, p_bar=1):
    state = tl.thermochemistry(water_result, T=T, p=p_bar * 1e5)
    ax = viz.contributions(at_300K, state, labels=["300 K, 1 bar", "sliders"], quantity="S")
    ax.set_ylim(0, 230)
    ax.set_title(f"T = {T:.0f} K, p = {p_bar:g} bar: S = {state.S:.1f} J/(mol K)")

# %% [markdown]
# **Question.** Why does the pressure change only one of the bars?

# %% [markdown] answer
# Pressure sets the volume per molecule, $V/N = k_\mathrm{B}T/p$, and only the translational
# partition function depends on the volume. The rotational and vibrational levels are properties of
# the single molecule.

# %% [markdown]
# With the entropy, the free energy changes as well. The next cell compresses the gas at 300 K from
# 1 bar to 10 bar and prints $S$ and $G - N\varepsilon_\text{el}$, the free energy without the
# electronic energy.

# %%
at_10bar = tl.thermochemistry(water_result, T=300.0, p=10e5)

print(f" 1 bar: S = {at_300K.S:.1f} J/(mol K), G − Nε_el = {at_300K.G_thermal:.2f} kJ/mol")
print(f"10 bar: S = {at_10bar.S:.1f} J/(mol K), G − Nε_el = {at_10bar.G_thermal:.2f} kJ/mol")
print(f"change of G: {at_10bar.G_thermal - at_300K.G_thermal:.2f} kJ/mol")

# %% [markdown]
# **Question.** You have met this change of $G$ before. Where?

# %% [markdown] answer
# 5.7 kJ/mol, or $N k_\mathrm{B}T\ln 10$: the change of $G$ that changes an equilibrium
# constant by a factor of 10 (Part 0). Raising the pressure of an ideal gas by a factor of 10
# raises its $G$ by the same amount.

# %% [markdown]
# ## Symmetry, shape and mass
#
# ### Estimates and points
#
# From here on you will sometimes be asked for an estimate before you see the result. Write your
# number in place of `None` and run the cell. ThermoLab compares it with the result and gives
# points:
#
# | Your estimate is | Points |
# |---|---|
# | within 10 % of the result | 3 |
# | within 20 % | 2 |
# | within 40 % | 1 |
# | further away | 0 |
#
# The first estimate counts; later changes do not alter the points. A few cells use other limits;
# every such cell prints its limits. `tl.estimates()` lists all your estimates.
#
# ### The entropy of benzene
#
# The entropy of water is 189 J/(mol K). Benzene differs in three ways:
#
# - **mass:** 78 u instead of 18 u, which adds $\tfrac32 N k_\mathrm{B}\ln(78/18) = 18$ J/(mol K);
# - **moments of inertia:** much larger, so the rotational entropy is larger;
# - **symmetry number:** $\sigma = 12$ instead of 2, which lowers the rotational entropy.
#
# Estimate the entropy of benzene.

# %%
my_estimate = None  # J/(mol K)

benzene = tl.Molecule.from_smiles("c1ccccc1", name="benzene")
benzene_result = tl.optfreq(benzene)
benzene_thermo = tl.thermochemistry(benzene_result)
tl.estimate("entropy of benzene", my_estimate, benzene_thermo.S, "J/(mol K)")

# %% [markdown]
# ### Exercise: A wrong symmetry number
#
# ThermoLab finds $\sigma = 12$ from the shape of the molecule. If the geometry is slightly
# distorted, a program may miss the symmetry and use $\sigma = 1$. How large is the error in
# $G$? Run `tl.thermochemistry` again with the option `sigma=1`. An option is written
# after the input, separated by a comma: `tl.thermochemistry(water_result, T=500)`.

# %%
# HINT: The input is `benzene_result`; the option `sigma=1` takes the place of `T=500` in the example.
# HINT: Every result has its free energy in `.G`. Subtract: wrong minus correct.
benzene_wrong = tl.thermochemistry(benzene_result, sigma=1)  # BLANK
dG_sigma = benzene_wrong.G - benzene_thermo.G  # BLANK

print(f"error in G: {dG_sigma:.2f} kJ/mol")

# %% [markdown]
# This is $-N k_\mathrm{B}T\ln 12$, as in Part 0: one wrong integer, and $K$ is off by a
# factor of 12.
#
# The workshop collects such effects in an **error budget**. Each entry reads "X instead
# of Y" and gives the change of $G$ caused by the approximation X. This is the
# first one; every part adds a few more.

# %%
tl.budget.add("symmetry number: σ = 1 instead of 12", dG_sigma, "benzene", part=1)
tl.budget.plot();

# %% [markdown]
# ### Exercise: The largest entropy
#
# Take a carbon atom and attach four halogen atoms, any mixture of F, Cl, Br and I. Which
# molecule has the largest entropy?
#
# The heaviest one is CI₄, SMILES `C(I)(I)(I)I`: the atoms in parentheses are attached
# to the carbon atom, and the last one needs no parentheses. Its entropy is the
# score to beat. Change the SMILES and run the cell again, as often as you like. Cl and Br are
# written with a capital and a small letter.

# %%
# HINT: Heavy atoms raise the translational and the rotational entropy. What lowers the entropy of CI₄?
# HINT: CI₄ is a regular tetrahedron, as methane, with $\sigma = 12$. Find a molecule that is almost as heavy but less symmetric.
my_smiles = "C(Br)(I)(I)I"  # BLANK

my_thermo = tl.thermochemistry(tl.optfreq(tl.Molecule.from_smiles(my_smiles)))
ci4_thermo = tl.thermochemistry(tl.optfreq(tl.Molecule.from_smiles("C(I)(I)(I)I")))
print(f"CI4:           S = {ci4_thermo.S:.1f} J/(mol K), σ = {ci4_thermo.molecule.symmetry_number}")
print(f"your molecule: S = {my_thermo.S:.1f} J/(mol K), σ = {my_thermo.molecule.symmetry_number}")

# %% [markdown] answer: Which molecules beat CI₄, and why?
# CBrI₃ with 400 J/(mol K); CBr₂I₂ is ahead of CI₄ by 1 J/(mol K). Replacing one iodine atom by bromine
# makes the molecule lighter, which costs about 7 J/(mol K). But it also lowers $\sigma$ from 12 to
# 3, which gains $N k_\mathrm{B}\ln 4 = 11.5$ J/(mol K).
# With chlorine in place of bromine the loss of mass is too large.

# %% [markdown]
# ### Exercise: A linear molecule
#
# Compute CO₂ in three steps: molecule, `tl.optfreq`, `tl.thermochemistry`. Its
# SMILES is `"O=C=O"`; `=` is a double bond.

# %%
# HINT: Follow the cells for benzene: `tl.Molecule.from_smiles`, then `tl.optfreq`, then `tl.thermochemistry`, each applied to the result of the previous line.
# HINT: Give the molecule a name with `name="CO2"`. The second line works on `co2`, the third on `co2_result`.
co2 = tl.Molecule.from_smiles("O=C=O", name="CO2")  # BLANK
co2_result = tl.optfreq(co2)  # BLANK
co2_thermo = tl.thermochemistry(co2_result)  # BLANK

print("wavenumbers / cm⁻¹:", np.round(co2_result.frequencies))
viz.view(co2_result)

# %% [markdown]
# **Question.** Water has three atoms and three vibrations. Why does CO₂, also with three
# atoms, have four?

# %% [markdown] answer
# Three atoms have $3 \times 3 = 9$ degrees of freedom. Three are translations. A linear
# molecule has only two rotations, because turning it about its own axis changes nothing. Four
# vibrations remain. The bend is doubly degenerate: it occurs in two perpendicular planes with the
# same wavenumber.

# %% [markdown]
# ### Exercise: Heavy water
#
# In D₂O both hydrogen atoms are replaced by deuterium (mass 2.0141 u). In the Born–Oppenheimer
# approximation the electronic energy does not depend on the nuclear masses: the potential energy
# surface stays the same, and only the masses change.
#
# `with_masses({"H": 2.0141})` returns a copy of the molecule in which every H atom has the
# new mass. The curly braces pair an element symbol with its mass. Compute the
# thermochemistry of D₂O from its frequencies, and the difference of the zero-point
# energies, D₂O minus H₂O; every thermochemistry has its zero-point energy in `.ZPE`.

# %%
# HINT: The first line follows `water_thermo`, applied to `d2o_result`.
# HINT: The second line is the difference of `d2o_thermo.ZPE` and the same value of water.
d2o = water_result.molecule.with_masses({"H": 2.0141}, name="D2O")
d2o_result = tl.frequencies(d2o)  # same geometry, new masses
d2o_thermo = tl.thermochemistry(d2o_result)  # BLANK
dZPE = d2o_thermo.ZPE - water_thermo.ZPE  # BLANK

print("H2O, wavenumbers / cm⁻¹:", np.round(water_result.frequencies))
print("D2O, wavenumbers / cm⁻¹:", np.round(d2o_result.frequencies))
print(f"zero-point energy: {dZPE:.1f} kJ/mol")
print(f"entropy:           {d2o_thermo.S - water_thermo.S:.1f} J/(mol K)")

# %% [markdown]
# **Question.** C–H bonds often break several times faster than C–D bonds. Which of your
# numbers points to the reason?

# %% [markdown] answer
# The zero-point energy. With the heavier atom the wavenumber is smaller, so the vibrational ground
# state lies lower in the same potential. A bond to deuterium therefore needs more energy to
# break. The entropy changes as well, but its
# effect on $G$ ($T\Delta S \approx 3$ kJ/mol for water) is much smaller.

# %% [markdown]
# ## What to take away
#
# - The chain structure → optimisation → frequencies → partition functions is the
#   same for every molecule.
# - Translation and rotation dominate the entropy of small molecules. They need only
#   mass, geometry and $\sigma$.
# - The zero-point energy is large and depends on the masses; at room temperature stiff
#   vibrations contribute little else.
#
# **Question.** The entropies agree with tabulated values although the method is fast and
# approximate. Which number in the table of water would you trust least?

# %% [markdown] answer
# The electronic energy. The other rows need only masses, geometry and wavenumbers,
# which GFN2-xTB gives well enough. Part 2 puts this to the test.

# %% [markdown]
# ## Going further (open)
#
# For those who are done early. The questions are independent of each other; pick what interests
# you. Below each one, *Notes* contain a first line of code, the result and its explanation.
#
# ### Your own molecule
#
# How good are the calculated entropies? Compare with tabulated values in J/(mol K): ethene
# (`C=C`) 219.3, hydrogen cyanide (`C#N`) 201.8, or any molecule whose value you can find.

# %% [markdown] answer: Notes: Your own molecule
# **Start.** `tl.thermochemistry(tl.optfreq(tl.Molecule.from_smiles("C=C"))).S`
#
# **Result.** Ethene 219.0 and hydrogen cyanide 201.0 J/(mol K), both within 1 J/(mol K).
#
# **Explanation.** In small, rigid molecules translation and rotation make up nearly the whole
# entropy, and both need only masses and geometry. Expect larger deviations as soon as groups can
# turn about single bonds (Parts 4 and 5).

# %% [markdown]
# ### When does the classical rotor fail?
#
# The formula $q_\text{rot} = T/(\sigma\Theta_\text{rot})$ for a linear molecule replaces a sum over
# levels by an integral. For H₂, $\Theta_\text{rot} \approx 85$ K. Compare it with the sum
# $\frac{1}{\sigma}\sum_J (2J+1)\,e^{-J(J+1)\Theta_\text{rot}/T}$ between 20 and 500 K. From which
# temperature on do they agree within 10 %?

# %% [markdown] answer: Notes: When does the classical rotor fail?
# **Start.** An array of quantum numbers replaces the loop over $J$:
#
# ```python
# J = np.arange(50)
# q_sum = np.sum((2 * J + 1) * np.exp(-J * (J + 1) * 85 / T)) / 2
# ```
#
# **Result.**
#
# | $T$ / K | 20 | 77 | 150 | 270 | 500 |
# |---|---|---|---|---|---|
# | classical | 0.12 | 0.45 | 0.88 | 1.59 | 2.94 |
# | sum | 0.50 | 0.67 | 1.07 | 1.77 | 3.11 |
# | ratio | 0.24 | 0.68 | 0.82 | 0.90 | 0.94 |
#
# Agreement within 10 % needs about 270 K, three times $\Theta_\text{rot}$.
#
# **Explanation.** The integral is good only when many levels are populated. At 20 K nearly all
# molecules are in $J = 0$, and the sum approaches its first term, $1/\sigma$. H₂ is the extreme
# case: for heavier molecules $\Theta_\text{rot}$ is a few kelvin or less, and the classical formula
# is excellent at room temperature. For real H₂ at low temperature dividing by $\sigma$ is not
# enough either: the nuclear spins restrict *para*-hydrogen to even and *ortho*-hydrogen to odd $J$.

# %% [markdown]
# ### A heat capacity curve
#
# Compute $C_p$ of water vapour from 100 to 3000 K and draw it. Which contributions explain the
# plateau at low temperature, and which the rise? Where must the model fail? Measured at 298 K:
# 33.6 J/(mol K).

# %% [markdown] answer: Notes: A heat capacity curve
# **Start.** The part in square brackets computes one value for every temperature:
#
# ```python
# import matplotlib.pyplot as plt
#
# temperatures = np.linspace(100, 3000, 30)
# plt.plot(temperatures, [tl.thermochemistry(water_result, T=t).Cp for t in temperatures])
# ```
#
# **Result.**
#
# | $T$ / K | 100 | 298 | 740 | 1500 | 3000 | limit |
# |---|---|---|---|---|---|---|
# | $C_p$ / J/(mol K) | 33.3 | 33.5 | 38.1 | 46.8 | 54.2 | 58.2 |
#
# **Explanation.** The plateau is $4\,N k_\mathrm{B} = 33.3$ J/(mol K): $\tfrac32$ from
# translation, $\tfrac32$ from rotation and 1 from $pV$. The bend follows from about 400 K, the two
# stretches from about 1000 K; with all three modes at their classical value the limit is
# $7\,N k_\mathrm{B}$. At high temperature the model fails because real vibrations are anharmonic,
# and because water dissociates above about 2500 K.

# %% [markdown]
# ### Entropy and size
#
# Compute $S$ of the alkanes from methane `C` to hexane `CCCCCC` and separate the contributions. Which one grows fastest? The measured value of hexane is 388.8 J/(mol K); why are
# the calculated values of the longer chains too low?

# %% [markdown] answer: Notes: Entropy and size
# **Start.** `"C" * 4` is `"CCCC"`, so a loop builds all SMILES strings:
#
# ```python
# for n in range(1, 7):
#     alkane = tl.thermochemistry(tl.optfreq(tl.Molecule.from_smiles("C" * n)))
#     print(n, alkane.S)
# ```
#
# `alkane.table()` shows the contributions.
#
# **Result** in J/(mol K):
#
# | | total | translation | rotation | vibration |
# |---|---|---|---|---|
# | methane | 186 | 144 | 42 | 0.3 |
# | butane | 301 | 160 | 97 | 45 |
# | hexane | 366 | 164 | 108 | 93 |
#
# **Explanation.** Translation and rotation grow only with the logarithm of the mass and of the
# moments of inertia. The vibrational part grows with the number of modes, and long chains have many
# with small wavenumbers. For hexane this model gives 366 instead of 389 J/(mol K), because it
# describes a single structure, while a real chain is a mixture of many conformers (Part 5).

# %% [markdown]
# ### Isotope exchange
#
# Compute $K$ of $\mathrm{H_2O + HD \rightleftharpoons HDO + H_2}$ at 300 K. On which side does
# deuterium accumulate, and which contribution decides this?

# %% [markdown] answer: Notes: Isotope exchange
# **Start.** An atom number in place of the symbol changes a single atom:
# `water_result.molecule.with_masses({1: 2.0141}, name="HDO")`, then `tl.frequencies` as for D₂O.
# $\Delta_\mathrm{r}G$ is products minus reactants.
#
# **Result.** $\Delta_\mathrm{r}G = -3.3$ kJ/mol and $K = 3.8$: deuterium accumulates in the water.
#
# **Explanation.** The electronic energy is the same on both sides. The zero-point energy decides:
# it falls by 4.1 kJ/mol, because replacing H by D lowers it more in water (by 7.1 kJ/mol) than in
# hydrogen (by 3.0 kJ/mol). Translation takes back 1.3 kJ/mol. The symmetry numbers cancel:
# $\sigma = 2$ for H₂O and H₂, 1 for HDO and HD, one of each on both sides. This reaction is used
# to enrich deuterium in water.
