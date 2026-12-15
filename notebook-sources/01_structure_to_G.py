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
# ## When does a vibration become active?
#
# At 298 K the vibrations of water store almost no thermal energy: their quanta are
# much larger than $k_\mathrm{B}T$. The heat capacity shows when a mode wakes up. It
# rises from 0 at low temperature to the classical value $k_\mathrm{B}$ at high
# temperature:
#
# $$c = k_\mathrm{B}\,\frac{x^2 e^x}{(e^x-1)^2},\qquad x = \frac{\Theta_\text{vib}}{T},\qquad \Theta_\text{vib} = \frac{h c \tilde\nu}{k_\mathrm{B}} .$$
#
# **Find the temperature** at which the bending mode of water is half active: change
# `T_try` and run the cell again until the result is 0.50 $k_\mathrm{B}$.

# %%
T_try = 300.0  # K: change this value and run the cell again

theta_bend = H * C_CM * water_result.frequencies[0] / K_B  # K
x = theta_bend / T_try
heat_capacity = x**2 * np.exp(x) / (np.exp(x) - 1) ** 2
print(f"T = {T_try:.0f} K: heat capacity of the bend = {heat_capacity:.2f} k_B")

# %% [markdown] answer
# At about 740 K. $\Theta_\text{vib}$ of the bend is about 2200 K: a mode is half active
# at roughly a third of its $\Theta_\text{vib}$. At 298 K the bend contributes only
# 0.03 $k_\mathrm{B}$, and the two stretches nothing.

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
# It is measured from separated atomic cores and valence electrons, so it contains the
# binding of all valence electrons. A reaction conserves the atoms, and most of this energy is the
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
# The sliders set $T$ and $p$. The pale bars change; the dark bars stay at 300 K and
# 1 bar for comparison. Before you move the pressure: which bar will respond?

# %%
at_300K = tl.thermochemistry(water_result, T=300.0)


@viz.sliders(T=(100.0, 2000.0, 50.0), p_bar=[0.01, 0.1, 1, 10, 100])
def explore(T=300.0, p_bar=1):
    state = tl.thermochemistry(water_result, T=T, p=p_bar * 1e5)
    ax = viz.contributions(at_300K, state, labels=["300 K, 1 bar", "sliders"], quantity="S")
    ax.set_ylim(0, 230)
    ax.set_title(f"T = {T:.0f} K, p = {p_bar:g} bar:  G − Nε_el = {state.G_thermal:.1f} kJ/mol")

# %% [markdown]
# **Question.** Why does the pressure change only one of the bars?

# %% [markdown] answer
# Pressure sets the volume per molecule, $V/N = k_\mathrm{B}T/p$, and only the translation
# depends on the volume. Rotation and vibration are motions within the molecule.

# %% [markdown]
# **Question.** Set $T$ to 300 K and read $G - N\varepsilon_\text{el}$ at 1 and at 10 bar.
# You have met the difference before. Where?

# %% [markdown] answer
# 5.7 kJ/mol, or $N k_\mathrm{B}T\ln 10$: the change of $G$ that changes an equilibrium
# constant by a factor of 10 (Part 0). Compressing a gas by a factor of 10 changes its $G$ by
# the same amount.

# %% [markdown]
# ## Symmetry, shape and mass
#
# ### An estimate first
#
# From here on you can collect points: write down an estimate before you see the
# result. An estimate within 10 % gives 3 points, within 20 % two, within 40 % one. The
# first estimate counts.
#
# The entropy of water is 189 J/(mol K). Benzene has a mass of 78 u, much larger
# moments of inertia and $\sigma = 12$. The larger mass alone adds
# $\tfrac32 N k_\mathrm{B}\ln(78/18) = 18$ J/(mol K). Estimate the entropy of benzene:
# replace `None` by a number.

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
# Three atoms can move in $3 \times 3 = 9$ ways. Three are translations. A linear
# molecule has only two rotations, because turning it about its own axis changes nothing. Four
# vibrations remain. The bend counts twice, in two perpendicular planes, with the same
# wavenumber.

# %% [markdown]
# ### Exercise: Heavy water
#
# In D₂O both hydrogen atoms are replaced by deuterium (mass 2.0141 u). The electrons do
# not notice: the potential energy surface stays the same, and only the masses change.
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
# The zero-point energy. The heavier atom vibrates with a smaller wavenumber
# and lies deeper in the same potential. A bond to
# deuterium therefore needs more energy to break. The entropy changes as well, but its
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
# which GFN2-xTB gives well enough. In Part 2 the electronic energy causes an
# error of more than 200 kJ/mol.

# %% [markdown]
# ## Going further (open)
#
# For those who are done early. No prescribed path; pick what interests you.
#
# - **Your molecule.** Compare the entropy of other molecules with tabulated values in J/(mol K): C₂H₄ (`C=C`) 219.3, HCN (`C#N`) 201.8, or any molecule whose value you can find.
# - **When does the classical rotor fail?** For H₂, $\Theta_\text{rot} \approx 85$ K. Compare the classical $q_\text{rot} = T/(\sigma\Theta_\text{rot})$ with the direct sum $\sum_J (2J+1)\,e^{-J(J+1)\Theta_\text{rot}/T}$ (divided by $\sigma$) between 20 and 500 K. From which temperature on do they agree within 10 %? What does that mean for the entropy of H₂ at 77 K?
# - **A heat capacity curve.** Compute $C_p$ of water vapour from 100 to 3000 K (`tl.thermochemistry(water_result, T=...).Cp`) and identify the plateaus and steps. Measured at 298 K: 33.6 J/(mol K). Where does the model have to fail at high temperature, and why?
# - **Entropy and size.** For a homologous series of your choice (alkanes `C`, `CC`, `CCC`, …; or the halomethanes), plot $S$ against the number of atoms and separate the contributions. Which contribution grows fastest? Why are your values for the longer chains too low?
# - **Isotope fractionation.** Compute $K$ of $\mathrm{H_2O + HD \rightleftharpoons HDO + H_2}$ at 300 K. Which contribution decides the direction, and where does the symmetry number enter? An atom number in place of the symbol changes a single atom: `with_masses({1: 2.0141})`.

# %% [markdown] answer: Notes on these questions
# Rotor: agreement within 10 % needs about 270 K, more than three times
# $\Theta_\text{rot}$; at 77 K the
# classical formula is poor for H₂ (and nuclear spin statistics, ortho and para
# hydrogen, matter in addition). Heat capacity: translation and rotation give
# $4\,N k_\mathrm{B}$ at 298 K (33.3 J/(mol K)); the bend adds the small rest, the
# stretches switch on above 1000 K; the harmonic model ignores anharmonicity and
# dissociation. Series: vibrations grow fastest; flexible chains have several
# conformers and soft torsions (Parts 4 and 5). Isotopes: the zero-point energy
# decides; $\sigma$ changes from 2 to 1 for HDO and back from 1 to 2 for H₂, so its effect
# cancels.
