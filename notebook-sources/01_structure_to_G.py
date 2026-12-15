# %% [markdown]
# # Part 1 · From structure to $G$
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
# - run the chain for any small molecule and read every line of the result,
# - reproduce each contribution to $S$ and $G$ from its formula,
# - say what temperature, pressure, symmetry number and atomic masses change.
#
# The model is the one from the lecture: an **ideal gas** of **rigid rotors** with
# **harmonic** vibrations in their **electronic ground state**,
#
# $$q = q_\text{trans}\,q_\text{rot}\,q_\text{vib}\,q_\text{el},\qquad G = N\varepsilon_\text{el} - N k_\mathrm{B} T \ln\frac{q}{N}.$$
#
# The first cell loads what this part needs:
#
# - NumPy for numerical functions (`np.sqrt`, `np.log`), and `interact` for sliders;
# - ThermoLab as `tl`; its modules `thermo` (the formulas of the contributions) and `viz` (pictures and 3D views);
# - the constants $h$, $k_\mathrm{B}$, $N_\mathrm{A}$, $R$ and the atomic mass unit (table at the end of Part 0).

# %%
import numpy as np
from ipywidgets import interact

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import AMU, H, K_B, N_A, R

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
# Measured: $r(\mathrm{OH}) = 0.958$ Å and $104.5°$. The energy is the electronic
# energy $\varepsilon_\text{el}$ in Hartree ($1\,E_\mathrm{h} = 2625.5$ kJ/mol).

# %% [markdown]
# ## Frequencies
#
# The second derivatives of the energy at the minimum (the Hessian) give the
# normal modes and their wavenumbers $\tilde\nu$. A nonlinear molecule of $n$ atoms
# has $3n - 6$ of them. `optfreq` performs the optimisation and this step together.
# `water_result.frequencies` is an *array*: it holds several numbers, arithmetic acts
# on each of them, and `[0]` selects the first one (counting starts at 0).
# `np.round(values, 1)` rounds every number to one decimal for printing.

# %%
water_result = tl.optfreq(water_guess)
print(water_result)
print("wavenumbers / cm⁻¹:", np.round(water_result.frequencies, 1))

# %% [markdown]
# Measured fundamentals of water: 1595, 3657 and 3756 cm⁻¹. The slider in the next
# cell selects a mode and shows its motion. You do not need to understand the code
# of this cell: it only draws the slider and the 3D view.

# %%
@interact(mode=(0, len(water_result.frequencies) - 1))
def show_mode(mode=0):
    print(f"{water_result.frequencies[mode]:.0f} cm⁻¹")
    viz.view(water_result, mode=mode)

# %% [markdown]
# Whether a mode is thermally excited is decided by its characteristic
# temperature $\Theta_\text{vib} = h c \tilde\nu / k_\mathrm{B}$ compared with $T$.

# %%
theta_vib = thermo.vibrational_temperature(water_result.frequencies)
print("Θ_vib / K:", np.round(theta_vib))

# %% [markdown]
# **Question.** Which of these modes contributes noticeably to the heat capacity at
# 298 K? At which temperature does the bending mode reach half of its classical
# value $k_\mathrm{B}$? The heat capacity of one harmonic mode is
# $k_\mathrm{B}\,x^2 e^x/(e^x-1)^2$ with $x = \Theta_\text{vib}/T$. The next cell
# evaluates this formula for the bend (the first mode); change `T_try` until the
# result is 0.5.

# %%
T_try = 300.0  # K: change this value and run the cell again
x = theta_vib[0] / T_try
heat_capacity_bend = x**2 * np.exp(x) / (np.exp(x) - 1) ** 2
print(f"T = {T_try:.0f} K: x = {x:.2f}, heat capacity of the bend = {heat_capacity_bend:.2f} k_B")

# %% [markdown] answer
# None of them. At 298 K, $x = \Theta_\text{vib}/T$ is about 7.5 for the bend and
# about 18 for the stretches; the heat capacity of the bend is then
# $0.03\,k_\mathrm{B}$, that of the stretches is negligible. Half of the classical
# value is reached at $x \approx 2.98$, that is at $T \approx \Theta_\text{vib}/3$,
# about 750 K for the bend. The slider section below shows the same onset in $-TS$.

# %% [markdown]
# ## Partition functions
#
# One call evaluates all four factors at $T = 298.15$ K and $p = 1$ bar. A name
# alone on the last line of a cell shows that result. Results also carry functions:
# `water_thermo.table()` returns the table of the contributions, rounded to two
# decimals (`table(digits=1)` rounds to one).

# %%
water_thermo = tl.thermochemistry(water_result)
water_thermo

# %%
water_table = water_thermo.table()
water_table

# %% [markdown]
# Read the table row by row.
#
# - **electronic energy**: $N\varepsilon_\text{el}$, by far the largest number, and the only one that needs quantum chemistry.
# - **translation, rotation, vibration**: mean energy (in the column $H$), entropy, and their combination in $G$. The vibrational energy contains the zero-point energy, counted once.
# - **electronic degeneracy**: $q_\text{el} = g$, the degeneracy of the electronic ground state. For water $g = 1$, so all entries are zero; a radical with $g = 2$ gains $N k_\mathrm{B}\ln 2$ in $S$.
# - **pV**: $pV = N k_\mathrm{B} T$ belongs to the gas as a whole and turns $U$ into $H$.
#
# **Question.** The electronic energy is about $-13\,000$ kJ/mol. Why is it so large
# in magnitude, and why does that not matter for reaction free energies?

# %% [markdown] answer
# $\varepsilon_\text{el}$ is measured from separated nuclei and electrons: it
# contains the binding of all electrons to the nuclei. (GFN2-xTB treats only the
# valence electrons with its own parametrised reference, so its value differs from
# that of other methods.) Reactions conserve the atoms, so these large atomic
# contributions cancel in a reaction energy, as long as all species are computed
# with the same method. What remains are differences of tens to hundreds of kJ/mol.

# %% [markdown]
# The picture shows the same numbers without the electronic energy:

# %%
viz.contributions(water_thermo, quantity="G");

# %% [markdown]
# ### Exercise · Translation
#
# Reproduce the translational entropy from
#
# $$\Lambda = \frac{h}{\sqrt{2\pi m k_\mathrm{B} T}},\qquad \frac{q_\text{trans}}{N} = \frac{k_\mathrm{B}T}{p\,\Lambda^3},\qquad S_\text{trans} = N k_\mathrm{B}\left(\ln\frac{q_\text{trans}}{N} + \frac{5}{2}\right).$$
#
# The first formula is written out as an example; write the other two. In Python,
# `H` is $h$ (`.H` after a result is the enthalpy), `K_B` is $k_\mathrm{B}$, and `R`
# is $N_\mathrm{A}k_\mathrm{B}$, which gives the entropy per mole; `np.log` is the
# natural logarithm and `**3` the third power. The last line compares with
# `water_thermo["translation"].S`, the translational entropy of one molecule in J/K;
# times `N_A` it is the value per mole.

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
print(f"ThermoLab: S_trans = {water_thermo['translation'].S * N_A:.2f} J/(mol K)")  # per molecule × N_A

# %% [markdown]
# ### Exercise · Rotation
#
# For a nonlinear rigid rotor with principal moments of inertia $I_a$
#
# $$q_\text{rot} = \frac{\sqrt{\pi}}{\sigma}\prod_{a=1}^{3}\sqrt{\frac{8\pi^2 I_a k_\mathrm{B}T}{h^2}},\qquad S_\text{rot} = N k_\mathrm{B}\left(\ln q_\text{rot} + \frac{3}{2}\right).$$
#
# `moments` is an array with the three $I_a$. The line for `factors` computes the
# three square roots at once, one per $I_a$; `np.prod(factors)` multiplies them.
# Write the lines for $q_\text{rot}$ and $S_\text{rot}$.

# %%
moments = water_thermo.molecule.moments_of_inertia()  # kg m²
sigma = water_thermo.molecule.symmetry_number
print("point group:", water_thermo.molecule.point_group(), " σ =", sigma)
print("Θ_rot / K:", np.round(thermo.rotational_temperatures(moments), 1))

factors = np.sqrt(8 * np.pi**2 * moments * K_B * T / H**2)
# HINT: `q_rot` is the square root of $\pi$, divided by $\sigma$, times the product of the three factors.
# HINT: The entropy follows the pattern of `S_trans` in the previous exercise, with `1.5` instead of `2.5`.
q_rot = np.sqrt(np.pi) / sigma * np.prod(factors)  # BLANK
S_rot = R * (np.log(q_rot) + 1.5)  # BLANK

print(f"q_rot = {q_rot:.1f}")
print(f"S_rot = {S_rot:.2f} J/(mol K)")
print(f"ThermoLab: S_rot = {water_thermo['rotation'].S * N_A:.2f} J/(mol K)")

# %% [markdown]
# **Question.** $\Theta_\text{rot}$ of water is a few tens of kelvin. Why is the
# classical formula for $q_\text{rot}$ justified at room temperature, and for which
# molecule from the lecture would you hesitate?

# %% [markdown] answer
# The classical formula replaces the sum over rotational levels by an integral. This
# holds for $T \gg \Theta_\text{rot}$, when many levels are populated: at 298 K,
# $T/\Theta_\text{rot}$ is between about 7 and 22 for water. For H₂,
# $\Theta_\text{rot} \approx 85$ K; at low temperature only a few levels are
# populated and the sum has to be evaluated term by term (see *Going further*).

# %% [markdown]
# ### Compare with the tabulated value
#
# The tabulated standard entropy of water vapour at 298.15 K and 1 bar is
# $188.8\ \mathrm{J\,mol^{-1}\,K^{-1}}$.

# %%
print(f"S = {water_thermo.S:.1f} J/(mol K)  (tabulated 188.8)")

# %% [markdown]
# Model and tabulated value agree within 0.2 J/(mol K). Translation and rotation
# carry almost all of the entropy, and they need only the mass and the geometry.
#
# **Question.** A calorimetric measurement integrates $C_p/T$ from near 0 K upwards
# and adds the entropies of melting and evaporation. For water vapour it gives about
# 185.4 J/(mol K), 3.4 J/(mol K) less than the tabulated value. Where does the
# difference come from?

# %% [markdown] answer
# The calorimetric value sets $S = 0$ for ice at $T \to 0$, as the third law does for
# a perfectly ordered crystal. In ice the hydrogen atoms are disordered: each oxygen
# atom has two near and two far hydrogen atoms, and Pauling counted about $(3/2)^N$
# such arrangements for $N$ molecules, a residual entropy of
# $N k_\mathrm{B}\ln(3/2) = 3.37$ J/(mol K) that the calorimetric integral misses.

# %% [markdown]
# ## Temperature and pressure
#
# The sliders set $T$ and $\log_{10}(p/\mathrm{Pa})$. The bars show the
# contributions to $-TS$; the title gives $G - N\varepsilon_\text{el}$ and the
# vibrational contribution to $-TS$. You do not need to understand the code of
# this cell: it only draws the sliders and the picture.

# %%
@interact(T=(100.0, 2000.0, 50.0), log10_p=(3.0, 7.0, 0.5))
def explore(T=300.0, log10_p=5.0):
    state = tl.thermochemistry(water_result, T=T, p=10**log10_p)
    minus_TS_vib = -T * state["vibration"].S * N_A / 1000
    ax = viz.contributions(state, quantity="-TS")
    ax.set_ylim(-520, 20)
    ax.set_title(
        f"T = {T:.0f} K, p = {10**log10_p / 1e5:g} bar:  G − Nε_el = {state.G_thermal:.2f} kJ/mol,"
        f"  −TS(vibration) = {minus_TS_vib:.2f} kJ/mol"
    )

# %% [markdown]
# **Questions.**
#
# 1. Only one contribution depends on pressure. Which one, and why?
# 2. By how much does $G$ change per decade of pressure at 300 K (read $G - N\varepsilon_\text{el}$ in the title at 0.1, 1 and 10 bar)? Compare with 5.7 kJ/mol, the change that shifts $K$ by a factor of 10.
# 3. From which temperature on is the vibrational contribution to $-TS$ larger in magnitude than 1 kJ/mol?
# 4. Why is this temperature the same for every pressure?

# %% [markdown] answer
# 1. Translation: $q_\text{trans} \propto V = N k_\mathrm{B}T/p$. Rotation and
#    vibration are internal motions and do not depend on the volume.
# 2. $G - N\varepsilon_\text{el}$ is 0.43, 6.17 and 11.91 kJ/mol: $N k_\mathrm{B} T \ln 10 = 5.74$ kJ/mol per
#    decade. For a reaction that changes the number of molecules by one, a decade of
#    pressure is a decade of $K$.
# 3. At about 700 K ($-1.1$ kJ/mol; $-0.6$ at 600 K, $-3.8$ at 1000 K), when $T$
#    reaches about a third of $\Theta_\text{vib}$ of the bend.
# 4. $q_\text{vib}$ depends only on $T$ and $\Theta_\text{vib}$, not on the volume;
#    pressure changes only the translational bar.

# %% [markdown]
# ## Symmetry, shape and mass
#
# ### Exercise · Symmetry number
#
# Benzene has $\sigma = 12$. An optimisation that ends slightly off the symmetric
# structure can make a program assign a lower point group and hence a smaller
# $\sigma$. The next cell computes benzene and prints its point group and $\sigma$.

# %%
benzene = tl.Molecule.from_smiles("c1ccccc1", name="benzene")
benzene_result = tl.optfreq(benzene)
print("point group:", benzene_result.molecule.point_group(), " σ =", benzene_result.molecule.symmetry_number)

# %% [markdown]
# Evaluate the thermochemistry once more with $\sigma = 1$, using the option `sigma`
# of `tl.thermochemistry`, and compute how $H$, $S$ and $G$ change ("$\sigma = 1$"
# minus "correct $\sigma$"). The first difference is written out. Compare $\Delta G$
# with $-N k_\mathrm{B} T \ln 12$.
#
# An option is written as `name=value` in the parentheses, after the input and
# separated from it by a comma. A question mark after a function shows its
# description and all its options: add an empty cell with the button `+` in the
# toolbar and run `tl.thermochemistry?` in it.

# %%
benzene_thermo = tl.thermochemistry(benzene_result)  # σ from the point group
# HINT: The help of `tl.thermochemistry` shows the option `T=500` as an example; `sigma` is written in the same way, after `benzene_result`.
# HINT: The differences follow the pattern of `dH_sigma`, with `.S` and `.G` instead of `.H`.
benzene_sigma1 = tl.thermochemistry(benzene_result, sigma=1)  # BLANK
dH_sigma = benzene_sigma1.H - benzene_thermo.H
dS_sigma = benzene_sigma1.S - benzene_thermo.S  # BLANK
dG_sigma = benzene_sigma1.G - benzene_thermo.G  # BLANK
minus_NkT_ln12 = -N_A * K_B * 298.15 * np.log(12) / 1000  # kJ/mol

print(f"ΔH = {dH_sigma:.2f} kJ/mol")
print(f"ΔS = {dS_sigma:.2f} J/(mol K)")
print(f"ΔG = {dG_sigma:.2f} kJ/mol")
print(f"−N k_B T ln 12 = {minus_NkT_ln12:.2f} kJ/mol")

# %% [markdown]
# $\sigma$ enters only $q_\text{rot}$: $H$ stays, $S$ grows by $N k_\mathrm{B}\ln 12$
# and $G$ falls by $N k_\mathrm{B} T\ln 12$.
#
# The **error budget** collects the effect of each assumption you examine on $G$. It
# starts with this line and grows with every part. Each entry reads "X instead of Y"
# and gives $G(X) - G(Y)$: the change of $G$, or of a reaction's $\Delta G$, caused
# by the approximation X. The factor in $K$ is the factor by which this change raises
# or lowers an equilibrium constant.

# %%
tl.budget.add("symmetry number: σ = 1 instead of 12", dG_sigma, "benzene", "exact: −N k_B T ln σ", part=1)
tl.budget.table()

# %% [markdown]
# ### Exercise · A linear molecule
#
# Compute CO₂ in the same three steps as water: molecule, `tl.optfreq`,
# `tl.thermochemistry`. Its SMILES is `"O=C=O"` (two double bonds). The 3D view at the
# end of the cell lets you check the structure: a wrong SMILES gives a different
# molecule.

# %%
# HINT: Follow the cells for water at the top of this notebook: `tl.Molecule.from_smiles`, then `tl.optfreq`, then `tl.thermochemistry`, each applied to the result of the previous line.
# HINT: Give the molecule a name with `name="CO2"`, as for water. The second line works on `co2`, the third on `co2_result`.
co2 = tl.Molecule.from_smiles("O=C=O", name="CO2")  # BLANK
co2_result = tl.optfreq(co2)  # BLANK
co2_thermo = tl.thermochemistry(co2_result)  # BLANK

print("shape:", co2_result.molecule.shape, " point group:", co2_result.molecule.point_group())
print("wavenumbers / cm⁻¹:", np.round(co2_result.frequencies, 1))
viz.view(co2_result)

# %% [markdown]
# The tables of CO₂ and water:

# %%
co2_table = co2_thermo.table()
co2_table

# %%
water_table

# %% [markdown]
# **Questions.** How many vibrational modes does CO₂ have, and which of them have the
# same wavenumber? Compare the rows *rotation* of the two tables: why is $H$ smaller
# for CO₂?

# %% [markdown] answer
# A linear molecule has $3n - 5 = 4$ modes; the bend appears twice with the same
# wavenumber (a degenerate pair). A linear molecule has two rotational degrees of
# freedom instead of three, so the rotational energy is $N k_\mathrm{B}T$
# (2.48 kJ/mol) instead of $\tfrac32 N k_\mathrm{B}T$ (3.72 kJ/mol). The soft bend
# (about 600 cm⁻¹) already carries a few J/(mol K) of vibrational entropy; the
# stiffer modes of water carry almost none.

# %% [markdown]
# ### Exercise · Isotopes
#
# Replace both hydrogen atoms of water by deuterium (mass 2.0141 u). The potential
# energy surface, and with it the Hessian, stays the same; only the masses change.
# The next cell computes the wavenumbers of D₂O at the geometry of water.
# `with_masses` takes the atom numbers (counted from 0) with their new masses in
# curly braces, `{1: 2.014102, 2: 2.014102}`, and gives the copy a new name.

# %%
d2o_molecule = water_result.molecule.with_masses({1: 2.014102, 2: 2.014102}, name="D2O")  # atoms 1 and 2 are H
d2o_result = tl.frequencies(d2o_molecule)  # same geometry, new masses
print("wavenumbers / cm⁻¹:", np.round(d2o_result.frequencies, 1))

# %% [markdown]
# Compute the thermochemistry of D₂O and its difference from water. Two results can
# be subtracted: `d2o_thermo - water_thermo` is a table in which each number of the
# water table is subtracted from the corresponding number of the D₂O table. The
# difference shows which contributions change.

# %%
# HINT: The first line follows `water_thermo` above, applied to `d2o_result`.
# HINT: The second line is the subtraction from the text, written with the two thermochemistry results.
d2o_thermo = tl.thermochemistry(d2o_result)  # BLANK
isotope_difference = d2o_thermo - water_thermo  # BLANK

print(f"zero-point energy: H₂O {water_thermo.ZPE:.1f} kJ/mol, D₂O {d2o_thermo.ZPE:.1f} kJ/mol")
isotope_difference

# %% [markdown]
# **Question.** Which contributions change, and in which direction?

# %% [markdown] answer
# All three motions respond. The larger mass shortens $\Lambda$ and raises
# $S_\text{trans}$; the larger moments of inertia raise $q_\text{rot}$ and
# $S_\text{rot}$. The wavenumbers fall ($\tilde\nu \propto 1/\sqrt{\mu}$), which
# lowers the zero-point energy by about 14 kJ/mol. The zero-point energy dominates
# the change of $G$: this is the origin of equilibrium isotope effects.

# %% [markdown]
# ### Exercise · Your molecule (optional)
#
# Pick a small molecule from the box *SMILES* at the end of Part 0, run the chain,
# and compare the entropy with the tabulated value. Tabulated standard entropies in
# J/(mol K): C₂H₄ (`C=C`) 219.3, HCN (`C#N`) 201.8. Change the first two lines for
# another molecule.

# %%
my_smiles = "C=C"  # ethene
my_tabulated = 219.3  # J/(mol K)

# HINT: The same three steps as for CO₂, with `my_smiles` in place of the SMILES string.
my_molecule = tl.Molecule.from_smiles(my_smiles)  # BLANK
my_result = tl.optfreq(my_molecule)  # BLANK
my_thermo = tl.thermochemistry(my_result)  # BLANK

print("point group:", my_result.molecule.point_group(), " σ =", my_result.molecule.symmetry_number)
print(f"S = {my_thermo.S:.1f} J/(mol K), tabulated {my_tabulated} J/(mol K)")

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
# - A wrong symmetry number changes $G$ by $N k_\mathrm{B}T\ln\sigma$, about 6 kJ/mol for benzene.
#
# **Question.** The entropies above agree with tabulated values although the method is
# cheap. Which of the quantities in the table would you trust least for comparing
# two different molecules, and why?

# %% [markdown] answer
# The electronic energy. $S$ and the thermal contributions need only masses,
# geometry and wavenumbers, which GFN2-xTB gives well enough. The difference of
# $\varepsilon_\text{el}$ between molecules is a reaction energy, and there a
# semiempirical method can err by tens of kJ/mol. Part 2 compares it with density
# functional and coupled-cluster theory.

# %% [markdown]
# ## Going further (open)
#
# For those who are done early. No prescribed path; pick what interests you.
#
# - **When does the classical rotor fail?** For H₂, $\Theta_\text{rot} \approx 85$ K. Compare the classical $q_\text{rot} = T/(\sigma\Theta_\text{rot})$ with the direct sum $\sum_J (2J+1)\,e^{-J(J+1)\Theta_\text{rot}/T}$ (divided by $\sigma$) between 20 and 500 K. From which temperature on do they agree within 1 %? What does that mean for the entropy of H₂ at 77 K?
# - **A heat capacity curve.** Compute $C_p$ of water vapour from 100 to 3000 K (`tl.thermochemistry(water_result, T=...).Cp`) and identify the plateaus and steps. Measured at 298 K: 33.6 J/(mol K). Where does the model have to fail at high temperature, and why?
# - **Entropy and size.** For a homologous series of your choice (alkanes `C`, `CC`, `CCC`, …; or the halomethanes), plot $S$ against the number of atoms and separate the contributions. Which contribution grows fastest? Why are your values for the longer chains too low?
# - **Isotope fractionation.** Compute $K$ of $\mathrm{H_2O + HD \rightleftharpoons HDO + H_2}$ at 300 K. Which contribution decides the direction, and where does the symmetry number enter?

# %% [markdown] answer: Notes on these questions
# Rotor: agreement within 1 % needs $T$ of several $\Theta_\text{rot}$; at 77 K the
# classical formula is poor for H₂ (and nuclear spin statistics, ortho and para
# hydrogen, matter in addition). Heat capacity: translation and rotation give
# $4\,N k_\mathrm{B}$ at 298 K (33.3 J/(mol K)); the bend adds the small rest, the
# stretches switch on above 1000 K; the harmonic model ignores anharmonicity and
# dissociation. Series: vibrations grow fastest; flexible chains have several
# conformers and soft torsions (Parts 4 and 5). Isotopes: the zero-point energy
# decides; $\sigma$ changes from 2 to 1 for both HDO and HD.
