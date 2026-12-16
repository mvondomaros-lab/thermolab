# %% [markdown]
# # Part 3: Weakly bound complexes
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Compute the binding free energy of the host-guest complex from the lecture, find
# out why it disagrees with the measurement, and repair what can be repaired. After this part
# you can
#
# - split a binding free energy into contributions and test each against a reference,
# - say why a better model can give a worse result,
# - decide how far to trust the free energy of a weakly bound complex.
#
# The first cell loads NumPy, matplotlib, ThermoLab with its modules `thermo` (formulas) and
# `viz` (pictures), and constants.

# %%
import matplotlib.pyplot as plt
import numpy as np

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, N_A

T = 298.15  # K

# %% [markdown]
# ## A guest in its host
#
# In the lecture, bromobenzene slipped into the ring-shaped, fourfold charged host CBPQT⁴⁺ in
# water. Measured: $\Delta G = -21$ kJ/mol. The calculation shown in the lecture, with an energy
# from density functional theory, split it as follows (kJ/mol):
#
# | binding energy | solvation | translation | rotation | vibration | sum |
# |---|---|---|---|---|---|
# | −92 | +11 | +44 | +27 | −12 | −23 |
#
# Host, guest and complex (84 atoms) have been computed beforehand with GFN2-xTB in a continuum
# model of water, which includes the solvation in the electronic energy; `tl.reference.load`
# reads them.

# %%
host_result = tl.reference.load("CBPQT", level="gfn2-xtb", solvent="water")
guest_result = tl.reference.load("bromobenzene", level="gfn2-xtb", solvent="water")
complex_result = tl.reference.load("bromobenzene@CBPQT", level="gfn2-xtb", solvent="water")
viz.view(complex_result)

# %% [markdown]
# ### Exercise: The binding free energy
#
# How large is $\Delta G$ of binding in the model of Parts 1 and 2? The function `host_guest(vib)`
# sets up host + guest → complex. The option `vib=` selects the model of the vibrations; for now it
# is the harmonic oscillator. Complete the function, following the line for the host:
#
# 1. the thermochemistry of the guest,
# 2. the thermochemistry of the complex.

# %%
# HINT: Guest and complex follow the line for the host, with `guest_result` and `complex_result`.
# HINT: The names that the last line of the function expects are `guest_thermo` and `complex_thermo`.
def host_guest(vib):
    """Reaction host + guest -> complex with the vibrational model vib."""
    host_thermo = tl.thermochemistry(host_result, vib=vib)
    guest_thermo = tl.thermochemistry(guest_result, vib=vib)  # BLANK
    complex_thermo = tl.thermochemistry(complex_result, vib=vib)  # BLANK
    return tl.Reaction("H + G -> C", {"H": host_thermo, "G": guest_thermo, "C": complex_thermo})


hg_harmonic = host_guest("harmonic")
print(f"ΔG = {hg_harmonic.dG:.1f} kJ/mol, measured -21 kJ/mol")

# %% [markdown]
# Wrong by 10 kJ/mol, a factor of 60 in $K$. Is that the method, or the model?
#
# ### Exercise: The suspects
#
# The table of the lecture splits $\Delta G$ into contributions; each one is a suspect. Compare
# yours with it, one at a time:
#
# 1. Compute the binding energy including solvation, `.dE` (lecture: $-92 + 11 = -81$ kJ/mol).
# 2. Compute the thermal contribution $\Delta G - \Delta E$ (lecture: +59 kJ/mol).
# 3. Compare the bars of the picture with the columns translation, rotation and vibration of the table. The picture shows the zero-point energy as a bar of its own; the lecture counts it with the vibration.

# %%
# HINT: The binding energy is `hg_harmonic.dE`.
# HINT: The thermal contribution is everything except the binding energy: `hg_harmonic.dG` minus `hg_harmonic.dE`.
binding = hg_harmonic.dE  # BLANK
thermal = hg_harmonic.dG - hg_harmonic.dE  # BLANK

print(f"binding energy:       {binding:6.1f} kJ/mol, lecture -81")
print(f"thermal contribution: {thermal:6.1f} kJ/mol, lecture +59")
print("modes of the complex below 100 cm⁻¹:", np.sum(complex_result.frequencies < 100))
viz.contributions(hg_harmonic);

# %% [markdown]
# **Question.** Which suspects are innocent, and which are not?

# %% [markdown] answer
# Translation (+47) and rotation (+28) agree with the lecture (+44, +27): they need only masses
# and geometry. (The lecture counts $\Delta(pV) = -2.5$ kJ/mol with the translation, the picture
# shows it separately.) Two parts do not. The vibrations give about $-24$ kJ/mol (with the zero-point
# energy) instead of $-12$, so the thermal contribution is 11 kJ/mol too favourable. The binding
# energy is 22 kJ/mol too weak. The two errors have opposite signs and partly cancel. The binding
# energy depends on the electronic structure method and the solvation model (Parts 2 and 6), the
# vibrations on the model of the motion.

# %% [markdown]
# One of the errors can be repaired here. It needs a closer look at a single vibration.
#
# ## How much entropy can one vibration contribute?
#
# For a harmonic oscillator with $x = \Theta_\text{vib}/T$
#
# $$\frac{S}{N k_\mathrm{B}} = \frac{x}{e^{x}-1} - \ln\!\left(1-e^{-x}\right)\;\xrightarrow{\;x\ll1\;}\;1 + \ln\frac{T}{\Theta_\text{vib}} .$$
#
# As the wavenumber goes to zero, the entropy grows without bound. A methyl group that rotates
# completely freely against a heavy frame contributes 15.1 J/(mol K) at 298 K, as you saw in the
# lecture. `thermo.oscillator_entropy(nu, T)` evaluates the formula for one mode, per molecule in
# J/K; times `N_A` gives J/(mol K).
#
# **Find the wavenumber** at which one harmonic vibration contributes as much entropy as the free
# methyl rotor: change `nu_try` and run the cell again until the result is 15.1 J/(mol K).

# %%
nu_try = 300.0  # cm⁻¹: change this value and run the cell again

S_mode = thermo.oscillator_entropy(nu_try, T) * N_A
print(f"{nu_try:.0f} cm⁻¹: S = {S_mode:.1f} J/(mol K)")

# %% [markdown] answer
# At about 92 cm⁻¹. Below it, the harmonic model gives one vibration more entropy than a free
# rotation of a methyl group could have. Every further halving of the wavenumber adds
# $N k_\mathrm{B}\ln 2 = 5.8$ J/(mol K) and lowers $G$ by $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol. The
# lowest mode of the complex lies at 7 cm⁻¹.

# %% [markdown]
# ## Two repairs
#
# Soft modes are rarely harmonic vibrations: they are hindered rotations and other
# large-amplitude motions, whose entropy stays finite. Two common repairs change the entropy of
# soft modes and keep their harmonic energy. Both have a parameter, the wavenumber
# $\tilde\nu_0$, usually 100 cm⁻¹.
#
# - **Grimme (2012)** treats a soft mode as a free rotor and a stiff one as an oscillator, with a smooth change around $\tilde\nu_0$.
# - **Truhlar (2011)** treats every mode below $\tilde\nu_0$ as an oscillator with the wavenumber $\tilde\nu_0$.

# %% [markdown] answer: The formulas of the two repairs
# Grimme: the rotor has the moment of inertia $I = h/(8\pi^2 c\tilde\nu)$, limited to an average
# molecular value, and the entropy is $w S_\text{oscillator} + (1-w) S_\text{rotor}$ with
# $w = 1/\left(1 + (\tilde\nu_0/\tilde\nu)^4\right)$. Truhlar: the oscillator entropy is evaluated
# at $\max(\tilde\nu, \tilde\nu_0)$.

# %% [markdown]
# The sliders set $\tilde\nu_0$ (`cutoff`) and the temperature. You do not need to understand the
# code of this cell.

# %%
@viz.sliders(cutoff=(20.0, 300.0, 10.0), T=(100.0, 600.0, 25.0))
def models(cutoff=100.0, T=300.0):
    ax = viz.entropy_models(T=T, cutoff=cutoff)
    ax.set_ylim(0, 45)

# %% [markdown]
# **Question.** A complex has more soft modes than its parts. With which model does it come out least
# stable?

# %% [markdown] answer
# With Truhlar's. Far below $\tilde\nu_0$ it gives the smallest entropy, because every soft mode
# keeps the entropy of a mode at $\tilde\nu_0$. With the harmonic model the complex comes out most
# stable. Above about $2\tilde\nu_0$ all models agree.

# %% [markdown]
# ## Stiff and soft complexes
#
# Before the repairs go back to the host, try them on two simple complexes. Two nonlinear
# molecules have $2\times 6$ translations and rotations; their complex has 6. The six lost motions
# become six new vibrations of the molecules against each other.
#
# `tl.dock(a, b)` searches for a low-energy arrangement of two molecules: it optimises a few dozen
# random placements and returns the best one. The pair is then optimised and its frequencies are
# computed as usual. First formic acid, held by two hydrogen bonds:

# %%
acid = tl.Molecule.from_smiles("OC=O", name="formic acid")
acid_result = tl.optfreq(acid)
acid_dimer_result = tl.optfreq(tl.dock(acid_result, acid_result))
print("six lowest modes of the dimer / cm⁻¹:", np.round(acid_dimer_result.frequencies[:6]))

# %% [markdown] answer: Under the hood: what tl.dock does
# `tl.dock` builds 24 starting structures. In each, the second molecule gets a random orientation
# and approaches the first from a random direction until its closest atom is 2.2 Å away from an atom
# of the first. Each start is then optimised with xtb, as you could do in a terminal:
#
# ```
# xtb start.xyz --opt normal --gfn 2
# ```
#
# `normal` is a looser convergence than the `tight` of `tl.optfreq`: at this stage the starts only
# have to be sorted. ThermoLab removes duplicates (same energy and same rotational constants) and
# returns the structure with the lowest energy. The search is a sample: more starts (`number=48`)
# or another set of them (`seed=2`) can find a lower complex, above all for larger partners.

# %% [markdown]
# Then benzene and hexafluorobenzene, two flat rings that stack on each other:

# %%
benzene_result = tl.optfreq(tl.Molecule.from_smiles("c1ccccc1", name="benzene"))
c6f6_result = tl.optfreq(tl.Molecule.from_smiles("Fc1c(F)c(F)c(F)c(F)c1F", name="hexafluorobenzene"))
stack_result = tl.optfreq(tl.dock(benzene_result, c6f6_result))
print("six lowest modes of the stack / cm⁻¹:", np.round(stack_result.frequencies[:6]))
viz.view(stack_result, mode=0)

# %% [markdown]
# The rings slide and turn on each other almost freely. All wavenumbers are positive, so the
# structure is a minimum. A negative number in this list would stand for an imaginary
# wavenumber: the energy then falls along the mode, and the structure is a saddle point (Part 8).
#
# The lowest mode of the stack lies at 6 cm⁻¹. **Estimate its entropy** in the harmonic model at
# 298 K, in J/(mol K). Two facts help:
#
# - A mode at 92 cm⁻¹ contributes 15.1 J/(mol K) (the result of your hunt).
# - Every halving of the wavenumber adds 5.8 J/(mol K).

# %%
my_estimate = None  # J/(mol K)
S_softest = thermo.oscillator_entropy(stack_result.frequencies[0], T) * N_A
tl.estimate("entropy of the 6 cm⁻¹ mode", my_estimate, S_softest, "J/(mol K)")

# %% [markdown] answer: How to estimate it
# From 92 to 6 cm⁻¹ the wavenumber is halved about four times (92, 46, 23, 11.5, 5.75), so
# $S \approx 15.1 + 4 \times 5.8 = 38$ J/(mol K): almost the rotational entropy of water, in one
# mode.

# %% [markdown]
# ### Exercise: Is the complex stable at 1 bar?
#
# The function `association` sets up the reaction A + B → AB with the model `vib` at the
# temperature `T`. Compute the association free energy of both complexes with Grimme's model,
# `vib="grimme"`. The harmonic lines are written out.

# %%
def association(a, b, ab, vib="harmonic", T=298.15):
    """Reaction A + B -> AB with the vibrational model vib at the temperature T."""
    a_thermo = tl.thermochemistry(a, vib=vib, T=T)
    b_thermo = tl.thermochemistry(b, vib=vib, T=T)
    ab_thermo = tl.thermochemistry(ab, vib=vib, T=T)
    return tl.Reaction("A + B -> AB", {"A": a_thermo, "B": b_thermo, "AB": ab_thermo})


acid_harmonic = association(acid_result, acid_result, acid_dimer_result)
stack_harmonic = association(benzene_result, c6f6_result, stack_result)
# HINT: Copy the two harmonic lines and add the model as the last input of `association`.
# HINT: The model is written `vib="grimme"`, with a comma in front of it.
acid_grimme = association(acid_result, acid_result, acid_dimer_result, vib="grimme")  # BLANK
stack_grimme = association(benzene_result, c6f6_result, stack_result, vib="grimme")  # BLANK

print(f"formic acid: ΔG = {acid_harmonic.dG:5.1f} kJ/mol (harmonic), {acid_grimme.dG:5.1f} kJ/mol (Grimme)")
print(f"ring stack:  ΔG = {stack_harmonic.dG:5.1f} kJ/mol (harmonic), {stack_grimme.dG:5.1f} kJ/mol (Grimme)")

# %% [markdown]
# For formic acid the model changes $\Delta G$ by 1 kJ/mol: the six new modes of the dimer lie at
# 74 cm⁻¹ and above, where the models differ little. For the two rings it changes $\Delta G$ by 13 kJ/mol, more than two powers of ten in $K$,
# and turns the sign: at 298 K and 1 bar the harmonic model says that the complex forms,
# Grimme's model that it does not.
#
# The next cell draws $\Delta G$ against $T$ for the three models; you do not need to
# understand its code.

# %%
temperatures = np.linspace(150, 400, 21)  # K
fig, ax = plt.subplots(figsize=(5.5, 3.4), layout="constrained")
for model in ["harmonic", "grimme", "truhlar"]:
    dG = [association(benzene_result, c6f6_result, stack_result, vib=model, T=t).dG for t in temperatures]
    ax.plot(temperatures, dG, label=model)
ax.axhline(0, color="0.5", lw=0.8)
ax.set_xlabel("T / K")
ax.set_ylabel("ΔG / kJ mol$^{-1}$")
ax.legend(frameon=False);

# %% [markdown]
# **Question.** Up to which temperature is the complex stable at 1 bar?

# %% [markdown] answer
# It depends on the model: up to about 350 K with harmonic vibrations, 225 K with Grimme's model,
# 185 K with Truhlar's. In between, the treatment of a few soft modes decides whether the complex
# exists.

# %% [markdown]
# ## Back to the host
#
# ### Exercise: The repair
#
# Do the repairs bring the host-guest complex closer to the lecture (thermal contribution
# +59 kJ/mol) and to the measurement ($\Delta G = -21$ kJ/mol)? Compute it again with your function
# `host_guest`:
#
# 1. with Grimme's model,
# 2. with Truhlar's model.

# %%
# HINT: `host_guest` takes the name of the model: `"grimme"` or `"truhlar"`.
# HINT: The lines are `hg_grimme = host_guest("grimme")` and the same with `"truhlar"`.
hg_grimme = host_guest("grimme")  # BLANK
hg_truhlar = host_guest("truhlar")  # BLANK

for name, reaction in [("harmonic", hg_harmonic), ("grimme", hg_grimme), ("truhlar", hg_truhlar)]:
    print(f"{name:9s} thermal contribution {reaction.dG - reaction.dE:5.1f} kJ/mol, ΔG = {reaction.dG:5.1f} kJ/mol")

# %% [markdown]
# The repaired thermal contribution agrees with the lecture. But $\Delta G$ is now further from the
# measurement than before.
#
# **Question.** Why does a better model give a worse result?

# %% [markdown] answer
# Because the second culprit is still there: the binding energy is 22 kJ/mol too weak. The harmonic
# model looked better because its error of 11 kJ/mol cancelled half of that error: the right
# direction for the wrong reason.

# %% [markdown]
# The next cell replaces one more contribution by that of the lecture: −81 kJ/mol, from density
# functional theory and a better solvation model, both too expensive for this workshop.

# %%
dG_repaired = -81 + (hg_grimme.dG - hg_grimme.dE)
print(f"both repaired: ΔG = {dG_repaired:.1f} kJ/mol, measured -21 kJ/mol")

# %% [markdown]
# Two errors, two repairs, and the sum of the lecture ($-23$ kJ/mol) is reproduced. How good is the
# agreement with the measurement? Two cautions:
#
# - The lecture's thermal contribution was calculated with a correction of the same kind as Grimme's. The agreement at +59 does not prove that model right, and Truhlar's differs by 4 kJ/mol. Part 4 tests Grimme's model against a measured entropy.
# - Your calculation refers to 1 bar, a binding free energy measured in solution to 1 mol/L. Part 6 shows that this change of the reference state lowers $\Delta G$ of a binding reaction by another 8 kJ/mol.
#
# An agreement within a few kJ/mol is therefore partly luck.

# %%
tl.budget.add(
    "soft modes: harmonic instead of quasi-RRHO (Grimme)", hg_harmonic.dG - hg_grimme.dG,
    "bromobenzene in CBPQT(4+)", part=3,
)
tl.budget.add(
    "soft modes: Truhlar instead of Grimme", hg_truhlar.dG - hg_grimme.dG,
    "bromobenzene in CBPQT(4+)", part=3,
)
tl.budget.plot();

# %% [markdown]
# ## The free energy printed by the program (optional)
#
# Programs print a free energy of their own, with one model and defaults chosen by the program.
# Every `tl.optfreq` result keeps the program's own thermochemistry in
# `.extra["program_thermo"]`. For xtb and the ring stack:

# %%
stack_result.extra["program_thermo"]

# %% [markdown]
# ### Exercise: Reproduce the program's value (optional)
#
# Reproduce xtb's $G - N\varepsilon_\text{el}$ (`.G_thermal`) from the wavenumbers: with the
# pressure and the model that the program names. `p=` takes the pressure in Pa, `cutoff=` the
# wavenumber $\tilde\nu_0$.

# %%
xtb_G_thermal = stack_result.extra["program_thermo"]["G - E / Eh"] * HARTREE_KJ_PER_MOL  # kJ/mol
stack_thermo = tl.thermochemistry(stack_result)  # harmonic, 1 bar

# HINT: The program names the pressure, 101325 Pa, and Grimme's model with 50 1/cm.
# HINT: The options are `p=101325.0`, `vib="grimme"` and `cutoff=50.0`.
stack_xtb_model = tl.thermochemistry(stack_result, p=101325.0, vib="grimme", cutoff=50.0)  # BLANK

print(f"harmonic, 1 bar:        G - Nε_el = {stack_thermo.G_thermal:.2f} kJ/mol")
print(f"Grimme, 50 cm⁻¹, 1 atm: G - Nε_el = {stack_xtb_model.G_thermal:.2f} kJ/mol")
print(f"xtb:                    G - Nε_el = {xtb_G_thermal:.2f} kJ/mol")

# %% [markdown]
# xtb applies this model without being asked. A free energy copied from one program and compared
# with one from another mixes two models.

# %% [markdown]
# ## What to take away
#
# - Split a wrong result into contributions and test each against a reference. Two errors can cancel; repairing one can move the result away from the measurement.
# - Soft modes contribute much entropy in the harmonic model: every halving of a soft wavenumber adds $N k_\mathrm{B}\ln 2$.
# - Association turns six translations and rotations into six vibrations. If they are soft, the model of a few modes can decide whether a complex exists.
# - The repairs limit the entropy of soft modes. The model and its $\tilde\nu_0$ belong to the reported result.
#
# The repairs replace a soft vibration by "something like a rotor" without asking what the motion
# is. Part 4 models one such motion explicitly.

# %% [markdown]
# ## Going further (open)
#
# The questions are independent of each other. Below each one, *Notes* contain a first line of code,
# the result and its explanation.
#
# ### Your own complex
#
# Dock two water molecules (`O`) or two methanol molecules (`CO`) and compute $\Delta G$ of the
# association with the three models. How many modes of the complex lie below 100 cm⁻¹, and at which
# temperature does $\Delta G$ change sign?

# %% [markdown] answer: Notes: Your own complex
# **Start.** As for formic acid:
#
# ```python
# water_result = tl.optfreq(tl.Molecule.from_smiles("O", name="water"))
# water_pair = tl.optfreq(tl.dock(water_result, water_result))
# association(water_result, water_result, water_pair, vib="grimme", T=200).dG
# ```
#
# For the sign change, try temperatures in a loop such as `for t in range(100, 301, 5):`.
#
# **Result.**
#
# | | modes below 100 cm⁻¹ | $\Delta G$ at 298 K / kJ/mol: harmonic, Grimme, Truhlar | $\Delta G = 0$ at |
# |---|---|---|---|
# | water dimer | 0 (lowest 122 cm⁻¹) | 11.8, 12.0, 11.8 | 165 K in all three models |
# | methanol dimer | 3 (27, 52, 61 cm⁻¹) | 15.2, 20.5, 21.3 | 151, 141, 127 K |
#
# **Explanation.** Both dimers are held by one hydrogen bond. At 298 K and 1 bar it does not
# compensate the loss of translational and rotational entropy; the dimers form only below
# 130 to 165 K. The water dimer has no soft mode, so the models agree. The three soft modes of
# the methanol dimer move $\Delta G$ by 6 kJ/mol and the temperature of the sign change by 24 K.
# (Acetic acid, `CC(=O)O`, ends at a structure with two imaginary modes; Part 8 shows how to leave
# such a structure.)

# %% [markdown]
# ### Build your own repair
#
# Write a function for the entropy of a mode in a model of your design (another switching function,
# another cap for the moment of inertia) with `thermo.oscillator_entropy` and
# `thermo.free_rotor_entropy`, and apply it to the ring stack. What would you have to know to decide
# which model is right?

# %% [markdown] answer: Notes: Build your own repair
# **Start.** Grimme's model with another exponent in the switching function; with `4` it gives
# exactly `vib="grimme"`. `H` and `C_CM` come from `thermolab.constants`.
#
# ```python
# def my_entropy(nu, T):
#     w = 1 / (1 + (100 / nu) ** 2)       # Grimme: exponent 4
#     I = H / (8 * np.pi**2 * C_CM * nu)   # rotor with the level spacing of the mode
#     I = I * 1e-44 / (I + 1e-44)          # Grimme's cap
#     return w * thermo.oscillator_entropy(nu, T) + (1 - w) * thermo.free_rotor_entropy(I, T)
# ```
#
# The vibrational entropy changes in the association by that of the stack minus those of the two
# rings. Exchange this part of the harmonic $\Delta G$:
#
# ```python
# def S_vib(result, model):
#     return np.sum(model(result.frequencies, T)) * N_A
#
# def dS_vib(model):
#     return S_vib(stack_result, model) - S_vib(benzene_result, model) - S_vib(c6f6_result, model)
#
# stack_harmonic.dG - T * (dS_vib(my_entropy) - dS_vib(thermo.oscillator_entropy)) / 1000
# ```
#
# **Result.** $\Delta G$ of the ring stack in kJ/mol:
#
# | harmonic | Grimme | exponent 2 | exponent 8 | cap $10^{-45}$ kg m² | cap $10^{-43}$ kg m² |
# |---|---|---|---|---|---|
# | −3.5 | 9.8 | 9.0 | 10.3 | 9.9 | 9.8 |
#
# **Explanation.** The step from oscillator to rotor changes $\Delta G$ by 13 kJ/mol; the shape of
# the switch changes it by about 1 kJ/mol. The cap changes nothing here: the rotor of the 6 cm⁻¹
# mode has $I = 5\times10^{-47}$ kg m², far below the cap, which acts only on modes below about
# 0.03 cm⁻¹. To decide between the models you would need the true energy levels of the soft
# motions, from the potential along each motion (Part 4 does this for one torsion) or from
# molecular dynamics, and a measured $\Delta G$ or $\Delta S$ of association to compare with.

# %% [markdown]
# ### Uncertain wavenumbers
#
# The wavenumbers of soft modes are uncertain. Multiply the modes of the ring stack below 100 cm⁻¹
# by 0.7 and by 1.3 and compute $\Delta G$ with the three models. Which model reacts most? Which
# model reacts most when you change `cutoff=` instead?

# %% [markdown] answer: Notes: Uncertain wavenumbers
# **Start.** The option `frequencies=` gives the complex the changed wavenumbers:
#
# ```python
# nu = stack_result.frequencies.copy()
# nu[nu < 100] *= 0.7
# species = {
#     "A": tl.thermochemistry(benzene_result, vib="truhlar"),
#     "B": tl.thermochemistry(c6f6_result, vib="truhlar"),
#     "AB": tl.thermochemistry(stack_result, frequencies=nu, vib="truhlar"),
# }
# tl.Reaction("A + B -> AB", species).dG
# ```
#
# For the cutoff, give all three molecules the same `cutoff=`.
#
# **Result.** $\Delta G$ in kJ/mol:
#
# | model | × 0.7 | × 1.0 | × 1.3 | $\tilde\nu_0$ = 50 cm⁻¹ | $\tilde\nu_0$ = 200 cm⁻¹ |
# |---|---|---|---|---|---|
# | harmonic | −8.8 | −3.5 | 0.4 | −3.5 | −3.5 |
# | Grimme | 7.5 | 9.8 | 11.4 | 7.4 | 10.3 |
# | Truhlar | 15.4 | 15.5 | 15.5 | 7.3 | 25.3 |
#
# **Explanation.** The wavenumbers move the harmonic $\Delta G$ most. Far below $k_\mathrm{B}T$ the
# entropy of an oscillator grows with $-\ln\tilde\nu$: six soft modes times
# $N k_\mathrm{B}\ln(1/0.7)$ are 17.8 J/(mol K), or 5.3 kJ/mol. The entropy of a free rotor grows
# with $\tfrac12\ln I$, and $I \propto 1/\tilde\nu$, so Grimme's model reacts about half as much. Truhlar's
# model ignores the wavenumbers below $\tilde\nu_0$, but $\tilde\nu_0$ sets the entropy of all six
# modes: the cutoff moves it most.

# %% [markdown]
# ### Two benzene molecules
#
# Dock two benzene molecules and look at the lowest wavenumbers. What does `tl.thermochemistry`
# report, and what does that do to $\Delta G$?

# %% [markdown] answer: Notes: Two benzene molecules
# **Start.** `benzene_pair = tl.optfreq(tl.dock(benzene_result, benzene_result))`, then
# `association(benzene_result, benzene_result, benzene_pair)` for each model.
#
# **Result.** The lowest wavenumbers are −8.2, 5.0 and 30.1 cm⁻¹, and `tl.thermochemistry` warns:
# "1 imaginary mode(s) (8i 1/cm) left out of the vibrational sum: the structure is not a minimum."
# `tl.to_minimum(benzene_pair)` (Part 8) leaves the saddle point; its lowest mode lies at
# 1.4 cm⁻¹. $\Delta G$ in kJ/mol:
#
# | model | imaginary mode left out | after `tl.to_minimum` |
# |---|---|---|
# | harmonic | 10.1 | −0.7 |
# | Grimme | 20.1 | 14.5 |
# | Truhlar | 23.8 | 22.0 |
#
# **Explanation.** On a surface this flat, small remaining forces decide whether the lowest
# wavenumber comes out as 8i or as 1.4 cm⁻¹. Leaving the mode out removes its entropy. At 1.4 cm⁻¹
# the mode contributes 50 J/(mol K) as a harmonic oscillator, 30 with Grimme's and 14 with Truhlar's
# model, which gives every mode below $\tilde\nu_0$ the entropy of a mode at $\tilde\nu_0$. The
# harmonic $\Delta G$ therefore changes by 11 kJ/mol between the two structures, Truhlar's by
# 2 kJ/mol. Your numbers can differ: on this surface repeated runs give lowest wavenumbers between 8i
# and 4 cm⁻¹, and `tl.to_minimum` does not always succeed.
