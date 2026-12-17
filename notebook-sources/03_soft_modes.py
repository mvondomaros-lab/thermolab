# %% [markdown]
# # Part 3: Weakly bound complexes
#
# *If something breaks: Kernel → Restart Kernel and Run up to Selected Cell (see
# "If something breaks" in [Part 0](00_start.ipynb)).*
#
# **Goal.** Compute the binding free energy of the host-guest complex from the lecture, compare it
# with the measurement, and decide how far to trust it. After this part you can
#
# - split a binding free energy into contributions and find the doubtful ones,
# - judge a model by its assumptions and by independent tests,
# - say how the model of the soft vibrations changes the free energy of a weakly bound complex.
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
# water. Measured: $\Delta G = -21$ kJ/mol, with every species at 1 mol/L. The formulas of Part 1
# use another concentration: that of an ideal gas at 1 bar, 0.040 mol/L. Dilution makes
# binding harder, and at this concentration the same measurement reads
#
# $$\Delta G = -13\ \text{kJ/mol}.$$
#
# (Part 6 calculates the 8 kJ/mol.) Every $\Delta G$ of host and guest in this part is for **water**;
# "1 bar" only states the concentration. Only two small test complexes in the middle of the part are in
# the gas phase. In the lecture you saw a published
# calculation. Now it is your turn.

# %% [markdown]
# So far every calculation started from a SMILES. That works here too, but the complex has 84 atoms,
# and the search for its structure keeps the hub busy for several minutes. Host, guest and complex
# have therefore been computed beforehand, with GFN2-xTB in a continuum model of water: a
# medium with the permittivity of water surrounds the molecule (more in Part 6). The electronic energy
# then includes the solvation. `tl.reference.load` reads the results.

# %%
host_result = tl.reference.load("CBPQT", level="gfn2-xtb", solvent="water")
guest_result = tl.reference.load("bromobenzene", level="gfn2-xtb", solvent="water")
complex_result = tl.reference.load("bromobenzene@CBPQT", level="gfn2-xtb", solvent="water")
viz.view({"complex": complex_result, "host": host_result, "guest": guest_result})

# %% [markdown] answer: Under the hood: from the SMILES to the complex
# The host is a ring of two bipyridinium units, joined by two benzene rings with CH₂ groups:
#
# ```python
# host = tl.Molecule.from_smiles(
#     "C1c2ccc(cc2)C[n+]2ccc(cc2)-c2cc[n+](cc2)"  # two lines, one SMILES
#     "Cc2ccc(cc2)C[n+]2ccc(cc2)-c2cc[n+]1cc2",
#     name="CBPQT",
# )
# guest = tl.Molecule.from_smiles("Brc1ccccc1", name="bromobenzene")
#
# my_host = tl.optfreq(host, solvent="water")
# my_guest = tl.optfreq(guest, solvent="water")
# my_complex = tl.optfreq(tl.dock(my_host, my_guest, solvent="water"), solvent="water")
# ```
#
# `tl.dock` places the guest near the host in 24 random ways and optimises each (more about it
# below). The stored complex was made in a slightly different way: the guest was put into the ring in
# eight orientations, and the best one was optimised. Does it matter? That is the last
# question of *Going further*.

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
print(f"ΔG = {hg_harmonic.dG:.1f} kJ/mol, measured -13 kJ/mol")

# %% [markdown]
# Only 2 kJ/mol from the measurement, with the fastest method and the simplest model. **Case closed?**
#
# ### Exercise: Too good to be true?
#
# In Part 2 the same method missed a reaction by 230 kJ/mol. A good detective does not only ask
# whether the sum is right, but also how it came about:
#
# 1. Compute the binding energy, `.dE` (it includes the solvation).
# 2. Compute the thermal contribution $\Delta G - \Delta E$.
# 3. Look at the bars of the picture and at the number of soft modes.

# %%
# HINT: The binding energy is `hg_harmonic.dE`.
# HINT: The thermal contribution is everything except the binding energy: `hg_harmonic.dG` minus `hg_harmonic.dE`.
binding = hg_harmonic.dE  # BLANK
thermal = hg_harmonic.dG - hg_harmonic.dE  # BLANK

print(f"binding energy:       {binding:6.1f} kJ/mol")
print(f"thermal contribution: {thermal:6.1f} kJ/mol")
print("modes of the complex below 100 cm⁻¹:", np.sum(complex_result.frequencies < 100))
viz.contributions(hg_harmonic);

# %% [markdown]
# **Question.** Two large numbers nearly cancel. Which parts of them do you trust, and which are
# suspects?

# %% [markdown] answer
# Translation (+47) and rotation (+28) are innocent: they need only masses and geometry. Two suspects
# remain:
#
# - **The vibrations.** The complex has 18 modes below 100 cm⁻¹, the host alone 13. Are they really harmonic?
# - **The binding energy.** In Part 2 the fast method failed for a reaction that breaks strong bonds. Here no bond
#   breaks, which is easier, but the host carries four charges. It needs a test.

# %% [markdown]
# ## The first suspect: soft vibrations
#
# Look at the softest vibrations of the complex.
#
# **Question.** In which of them does the guest move, and in which the ring?

# %%
viz.modes(complex_result)

# %% [markdown] answer
# In modes 0 to 2 the guest slides and turns as a whole inside the ring; from mode 3 on it is mainly
# the ring that bends.

# %% [markdown]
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
# At about 92 cm⁻¹. A heavier group that rotates freely can have more entropy than a methyl group,
# but its entropy is still finite. The harmonic entropy has no limit. Every further halving of the
# wavenumber adds $N k_\mathrm{B}\ln 2 = 5.8$ J/(mol K) and lowers $G$ by $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol. The
# lowest mode of the complex lies at 7 cm⁻¹.

# %% [markdown]
# ## Two repairs
#
# Soft modes are rarely harmonic vibrations: they are hindered rotations and other
# large-amplitude motions, whose entropy stays finite. Models that correct for this are called
# *quasi-RRHO*. Two common repairs change the entropy of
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
# Before the repairs go back to the host, try them on two simple complexes, this time in the gas
# phase, without any water. Two nonlinear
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
viz.view(acid_dimer_result)

# %% [markdown]
# The dashed lines are the hydrogen bonds. The slider shows the six new vibrations, without the dashed
# lines: the molecules move against each other, and every motion bends or stretches both hydrogen
# bonds.

# %%
viz.modes(acid_dimer_result)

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
viz.modes(stack_result)

# %% [markdown]
# The rings slide and turn on each other almost freely. All wavenumbers are positive, so the
# structure is a minimum. A negative number in this list would stand for an imaginary
# wavenumber: the energy then falls along the mode, and the structure is a saddle point (Part 8).
#
# The lowest mode of the stack lies near 6 cm⁻¹. **Estimate its entropy** in the harmonic model at
# 298 K, in J/(mol K). Start from the result of your hunt: a mode at 92 cm⁻¹ contributes
# 15.1 J/(mol K).

# %%
my_estimate = None  # J/(mol K)
S_softest = thermo.oscillator_entropy(stack_result.frequencies[0], T) * N_A
tl.estimate("entropy of the 6 cm⁻¹ mode", my_estimate, S_softest, "J/(mol K)")

# %% [markdown] answer: How to estimate it
# Every halving of the wavenumber adds $N k_\mathrm{B}\ln 2 = 5.8$ J/(mol K). From 92 to 6 cm⁻¹ the
# wavenumber is halved about four times (92, 46, 23, 11.5, 5.75), so
# $S \approx 15.1 + 4 \times 5.8 = 38$ J/(mol K): almost the rotational entropy of water, in one
# mode.

# %% [markdown]
# ### Exercise: Is the complex stable in the gas at 1 bar?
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
# ### Up to which temperature?
#
# Cooling favours the complex. **Find the temperature** up to which the ring stack is stable at
# 1 bar: change `T_try` and run the cell again until $\Delta G = 0$, first with Grimme's model, then
# with the harmonic one. How far apart are the two temperatures? (Truhlar's model is printed for
# comparison.)

# %%
T_try = 300.0  # K: change this value and run the cell again

for model in ["harmonic", "grimme", "truhlar"]:
    dG_try = association(benzene_result, c6f6_result, stack_result, vib=model, T=T_try).dG
    print(f"T = {T_try:.0f} K, {model:9s} ΔG = {dG_try:5.1f} kJ/mol")

# %% [markdown] answer
# About 225 K with Grimme's model and 350 K with the harmonic one: 125 K apart. Truhlar's model gives
# 185 K. Between 185 and 350 K the treatment of a few soft modes decides whether the complex exists.

# %% [markdown]
# ## Back to the host
#
# Back to the complex in water.
#
# ### Exercise: The repair
#
# Use a better model for the soft modes of the host-guest complex. Compute it again with your
# function `host_guest`:
#
# 1. with Grimme's model,
# 2. with Truhlar's model.
#
# Before you run the cell, decide: will the repair move $\Delta G$ towards the measured −13 kJ/mol or
# away from it?

# %%
# HINT: `host_guest` takes the name of the model: `"grimme"` or `"truhlar"`.
# HINT: The lines are `hg_grimme = host_guest("grimme")` and the same with `"truhlar"`.
hg_grimme = host_guest("grimme")  # BLANK
hg_truhlar = host_guest("truhlar")  # BLANK

for name, reaction in [("harmonic", hg_harmonic), ("grimme", hg_grimme), ("truhlar", hg_truhlar)]:
    print(f"{name:9s} thermal contribution {reaction.dG - reaction.dE:5.1f} kJ/mol, ΔG = {reaction.dG:5.1f} kJ/mol")

# %% [markdown]
# **Question.** Compare the three results with the measured −13 kJ/mol. Were the repairs a mistake?

# %% [markdown] answer
# The better models have made the result *worse*, but they were no mistake. In the harmonic model the entropy of a soft mode grows without limit, but a guest in a ring
# has only limited room. This weakness does not disappear because the sum fits. If a better model
# moves the result away from the measurement, a second error is probably hiding, with the opposite
# sign. The two had cancelled each other.

# %% [markdown]
# ## The second suspect: the binding energy
#
# The test: let the fast method compare two structures. In one the guest sits in the ring, in the
# other it only touches the outside. Look at both.
#
# **Question.** Which one should have the lower energy?

# %%
outside_result = tl.reference.load("bromobenzene outside CBPQT", level="gfn2-xtb", solvent="water")
viz.view({"inside": complex_result, "outside": outside_result})

# %%
dE_outside = (outside_result.energy - complex_result.energy) * HARTREE_KJ_PER_MOL
print(f"GFN2-xTB: moving the guest out of the ring costs {dE_outside:.1f} kJ/mol")

# %% [markdown] answer: What does this say about the fast method?
# It costs nothing at all! Inside, the guest touches the ring on all sides; that should be worth
# something. In density functional theory (r²SCAN-3c) the same step costs 76 kJ/mol. The second
# suspect is caught.

# %% [markdown]
# ### Exercise: A better energy
#
# As in Part 2, keep the cheap frequencies and exchange the electronic energy. We have optimised host,
# guest and complex with density functional theory, on the Marburg computing cluster:
# about two hours on 16 cores. As before, the molecules are in a continuum model of water. For
# DFT there are two good ones, SMD and COSMO-RS. We have run both.
#
# The function `host_guest_dft(vib, water)` uses these energies. Complete it, following the line for
# the host:
#
# 1. the thermochemistry of the guest with its DFT energy,
# 2. the thermochemistry of the complex with its DFT energy.

# %%
# HINT: Each line takes the GFN2-xTB result of the molecule and, with `energy=`, the DFT energy, for example `guest_dft.energy`.
# HINT: The names that the last line of the function expects are `guest_thermo` and `complex_thermo`.
def host_guest_dft(vib, water):
    """Like host_guest, with DFT energies; water is "smd" or "cosmo-rs"."""
    host_dft = tl.reference.load("CBPQT", level="r2scan-3c/" + water, solvent="water")
    guest_dft = tl.reference.load("bromobenzene", level="r2scan-3c/" + water, solvent="water")
    complex_dft = tl.reference.load("bromobenzene@CBPQT", level="r2scan-3c/" + water, solvent="water")

    host_thermo = tl.thermochemistry(host_result, energy=host_dft.energy, vib=vib)
    guest_thermo = tl.thermochemistry(guest_result, energy=guest_dft.energy, vib=vib)  # BLANK
    complex_thermo = tl.thermochemistry(complex_result, energy=complex_dft.energy, vib=vib)  # BLANK
    return tl.Reaction("H + G -> C", {"H": host_thermo, "G": guest_thermo, "C": complex_thermo})


dft_smd = host_guest_dft("grimme", "smd")
dft_cosmors = host_guest_dft("grimme", "cosmo-rs")
print(f"binding energy: {hg_grimme.dE:.0f} (GFN2-xTB), {dft_smd.dE:.0f} (DFT, SMD), {dft_cosmors.dE:.0f} kJ/mol (DFT, COSMO-RS)")

# %% [markdown] answer: Under the hood: the DFT calculations
# The 76 kJ/mol come from the GFN2-xTB structures, with the water model SMD. For the binding energy,
# DFT optimised the structures itself and moved the guest by 1 Å, to the centre of the ring. The
# frequencies still belong to the GFN2-xTB structures: a further approximation.
#
# The program is ORCA. The input for the structure of the complex:
#
# ```
# ! r2SCAN-3c TightSCF Opt SMD(water)
# %pal nprocs 16 end
# * xyz 4 1
# ...84 atoms, starting from the GFN2-xTB structure...
# *
# ```
#
# At the new structure, two more calculations give the energy without water (`! r2SCAN-3c`) and the
# solvation energy of COSMO-RS (`! COSMORS(water)`). They split the binding energy in water into
# two parts, in kJ/mol:
#
# | | binding without water | effect of water | binding in water |
# |---|---|---|---|
# | SMD | −92 | +13 | −79 |
# | COSMO-RS | −92 | +19 | −73 |
#
# Water weakens the binding, because ring and guest have to give up
# water. The two models disagree about how much. Both are least certain for highly charged molecules
# such as this host; COSMO-RS in ORCA was fitted to neutral ones.

# %% [markdown]
# DFT binds the guest 14 to 21 kJ/mol more strongly than the fast method. Now combine everything: three
# energies, three models of the vibrations, nine results. The grey band is the measurement ± 4 kJ/mol
# (1 kcal/mol), a common error estimate. You do not need to understand the code.

# %%
models_vib = ["harmonic", "grimme", "truhlar"]
results = {
    "GFN2-xTB": [host_guest(vib).dG for vib in models_vib],
    "DFT, COSMO-RS": [host_guest_dft(vib, "cosmo-rs").dG for vib in models_vib],
    "DFT, SMD": [host_guest_dft(vib, "smd").dG for vib in models_vib],
}
fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
ax.axhspan(-17, -9, color="0.88")
ax.axhline(-13, color="0.5", lw=0.8)
for marker, (name, values) in zip("osD", results.items()):
    ax.plot(models_vib, values, marker, ms=8, label=name)
    print(f"{name:14s}", "  ".join(f"{vib} {value:6.1f}" for vib, value in zip(models_vib, values)))
ax.margins(x=0.2)
ax.set_ylabel("ΔG / kJ mol$^{-1}$")
ax.legend(frameon=False, loc="lower right");

# %% [markdown]
# **Question.** Four of the nine results hit the band. What would you report, and why?

# %% [markdown] answer
# Choose by what you know about the models, not by the distance to the grey band:
#
# - The harmonic column is out: its entropy grows without limit for the softest modes. With it goes the −11 that looked so good.
# - The GFN2-xTB row is out: it cannot tell inside from outside.
#
# Four results remain, from −21 to −10 kJ/mol, and nothing in this notebook decides between them. The
# honest answer is the range: **about −16 ± 5 kJ/mol**. (The true uncertainty is larger, because all
# four share the same density functional and the same frequencies.) The measurement lies inside. To
# pick COSMO-RS now *because* it comes closer would repeat the mistake of the beginning: trusting a
# number because it fits.

# %% [markdown] answer: And the published calculation from the lecture?
# It used the same density functional, COSMO-RS from another program and a correction like Grimme's. Its
# −23 kJ/mol at 1 mol/L are −15 at 1 bar, like your −14.7. (Its solvation, +11
# instead of your +19, already contains the 8 kJ/mol between 1 bar and 1 mol/L.) That is the same recipe cooked twice, not a
# proof that the recipe is right. The authors say so themselves: such sums are usually better than
# their parts because of "fortuitous error cancellation".
#
# Source: M. Bursch, J.-M. Mewes, A. Hansen, S. Grimme, *Angew. Chem. Int. Ed.* **2022**, 61, e202205735.

# %%
tl.budget.add("soft modes: harmonic instead of Grimme", hg_harmonic.dG - hg_grimme.dG)
tl.budget.add("soft modes: Truhlar instead of Grimme", hg_truhlar.dG - hg_grimme.dG)
tl.budget.add("energy and water: GFN2-xTB instead of DFT", hg_grimme.dG - dft_cosmors.dG)
tl.budget.add("water: SMD instead of COSMO-RS", dft_smd.dG - dft_cosmors.dG)
tl.budget.plot(title="bromobenzene in CBPQT⁴⁺");

# %% [markdown]
# ## What to take away
#
# - **A right number is not yet a right calculation.** Two errors can cancel, and repairing only one makes the result worse. Split every result into contributions, above all a good one.
# - Judge a model by its assumptions and by independent tests, not by the answer you hoped for. If several models survive, report the range.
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

# %% [markdown]
# ### The free energy printed by the program
#
# Programs print a free energy of their own, with one model and defaults chosen by the program.
# `stack_result.extra["program_thermo"]` shows what xtb printed for the ring stack. Which model did
# xtb use? Reproduce its $G - N\varepsilon_\text{el}$ with `tl.thermochemistry`.

# %% [markdown] answer: Notes: The free energy printed by the program
# **Start.** The entry names the pressure, 101325 Pa (1 atm), and Grimme's model with
# $\tilde\nu_0 = 50$ cm⁻¹:
#
# ```python
# printed = stack_result.extra["program_thermo"]
# print(printed)
# print(printed["G - E / Eh"] * HARTREE_KJ_PER_MOL)
# print(tl.thermochemistry(stack_result).G_thermal)
# print(tl.thermochemistry(stack_result, p=101325.0, vib="grimme", cutoff=50.0).G_thermal)
# ```
#
# **Result.** $G - N\varepsilon_\text{el}$ in kJ/mol: xtb 267.0, harmonic at 1 bar 256.0, with the
# options of xtb 267.0.
#
# **Explanation.** xtb applies this model without being asked. A free energy copied from one program
# and compared with one from another mixes two models.

# %% [markdown]
# ### From the SMILES to the complex
#
# Compute host, guest and complex yourself, with the code under *Under the hood: from the SMILES to
# the complex* (several minutes; only the first run takes time). Is the energy that of the stored
# complex? And the structure? Look at both with `viz.view`.

# %% [markdown] answer: Notes: From the SMILES to the complex
# **Start.** With the code of the dropdown, then
#
# ```python
# print((my_complex.energy - complex_result.energy) * HARTREE_KJ_PER_MOL)
# viz.view({"stored": complex_result, "mine": my_complex})
# association(my_host, my_guest, my_complex, vib="harmonic").dG
# ```
#
# Another search: `tl.dock(my_host, my_guest, solvent="water", seed=2)`.
#
# **Result.** The energies agree within 1 kJ/mol, but the guest usually sits *outside* the ring: in
# seven of eight searches. In kJ/mol, with the energy relative to the stored complex:
#
# | Complex | guest | energy | harmonic $\Delta G$ | Grimme | Truhlar |
# |---|---|---|---|---|---|
# | stored | inside | 0 | −10.9 | −0.3 | 4.1 |
# | `seed=1` | outside | −0.3 | −21.8 | −5.5 | 2.5 |
# | `seed=2` | inside | −0.1 | −0.4 (one imaginary mode left out) | 5.2 | 6.1 |
#
# **Explanation.** GFN2-xTB cannot tell the two places apart, so the search finds the outside more
# often: there is more room. DFT can: at the GFN2-xTB structures (with SMD) the binding energy is −64 kJ/mol
# inside and +11 kJ/mol outside. An energy that looks
# right does not prove that the structure is right. Look at it.
