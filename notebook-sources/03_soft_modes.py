# %% [markdown]
# # Part 3 · Soft modes and quasi-RRHO
#
# **Goal.** Find out where the harmonic oscillator fails, what the common repairs
# do, and how much they change $G$. After this part you can
#
# - explain why modes with $h\nu < k_\mathrm{B}T$ dominate the vibrational entropy,
# - apply the interpolation of Grimme and the frequency raising of Truhlar and state what each assumes,
# - recognise structures that are not minima,
# - quantify the uncertainty that soft modes add to an association free energy.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ipywidgets import interact

import thermolab as tl
from thermolab import thermo, viz
from thermolab.constants import HARTREE_KJ_PER_MOL, N_A, R

T0 = 298.15

# %% [markdown]
# ## 1 · The entropy of one mode
#
# For a harmonic oscillator with $x = \Theta_\text{vib}/T$
#
# $$\frac{S}{N k_\mathrm{B}} = \frac{x}{e^{x}-1} - \ln\!\left(1-e^{-x}\right)\;\xrightarrow{\;x\ll1\;}\;1 + \ln\frac{T}{\Theta_\text{vib}}.$$
#
# The entropy grows without bound as the wavenumber goes to zero.

# %%
for nu in (3000, 1000, 300, 100, 50, 20, 10):
    S = thermo.oscillator_entropy(nu, T0) * N_A
    print(f"{nu:5d} cm⁻¹   S = {S:6.2f} J/(mol K)   -TS = {-T0 * S / 1e3:6.2f} kJ/mol")

# %% [markdown]
# **Exercise.** Confirm the rule of thumb from the exercises: for a soft mode,
# halving the wavenumber lowers $G$ by $N k_\mathrm{B}T\ln 2 = 1.7$ kJ/mol.
# Use `thermo.oscillator_energy` and `thermo.oscillator_entropy` (both per molecule, SI units).

# %%
def mode_G(nu, T=T0):
    """Free energy of one harmonic mode in kJ/mol."""
    # BEGIN SOLUTION
    # HINT: G of one mode is U - T S: thermo.oscillator_energy(nu, T) - T * thermo.oscillator_entropy(nu, T), times N_A / 1e3 for kJ/mol.
    return (thermo.oscillator_energy(nu, T) - T * thermo.oscillator_entropy(nu, T)) * N_A / 1e3
    # END SOLUTION


print(f"G(20) - G(40) = {mode_G(20) - mode_G(40):.2f} kJ/mol;  N k_B T ln 2 = {R * T0 * np.log(2) / 1e3:.2f} kJ/mol")

# %% [markdown]
# A soft mode whose wavenumber is uncertain by a factor of two (12 or 25 cm⁻¹ are
# both plausible outcomes of the same calculation) makes $G$ uncertain by 1.7 kJ/mol.
# Six such modes: 10 kJ/mol.
#
# ## 2 · Two repairs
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
# parameter, the wavenumber $\tilde\nu_0$, usually 100 cm⁻¹.

# %%
@interact(cutoff=(20.0, 300.0, 10.0), T=(100.0, 600.0, 25.0))
def models(cutoff=100.0, T=300.0):
    ax = viz.entropy_models(T=T, cutoff=cutoff)
    ax.set_ylim(0, 45)

# %% [markdown]
# **Questions.**
#
# 1. Where do the models agree, and where does the choice matter?
# 2. Which model gives the lower entropy below $\tilde\nu_0$? What does that imply for a computed association free energy?
# 3. What happens to the difference between the models when you lower $\tilde\nu_0$ to 50 cm⁻¹ (the default of the program xtb)?

# %% [markdown] solution
# **Answers.** (1) Above about $2\tilde\nu_0$ all models coincide; below, they
# spread by several J/(mol K) per mode. (2) Truhlar's raising caps the entropy
# hardest, so complexes with many soft modes come out least stable. (3) Fewer
# modes are affected and the corrections shrink: the parameter is part of the result
# and has to be reported.

# %% [markdown]
# ## 3 · Association creates soft modes
#
# Two nonlinear molecules have $2\times 6$ translations and rotations; their complex
# has 6. The six lost motions become **six new vibrations** of the molecules against
# each other. How soft they are depends on the binding.
#
# ### A stiff complex: the formic acid dimer
#
# `dock` searches for a low-energy arrangement of two molecules: it optimises a
# few dozen random relative placements and returns the best.

# %%
acid = tl.optfreq(tl.Molecule.from_smiles("OC=O", name="formic acid"))
acid_dimer = tl.optfreq(tl.dock(acid, acid))
print(acid_dimer, acid_dimer.molecule.point_group())
viz.view(acid_dimer)

# %%
print("six lowest modes of the dimer / cm⁻¹:", np.round(acid_dimer.frequencies[:6]))
print("lowest modes of the monomer / cm⁻¹:  ", np.round(acid.frequencies[:3]))

# %%
def association(monomer, dimer, **options):
    """Reaction 2 M -> D with the given thermochemistry options."""
    species = {"M": tl.thermochemistry(monomer, **options), "D": tl.thermochemistry(dimer, **options)}
    return tl.Reaction("2 M -> D", species)


rows = {vib: association(acid, acid_dimer, vib=vib) for vib in ("harmonic", "grimme", "truhlar")}
acid_table = pd.DataFrame({vib: [r.dH, r.dS, r.dG] for vib, r in rows.items()}, index=["ΔH / kJ/mol", "ΔS / J/(mol K)", "ΔG / kJ/mol"])
acid_table.round(1)

# %% [markdown]
# Measured for the dimerisation in the gas phase: $\Delta H \approx -60$ kJ/mol and
# $\Delta S \approx -150$ J/(mol K). Two hydrogen bonds make the new modes stiff,
# and the three models agree within 1 kJ/mol.
#
# **Question.** $\Delta S$ is large and negative although six new vibrations appear.
# Use `association(acid, acid_dimer).table()` to see which motions pay for it.

# %%
association(acid, acid_dimer).table().round(1)

# %% [markdown]
# ### A soft complex: the benzene dimer
#
# No hydrogen bonds, only dispersion. Repeat the analysis.

# %%
benzene = tl.optfreq(tl.Molecule.from_smiles("c1ccccc1", name="benzene"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    benzene_dimer = tl.optfreq(tl.dock(benzene, benzene))
print("six lowest modes / cm⁻¹:", np.round(benzene_dimer.frequencies[:6]))
viz.view(benzene_dimer)

# %%
# BEGIN SOLUTION
# HINT: Copy the three lines used for the formic acid dimer and replace acid, acid_dimer by benzene, benzene_dimer. Call the table benzene_table.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rows = {vib: association(benzene, benzene_dimer, vib=vib) for vib in ("harmonic", "grimme", "truhlar")}
benzene_table = pd.DataFrame(
    {vib: [r.dH, r.dS, r.dG] for vib, r in rows.items()}, index=["ΔH / kJ/mol", "ΔS / J/(mol K)", "ΔG / kJ/mol"]
)
# END SOLUTION
benzene_table.round(1)

# %% [markdown]
# The enthalpy is the same in all three columns; the free energy differs by more
# than 10 kJ/mol, two decades in $K$. Look at the modes one by one:

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    th_dimer = tl.thermochemistry(benzene_dimer, vib="grimme")
th_dimer.modes().head(8).round(2)

# %%
ax = viz.entropy_models(marks=benzene_dimer.frequencies[benzene_dimer.frequencies > 0])
ax.set_title("modes of the benzene dimer on the harmonic curve");

# %% [markdown]
# ### A structure that is not a minimum
#
# Evaluating the benzene dimer raises a warning. Read it:

# %%
tl.thermochemistry(benzene_dimer);

# %% [markdown]
# A mode with imaginary wavenumber means negative curvature: along this
# direction the energy goes down, the structure is a saddle point, and the mode
# has no partition function. thermolab leaves it out and tells you; some programs
# leave it out silently, others treat it as a real mode.
#
# Tiny imaginary wavenumbers (a few cm⁻¹) on a flat surface are usually
# numerical noise of the optimisation. A large one is a genuine saddle point.
# Planar ammonia is one:

# %%
angles = np.radians([90, 210, 330])
planar = tl.Molecule(("N", "H", "H", "H"), [[0, 0, 0]] + [[np.cos(a), np.sin(a), 0] for a in angles], name="planar NH3")
saddle = tl.optfreq(planar)
print(saddle.molecule.point_group(), np.round(saddle.frequencies))
viz.view(saddle, mode=0)

# %% [markdown]
# **Exercise.** The imaginary mode shows the way downhill. Displace the planar
# structure along it (`saddle.modes[0]` holds the displacement of every atom),
# optimise again, and compare the energies. What is the height of the inversion
# barrier of ammonia in this model? (Measured: 24 kJ/mol.)

# %%
# BEGIN SOLUTION
# HINT: New coordinates: saddle.molecule.coords + 0.3 * saddle.modes[0]; make a molecule with saddle.molecule.with_coords(...), then tl.optfreq. Energies are in Hartree: multiply the difference by tl.constants.HARTREE_KJ_PER_MOL.
displaced = saddle.molecule.with_coords(saddle.molecule.coords + 0.3 * saddle.modes[0]).named("NH3")
minimum = tl.optfreq(displaced)
print(minimum.molecule.point_group(), np.round(minimum.frequencies))
print(f"barrier: {(saddle.energy - minimum.energy) * tl.constants.HARTREE_KJ_PER_MOL:.1f} kJ/mol")
# END SOLUTION

# %% [markdown]
# ## 4 · How robust is the answer?
#
# Two experiments on the benzene dimer.
#
# **(a) The parameter.** Vary $\tilde\nu_0$ and watch $\Delta G$.

# %%
@interact(cutoff=(25.0, 200.0, 25.0))
def cutoff_dependence(cutoff=100.0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for vib in ("harmonic", "grimme", "truhlar"):
            print(f"{vib:9s} ΔG = {association(benzene, benzene_dimer, vib=vib, cutoff=cutoff).dG:6.2f} kJ/mol")

# %% [markdown]
# **(b) The wavenumbers themselves.** Soft modes are numerically delicate. Suppose
# every mode below 100 cm⁻¹ is uncertain by ±30 %. Scale them and recompute.

# %%
def scaled_association(factor, vib):
    """ΔG with the dimer's modes below 100 1/cm multiplied by ``factor``."""
    # BEGIN SOLUTION
    # HINT: Copy benzene_dimer.frequencies, multiply the entries between 0 and 100 by factor, and pass the array as frequencies=... to tl.thermochemistry(benzene_dimer, ...). The monomer stays as it is.
    nu = benzene_dimer.frequencies.copy()
    nu[(nu > 0) & (nu < 100)] *= factor
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dimer = tl.thermochemistry(benzene_dimer, frequencies=nu, vib=vib)
        monomer = tl.thermochemistry(benzene, vib=vib)
    return tl.Reaction("2 M -> D", {"M": monomer, "D": dimer}).dG
    # END SOLUTION


robust = pd.DataFrame(
    {vib: [scaled_association(f, vib) for f in (0.7, 1.0, 1.3)] for vib in ("harmonic", "grimme", "truhlar")},
    index=["× 0.7", "× 1.0", "× 1.3"],
)
robust.round(2)

# %% [markdown]
# The quasi-RRHO models do two things: they shift the result, and they make it
# **less sensitive** to the soft wavenumbers. The second effect is their main merit.
#
# Add both findings to the error budget.

# %%
tl.budget.add(
    "soft modes: harmonic vs quasi-RRHO", benzene_table.loc["ΔG / kJ/mol", "grimme"] - benzene_table.loc["ΔG / kJ/mol", "harmonic"],
    "benzene dimer", "six intermolecular modes",
)
tl.budget.add(
    "soft modes: choice of quasi-RRHO model", benzene_table.loc["ΔG / kJ/mol", "truhlar"] - benzene_table.loc["ΔG / kJ/mol", "grimme"],
    "benzene dimer", "Truhlar vs Grimme, 100 1/cm",
)
tl.budget.table().round(2)

# %% [markdown]
# ## 5 · The example of the lecture: a guest in its host
#
# In the lecture, bromobenzene slipped into the ring-shaped, fourfold charged host
# CBPQT⁴⁺ in water. The numbers there, in kJ/mol: binding energy −92, solvation +11,
# thermal contribution +59, sum −23; measured −21. The thermal part split into
# translation +44, rotation +27 and vibration −12.
#
# Host, guest and complex (84 atoms) are part of the reference data, computed with
# GFN2-xTB in a continuum model of water: ten minutes of computing, so they are
# loaded instead of recomputed.

# %%
stored = dict(level="gfn2-xtb", solvent="water")
host = tl.reference.load("CBPQT", **stored)
guest = tl.reference.load("bromobenzene", **stored)
inclusion = tl.reference.load("bromobenzene@CBPQT", **stored)

binding = (inclusion.energy - host.energy - guest.energy) * HARTREE_KJ_PER_MOL
print(f"binding energy (with solvation): {binding:.1f} kJ/mol")
for label, result in (("host", host), ("guest", guest), ("complex", inclusion)):
    print(f"{label:8s} {len(result.frequencies):3d} modes, {(result.frequencies < 100).sum():2d} below 100 cm⁻¹, lowest {result.frequencies[0]:.0f} cm⁻¹")
viz.view(inclusion)

# %% [markdown]
# **Exercise.** Compute the thermal contribution to the binding free energy,
# $\Delta G - \Delta E$, with the three vibrational models. Collect the three
# numbers in a dictionary `thermal` with the model names as keys.

# %%
# BEGIN SOLUTION
# HINT: For each vib in ("harmonic", "grimme", "truhlar"): build tl.Reaction("H + G -> C", {...}) from tl.thermochemistry(host, vib=vib), the same for guest and inclusion, and store reaction.dG - binding in thermal[vib].
thermal = {}
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for vib in ("harmonic", "grimme", "truhlar"):
        species = {"H": tl.thermochemistry(host, vib=vib), "G": tl.thermochemistry(guest, vib=vib), "C": tl.thermochemistry(inclusion, vib=vib)}
        thermal[vib] = tl.Reaction("H + G -> C", species).dG - binding
# END SOLUTION
for vib, value in thermal.items():
    print(f"{vib:9s} thermal contribution {value:5.1f} kJ/mol,  ΔG = {binding + value:6.1f} kJ/mol")

# %% [markdown]
# The split into the kinds of motion, with Grimme's model: complex minus host minus guest.

# %%
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    parts = [tl.thermochemistry(r, vib="grimme").table() for r in (inclusion, host, guest)]
(parts[0] - parts[1] - parts[2]).round(1)

# %% [markdown]
# **Questions.**
#
# 1. Compare the column $G$ with the numbers of the lecture. Which of the three thermal terms are safe, and which one depends on the model?
# 2. How large is the spread between the three models on the scale of 5.7 kJ/mol? The harmonic model gives the most favourable binding: why?
# 3. The binding energy here is about 20 kJ/mol weaker than in the lecture. Which part of this workshop is responsible for that difference?

# %% [markdown] solution
# **Answers.** (1) Translation (+47) and rotation (+28) reproduce the lecture
# (+44, +27): they follow from masses and geometry alone. The vibrational term
# (−14 with Grimme's model, −12 in the lecture) is the gain from the six new soft
# modes of the guest in the host and changes with the model. (2) The thermal
# contribution is 48, 58 and 63 kJ/mol: a spread of 15 kJ/mol, almost three orders
# of magnitude in $K$. The harmonic model assigns the soft modes (down to 7 cm⁻¹)
# a very large entropy, which favours the complex. (3) The electronic energy and
# the solvation model (Part 2 and Part 6): GFN2-xTB with a simple continuum
# instead of a density functional with a better solvation model.

# %%
tl.budget.add(
    "soft modes of a host-guest complex: harmonic vs quasi-RRHO", thermal["grimme"] - thermal["harmonic"],
    "bromobenzene in CBPQT(4+)", "18 modes below 100 1/cm",
)
tl.budget.table().round(2)

# %% [markdown]
# ## 6 · Exercise: your own complex (optional)
#
# Choose two molecules, dock them, and determine the association free energy with
# all three models. Suggestions: water dimer (`"O"`), acetic acid dimer (`"CC(=O)O"`),
# benzene and methane, phenol and water (`"Oc1ccccc1"`, `"O"`).
#
# - How many modes lie below 100 cm⁻¹?
# - How large is the spread between the models compared with 5.7 kJ/mol?
# - Is the complex stable at 1 bar and 298 K according to your calculation? At which temperature does $\Delta G$ change sign?

# %%
# BEGIN SOLUTION
# HINT: tl.dock(a, a) gives the complex, tl.optfreq its wavenumbers, association(monomer, dimer, vib=...) the reaction. Pass T=... for other temperatures.
water = tl.optfreq(tl.Molecule.from_smiles("O", name="water"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    water_dimer = tl.optfreq(tl.dock(water, water))
    print("modes / cm⁻¹:", np.round(water_dimer.frequencies[:6]))
    for vib in ("harmonic", "grimme", "truhlar"):
        print(f"{vib:9s}", association(water, water_dimer, vib=vib))
    for T in (150, 200, 250, 300):
        print(T, "K  ΔG =", round(association(water, water_dimer, vib="grimme", T=T).dG, 1), "kJ/mol")
# END SOLUTION

# %% [markdown]
# ## 7 · The program has an opinion too (optional)
#
# Programs print a free energy of their own, and it is one model with defaults
# nobody asked you about. xtb is an example: every `tl.optfreq` result carries the
# program's own numbers in `result.extra["program_thermo"]`.

# %%
toluene = tl.optfreq(tl.Molecule.from_smiles("Cc1ccccc1", name="toluene"))
print("lowest modes / cm⁻¹:", np.round(toluene.frequencies[:3], 1))
toluene.extra["program_thermo"]

# %% [markdown]
# **Exercise.** Reproduce xtb's $G - \varepsilon_\text{el}$ for toluene from the
# wavenumbers. Which pressure, which model and which $\tilde\nu_0$ does the program
# use, and how far is its value from the harmonic one at 1 bar?

# %%
# BEGIN SOLUTION
# HINT: The dictionary names the pressure and the model. Try p=101325.0 together with vib="grimme" and cutoff=50.0, and compare G_thermal with the program's value times HARTREE_KJ_PER_MOL.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for label, options in (
        ("harmonic, 1 bar", dict()),
        ("harmonic, 1 atm", dict(p=101325.0)),
        ("Grimme, ν₀ = 100, 1 atm", dict(p=101325.0, vib="grimme")),
        ("Grimme, ν₀ = 50, 1 atm", dict(p=101325.0, vib="grimme", cutoff=50.0)),
    ):
        print(f"{label:26s} G − E_el = {tl.thermochemistry(toluene, **options).G_thermal:.2f} kJ/mol")
print(f"{'xtb':26s} G − E_el = {toluene.extra['program_thermo']['G - E / Eh'] * HARTREE_KJ_PER_MOL:.2f} kJ/mol")
# END SOLUTION

# %% [markdown] solution
# xtb reports at 1 atm and applies Grimme's interpolation with $\tilde\nu_0 = 50$
# cm⁻¹ without being asked: 3 kJ/mol away from the harmonic value, because of one
# methyl torsion. Other programs choose differently (ORCA: the same model with 100
# cm⁻¹; Gaussian: harmonic). A free energy copied from one output and compared with
# one from another program mixes two models. For toluene the value of $\tilde\nu_0$
# is immaterial: the torsion at 13 cm⁻¹ lies far below both 50 and 100 cm⁻¹. The
# remaining 0.03 kJ/mol come from the moment of inertia that caps the rotor.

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
# - **Build your own repair.** Write a function that returns the entropy of a mode in a model of your design (another switching function, a different cap for the moment of inertia, a cutoff that depends on temperature) and apply it to the benzene dimer with `thermo.oscillator_entropy`, `thermo.free_rotor_entropy` and the wavenumbers in `benzene_dimer.frequencies`. What would you have to know to decide which model is right?
# - **Where does the dimer exist?** Find the temperature at which $\Delta G$ of the benzene dimer changes sign at 1 bar, and at $10^{-3}$ bar. Under which conditions can such complexes be observed at all?
# - **A larger complex.** Dock a pair such as benzene and hexafluorobenzene (`Fc1c(F)c(F)c(F)c(F)c1F`), or the base pair adenine–thymine (`Nc1ncnc2[nH]cnc12`, `Cc1c[nH]c(=O)[nH]c1=O`). How many soft modes appear, how large is the spread between the models, and does `dock` find the arrangement you expect? Increase `number=` and see whether the result changes.
# - **Dimers of acids.** Compare formic, acetic (`CC(=O)O`) and benzoic acid (`OC(=O)c1ccccc1`) dimers. The binding energies are similar; are the free energies?

# %% [markdown] solution
# **Notes.** Deciding between the models needs the true level structure of the
# soft motions, i.e. the anharmonic potential along them (Part 4 does this for one
# rotor) or sampling by molecular dynamics. The benzene dimer is bound in $\Delta G$
# only at low temperature and is observed in cold molecular beams. For larger
# partners the docking search is a sample: several starts with larger `number`
# are needed before a "lowest" structure can be trusted.
