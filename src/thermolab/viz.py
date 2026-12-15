"""Pictures for notebooks: 3D structures, normal modes and thermochemistry plots."""

from __future__ import annotations

import importlib

import numpy as np

from .constants import K_B, N_A, R
from .thermo import hindered

# The package also exports a function called ``vibration``; fetch the module itself.
vibration = importlib.import_module(".thermo.vibration", __package__)

COLORS = {
    "translation": "#4477AA",
    "rotation": "#66CCEE",
    "vibration": "#228833",
    "electronic": "#BBBBBB",
    "electronic degeneracy": "#BBBBBB",
    "pV": "#CCBB44",
    "hindered rotor": "#EE6677",
    "free rotor": "#AA3377",
}
MODEL_COLORS = {
    "harmonic": "#228833",
    "free rotor": "#AA3377",
    "grimme": "#4477AA",
    "truhlar": "#EE6677",
}


def _molecule(source):
    return getattr(source, "molecule", source)


# ------------------------------------------------------------------ structures


def view(
    source, mode: int | None = None, amplitude: float = 0.6, width: int = 420, height: int = 320
):
    """Interactive 3D view of a molecule or calculation result.

    With ``mode`` (0-based index into the result's frequencies) the normal mode
    is animated.
    """
    import py3Dmol

    molecule = _molecule(source)
    viewer = py3Dmol.view(width=width, height=height)
    if mode is None:
        viewer.addModel(molecule.to_xyz(), "xyz")
    else:
        displacements = np.asarray(source.modes[mode])
        displacements = displacements / np.abs(displacements).max()
        lines = [str(molecule.natoms), f"mode {mode}"]
        for s, xyz, d in zip(molecule.symbols, molecule.coords, displacements):
            symbol = "H" if s in ("D", "T") else s
            lines.append(
                f"{symbol} {xyz[0]:.5f} {xyz[1]:.5f} {xyz[2]:.5f} {d[0]:.5f} {d[1]:.5f} {d[2]:.5f}"
            )
        viewer.addModel(
            "\n".join(lines), "xyz", {"vibrate": {"frames": 12, "amplitude": amplitude}}
        )
        viewer.animate({"loop": "backAndForth", "interval": 40})
    viewer.setStyle({"stick": {"radius": 0.13}, "sphere": {"scale": 0.25}})
    viewer.zoomTo()
    viewer.show()


def view_frames(structures, width: int = 420, height: int = 320, interval: int = 120):
    """Play a list of structures (a scan, a set of conformers) as a movie."""
    import py3Dmol

    viewer = py3Dmol.view(width=width, height=height)
    viewer.addModelsAsFrames("".join(_molecule(s).to_xyz() for s in structures), "xyz")
    viewer.setStyle({"stick": {"radius": 0.13}, "sphere": {"scale": 0.25}})
    viewer.zoomTo()
    viewer.animate({"loop": "forward", "interval": interval})
    viewer.show()


# ------------------------------------------------------------- thermochemistry


def _axes(ax, figsize=(6.4, 3.8)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def contributions(*thermos, labels=None, quantity: str = "G", ax=None):
    """Bars of the contributions to H, -TS or G (without the electronic energy).

    Several results side by side show what a change of model or molecule does.
    """
    column = {"H": "H / kJ/mol", "-TS": "-TS / kJ/mol", "G": "G / kJ/mol", "S": "S / J/(mol K)"}[
        quantity
    ]
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    ax = _axes(ax)
    labels = labels or [t.name for t in thermos]
    several = len(thermos) > 1
    width = 0.8 / len(thermos)
    tables = [t.table(digits=None) for t in thermos]
    rows = []
    for table in tables:
        rows += [r for r in table.index if r not in rows and r not in ("electronic energy", "total")]
    if several:  # rows that are zero for every result only take room
        rows = [r for r in rows if any(abs(table[column].get(r, 0.0)) > 1e-9 for table in tables)]
    positions, names = [], []
    for k, (table, label) in enumerate(zip(tables, labels)):
        values = [table[column].get(r, 0.0) for r in rows]
        x = np.arange(len(rows)) + (k - (len(thermos) - 1) / 2) * width
        colors = [COLORS.get(r, "#888888") for r in rows]
        ax.bar(x, values, width * 0.92, color=colors, alpha=1 - 0.45 * k / max(len(thermos) - 1, 1))
        positions += list(x)
        names += [label] * len(rows)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(rows)), rows)
    pad = 4
    if several:  # one label below each bar, the contribution below them
        size = 8
        ax.xaxis.remove_overlapping_locs = False  # the middle bar sits on the major tick
        ax.set_xticks(positions, names, minor=True, rotation=90, fontsize=size)
        ax.tick_params(axis="x", which="minor", length=0, pad=3)
        longest = max(TextPath((0, 0), str(n), prop=FontProperties(size=size)).get_extents().width for n in names)
        pad = 3 + longest + 6
    ax.tick_params(axis="x", which="major", length=0, pad=pad)
    ax.set_ylabel(column.replace(" / ", " contribution / "))
    return ax


def entropy_models(T: float = 298.15, cutoff: float = 100.0, wavenumbers=None, marks=None, ax=None):
    """Entropy of one vibrational mode against its wavenumber in four models."""
    ax = _axes(ax)
    nu = np.geomspace(3, 3000, 400) if wavenumbers is None else np.asarray(wavenumbers)
    inertia = vibration.inertia_from_wavenumber(nu)
    capped = inertia * vibration.GRIMME_INERTIA / (inertia + vibration.GRIMME_INERTIA)
    curves = {
        "harmonic": vibration.oscillator_entropy(nu, T),
        "free rotor": vibration.free_rotor_entropy(capped, T),
        "grimme": vibration.grimme_entropy(nu, T, cutoff),
        "truhlar": vibration.truhlar_entropy(nu, T, cutoff),
    }
    styles = {"harmonic": "-", "free rotor": ":", "grimme": "-", "truhlar": "--"}
    for name, values in curves.items():
        ax.plot(nu, values * N_A, styles[name], color=MODEL_COLORS[name], label=name, lw=2)
    ax.axvline(cutoff, color="0.6", lw=0.8)
    if marks is not None:
        marks = np.asarray(marks, dtype=float)
        ax.plot(
            marks,
            vibration.oscillator_entropy(marks, T) * N_A,
            "o",
            color=MODEL_COLORS["harmonic"],
            ms=4,
        )
    ax.set_xscale("log")
    ax.set_ylim(0, None)
    ax.set_xlabel("wavenumber / cm$^{-1}$")
    ax.set_ylabel("S per mode / J mol$^{-1}$ K$^{-1}$")
    ax.legend(frameon=False)
    return ax


def torsion(
    angles, energies, barrier: float | None = None, fold: int = 3, T: float = 298.15, ax=None
):
    """Torsion profile (kJ/mol) with an optional fit V_0 (1 - cos n phi) / 2 and k_B T."""
    ax = _axes(ax)
    angles = np.asarray(angles, dtype=float)
    ax.plot(angles, energies, "o", color="#4477AA", ms=4, label="scan")
    if barrier is not None:
        phi = np.linspace(angles.min(), angles.max(), 400)
        reference = angles[int(np.argmin(energies))]
        ax.plot(
            phi, barrier * (1 - np.cos(fold * np.radians(phi - reference))) / 2, color="#EE6677",
            label=f"$V_0$ = {barrier:.1f} kJ/mol, n = {fold}",
        )  # fmt: skip
    ax.axhline(R * T / 1e3, color="0.5", lw=0.8, ls="--")
    ax.annotate("$k_BT$", (angles.max(), R * T / 1e3), ha="right", va="bottom", color="0.4")
    ax.set_xlabel("dihedral angle / degree")
    ax.set_ylabel("V / kJ mol$^{-1}$")
    ax.legend(frameon=False)
    return ax


def fit_barrier(angles, energies, fold: int = 3) -> float:
    """Least-squares barrier V_0 (kJ/mol) of V_0 (1 - cos n phi) / 2 to a scan."""
    angles = np.asarray(angles, dtype=float)
    energies = np.asarray(energies, dtype=float)
    shape = (1 - np.cos(fold * np.radians(angles - angles[int(np.argmin(energies))]))) / 2
    return float(shape @ energies / (shape @ shape))


def rotor_levels(
    barrier: float, inertia: float, fold: int = 3, T: float = 298.15, ax=None, levels: int = 24
):
    """Potential and energy levels of a hindered rotor (barrier in kJ/mol)."""
    ax = _axes(ax, (4.6, 3.8))
    phi = np.linspace(-180, 180, 400)
    ax.plot(phi, barrier * (1 - np.cos(fold * np.radians(phi))) / 2, color="#EE6677", lw=2)
    energies = hindered.rotor_levels(barrier * 1e3 / N_A, inertia, fold) * N_A / 1e3
    for e in energies[:levels]:
        ax.axhline(e, color="#4477AA", lw=0.8, alpha=0.8)
    ax.axhline(K_B * T * N_A / 1e3, color="0.4", lw=1, ls="--")
    ax.set_xlabel("$\\varphi$ / degree")
    ax.set_ylabel("energy / kJ mol$^{-1}$")
    ax.set_xlim(-180, 180)
    return ax


def populations(ensemble, ax=None):
    """Bar chart of conformer populations with relative free energies."""
    ax = _axes(ax)
    p = ensemble.populations
    bars = ax.bar(np.arange(len(p)) + 1, p, color="#4477AA")
    for bar, dg in zip(bars, ensemble.relative):
        ax.annotate(
            f"{dg:.1f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xlabel("conformer")
    ax.set_ylabel("population $p_c$")
    ax.set_xticks(np.arange(len(p)) + 1)
    return ax
