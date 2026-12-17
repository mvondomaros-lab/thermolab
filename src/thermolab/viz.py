"""Pictures for notebooks: 3D structures, normal modes and thermochemistry plots."""

from __future__ import annotations

import importlib
from dataclasses import dataclass

import numpy as np

from ._options import InvalidInput
from .constants import K_B, N_A, R
from .thermo import hindered

# The package also exports a function called ``vibration``; fetch the module itself.
vibration = importlib.import_module(".thermo.vibration", __package__)

COLORS = {
    "translation": "#4477AA",
    "rotation": "#66CCEE",
    "vibration": "#228833",
    "electronic": "#BBBBBB",
    "electronic energy": "#BBBBBB",
    "zero-point energy": "#117733",
    "electronic degeneracy": "#BBBBBB",
    "pV": "#CCBB44",
    "hindered rotor": "#EE6677",
    "free rotor": "#AA3377",
}
WRAPPED = {r: r.replace(" ", "\n") for r in COLORS if " " in r}  # two lines below an axis
MODEL_COLORS = {
    "harmonic": "#228833",
    "free rotor": "#AA3377",
    "grimme": "#4477AA",
    "truhlar": "#EE6677",
}


# element colours of the molecular viewers Jmol and VESTA: F and Cl green, Br dark red, I violet
STYLE = {
    "stick": {"radius": 0.13, "colorscheme": "Jmol"},
    "sphere": {"scale": 0.25, "colorscheme": "Jmol"},
}


def _molecule(source):
    return getattr(source, "molecule", source)


# ------------------------------------------------------------------ structures


def hydrogen_bonds(source, longest: float = 2.4) -> list[tuple[int, int]]:
    """Pairs (hydrogen atom, acceptor) of the hydrogen bonds X-H...Y with X and Y = N or O.

    Criteria: H...Y shorter than ``longest`` (Angstrom) and an angle X-H...Y above 100 degrees.
    """
    molecule = _molecule(source)
    coords = np.asarray(molecule.coords)
    polar = [i for i, s in enumerate(molecule.symbols) if s in ("N", "O")]
    found = []
    for h in (i for i, s in enumerate(molecule.symbols) if s in ("H", "D", "T")):
        distance = {i: float(np.linalg.norm(coords[i] - coords[h])) for i in polar}
        for donor in (i for i in polar if distance[i] < 1.25):
            for y in (i for i in polar if i != donor and 1.25 <= distance[i] < longest):
                cosine = (coords[donor] - coords[h]) @ (coords[y] - coords[h])
                if cosine / (distance[donor] * distance[y]) < np.cos(np.radians(100)):
                    found.append((h, y))
    return found


def _facing(molecule) -> np.ndarray:
    """Rotation (3x3) that turns the broad side of a molecule towards the viewer.

    The longest extension becomes horizontal (x), the shortest the line of sight (z).
    Coordinates and displacements are rotated with ``vectors @ rotation``.
    """
    coords = np.asarray(molecule.coords, dtype=float)
    centred = coords - coords.mean(axis=0)
    axes = np.linalg.eigh(centred.T @ centred)[1][:, ::-1]
    if np.linalg.det(axes) < 0:  # keep the handedness
        axes[:, 2] *= -1
    return axes


def _facing_motion(molecule, displacements) -> np.ndarray:
    """As :func:`_facing`, but the line of sight also avoids the direction of a motion."""
    coords = np.asarray(molecule.coords, dtype=float)
    centred = coords - coords.mean(axis=0)
    shape, motion = centred.T @ centred, displacements.T @ displacements
    axes = np.linalg.eigh(shape / np.trace(shape) + motion / np.trace(motion))[1][:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return axes


def _along(molecule, i: int, j: int) -> np.ndarray:
    """Rotation that looks along the bond i-j (a Newman projection), tilted by 12 degrees."""
    coords = np.asarray(molecule.coords, dtype=float)
    sight = coords[i] - coords[j]
    sight = sight / np.linalg.norm(sight)
    x = np.cross([0.0, 0.0, 1.0] if abs(sight[2]) < 0.9 else [0.0, 1.0, 0.0], sight)
    x = x / np.linalg.norm(x)
    y = np.cross(sight, x)
    c, s = np.cos(np.radians(12)), np.sin(np.radians(12))
    return np.column_stack([c * x + s * sight, y, c * sight - s * x])


def _closer(viewer, molecule) -> None:
    """Fit the molecule into the view; 3Dmol leaves small molecules tiny."""
    coords = np.asarray(molecule.coords, dtype=float)
    radius = np.linalg.norm(coords - coords.mean(axis=0), axis=1).max()
    viewer.zoomTo()
    viewer.zoom(float(np.clip(3.4 / (radius + 0.6), 1.0, 2.2)))


def view(
    source, mode: int | None = None, amplitude: float = 0.6, width: int = 420, height: int = 320
):
    """Interactive 3D view of a molecule or calculation result.

    A dictionary ``{name: molecule or result}`` gives a menu of structures.

    With ``mode`` (0-based index into the result's frequencies) the normal mode
    is animated. Without it, hydrogen bonds are drawn as dashed lines.
    """
    if isinstance(source, dict):
        names = [str(name) for name in source]
        structures = dict(zip(names, source.values()))

        @sliders(structure=names)
        def show(structure=names[0]):
            view(structures[structure], mode, amplitude, width, height)

        return
    import py3Dmol

    molecule = _molecule(source)
    if mode is None:
        facing = _facing(molecule)
    else:
        facing = _facing_motion(molecule, np.asarray(source.modes[mode], dtype=float))
        amplitude *= float(np.clip(np.ptp(molecule.coords, axis=0).max() / 6, 1, 2))
    molecule = molecule.with_coords(np.asarray(molecule.coords) @ facing)
    viewer = py3Dmol.view(width=width, height=height)
    if mode is None:
        viewer.addModel(molecule.to_xyz(), "xyz")
    else:
        displacements = np.asarray(source.modes[mode]) @ facing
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
    viewer.setStyle(STYLE)
    if mode is None:
        for hydrogen, acceptor in hydrogen_bonds(molecule):
            ends = [dict(zip("xyz", map(float, molecule.coords[i]))) for i in (hydrogen, acceptor)]
            viewer.addCylinder(
                {"start": ends[0], "end": ends[1], "radius": 0.05, "color": "gray", "dashed": True}
            )
    _closer(viewer, molecule)
    viewer.show()


def modes(source, number: int = 6, first: int = 0):
    """Slider through the normal modes of a result, softest first, each animated.

    ``number`` modes are offered, starting with mode ``first`` (counted from 0).
    """
    frequencies = getattr(source, "frequencies", None)
    if frequencies is None or getattr(source, "modes", None) is None:
        raise InvalidInput(
            "viz.modes needs a result with frequencies, for example from tl.optfreq; "
            f"it got {type(source).__name__}."
        )
    available = list(range(first, min(first + number, len(frequencies))))

    @sliders(mode=available)
    def show(mode=available[0]):
        nu = frequencies[mode]
        note = f"{abs(nu):.0f}i cm⁻¹ (imaginary)" if nu < 0 else f"{nu:.0f} cm⁻¹"
        print(f"mode {mode}: {note}")
        view(source, mode=mode)


def view_frames(structures, width: int = 420, height: int = 320, interval: int = 120):
    """Play a list of structures (a scan, a set of conformers) as a movie."""
    import py3Dmol

    viewer = py3Dmol.view(width=width, height=height)
    molecules = [_molecule(s) for s in structures]
    facing = _facing(molecules[0])
    turned = [m.with_coords(np.asarray(m.coords) @ facing) for m in molecules]
    viewer.addModelsAsFrames("".join(m.to_xyz() for m in turned), "xyz")
    viewer.setStyle(STYLE)
    _closer(viewer, turned[0])
    viewer.animate({"loop": "forward", "interval": interval})
    viewer.show()


# --------------------------------------------------------------------- sliders


def sliders(**controls):
    """Sliders for a function that prints, draws a matplotlib figure or shows a 3D view::

        @viz.sliders(T=(100, 2000, 50))
        def explore(T=300): ...

    As ``ipywidgets.interact``, but the new picture replaces the old one in place:
    nothing is cleared in between, so the picture does not flicker. A list of
    numbers gives a slider with these positions, a list of texts a menu.
    """

    def decorate(function):
        import contextlib
        import html
        import inspect
        import io

        import ipywidgets
        import matplotlib.pyplot as plt
        from IPython.display import display
        from IPython.utils.capture import capture_output

        defaults = inspect.signature(function).parameters
        widgets = {}
        for name, control in controls.items():
            start = defaults[name].default
            if isinstance(control, list) and all(isinstance(v, (int, float)) for v in control):
                widgets[name] = ipywidgets.SelectionSlider(options=control, value=start)
            else:
                widgets[name] = ipywidgets.interactive.widget_from_abbrev(control, start)
        for widget in widgets.values():
            widget.style.description_width = "initial"
            if hasattr(widget, "continuous_update"):
                widget.layout.width = "420px"
        for name, widget in widgets.items():
            widget.description = name
        text = ipywidgets.HTML()
        picture = ipywidgets.Image(format="png")
        other = ipywidgets.Output()

        def update(_=None):
            before = set(plt.get_fignums())
            printed = io.StringIO()
            with (
                contextlib.redirect_stdout(printed),
                capture_output(stdout=False, stderr=False) as shown,
            ):
                function(**{name: widget.value for name, widget in widgets.items()})
            text.value = f"<pre>{html.escape(printed.getvalue())}</pre>" if printed.tell() else ""
            new = [n for n in plt.get_fignums() if n not in before]
            if new:
                figure, buffer = plt.figure(new[-1]), io.BytesIO()
                figure.savefig(buffer, format="png", dpi=160)
                picture.layout.width = f"{figure.get_figwidth() * 100:.0f}px"
                picture.value = buffer.getvalue()
                for number in new:
                    plt.close(number)
            if shown.outputs:
                other.layout.min_height = "330px"  # keeps the page still while a 3D view loads
                other.outputs = tuple(
                    {"output_type": "display_data", "data": o.data, "metadata": o.metadata or {}}
                    for o in shown.outputs
                )

        update()  # an error in the first call appears below the cell as usual
        picture.layout.display = None if picture.value else "none"
        for widget in widgets.values():
            widget.observe(update, names="value")
        display(ipywidgets.VBox([*widgets.values(), text, picture, other]))
        return function

    return decorate


# ------------------------------------------------------------- thermochemistry


def _axes(ax, figsize=(6.4, 3.8)):
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=figsize, layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def contributions(*thermos, labels=None, quantity: str = "G", ax=None, electronic: bool = False):
    """Bars of the contributions to H, S, -TS or G of molecules or reactions.

    Several results side by side show what a change of model or molecule does.
    The electronic energy is left out unless ``electronic=True`` (useful for reactions).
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
    hidden = ("total",) if electronic else ("total", "electronic energy")
    for table in tables:
        rows += [r for r in table.index if r not in rows and r not in hidden]
    # rows that are zero for every result only take room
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
    ax.set_xticks(np.arange(len(rows)), [WRAPPED.get(r, r) for r in rows])
    pad = 4
    if several:  # one label below each bar, the contribution below them
        size = 8
        ax.xaxis.remove_overlapping_locs = False  # the middle bar sits on the major tick
        ax.set_xticks(positions, names, minor=True, rotation=90, fontsize=size)
        ax.tick_params(axis="x", which="minor", length=0, pad=3)
        longest = max(
            TextPath((0, 0), str(n), prop=FontProperties(size=size)).get_extents().width
            for n in names
        )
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


@dataclass(frozen=True)
class CosineFit:
    """V(phi) = c_0 + sum_k a_k cos(k phi), fitted to a scan (kJ/mol, phi in degrees).

    ``coefficients`` holds c_0, a_1, ..., a_n; ``rms`` and ``largest`` are the root-mean-square
    and the largest deviation of the scan points from the fit (kJ/mol). ``fit(phi)`` gives V.
    """

    coefficients: np.ndarray
    rms: float
    largest: float

    @property
    def terms(self) -> int:
        return len(self.coefficients) - 1

    def __call__(self, phi):
        phi = np.radians(np.asarray(phi, dtype=float))
        return self.coefficients[0] + sum(
            a * np.cos(k * phi) for k, a in enumerate(self.coefficients[1:], start=1)
        )


def fit_cosines(angles, energies, terms: int = 3) -> CosineFit:
    """Least-squares fit of V(phi) = c_0 + sum_{k=1}^{terms} a_k cos(k phi) to a scan.

    ``angles`` are dihedral angles in degrees, measured as in the scan (not shifted to
    the minimum). A torsion whose potential is the same at phi and -phi (mirror-image
    conformers have the same energy, as in butane) needs no sine terms.
    """
    angles = np.asarray(angles, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if not 1 <= terms < len(angles):
        raise InvalidInput(f"terms must be between 1 and {len(angles) - 1}; got {terms}.")
    phi = np.radians(angles)
    design = np.column_stack([np.cos(k * phi) for k in range(terms + 1)])
    coefficients = np.linalg.lstsq(design, energies, rcond=None)[0]
    deviation = energies - design @ coefficients
    return CosineFit(
        coefficients, float(np.sqrt(np.mean(deviation**2))), float(np.abs(deviation).max())
    )


def _angle_ticks(ax, angles) -> None:
    from matplotlib.ticker import MultipleLocator

    span = np.ptp(angles)
    ax.xaxis.set_major_locator(MultipleLocator(60 if span >= 180 else 30 if span >= 90 else 10))


def torsion(
    angles,
    energies,
    barrier: float | None = None,
    fold: int = 3,
    T: float = 298.15,
    ax=None,
    terms: int | None = None,
):
    """Torsion profile (kJ/mol) with k_B T and optional fits.

    ``barrier`` draws V_0 (1 - cos n phi) / 2 with n = ``fold``; ``terms`` draws the
    cosine series of :func:`fit_cosines` with that many terms.
    """
    ax = _axes(ax)
    angles = np.asarray(angles, dtype=float)
    ax.plot(angles, energies, "o", color="#4477AA", ms=4, label="scan", zorder=3)
    phi = np.linspace(angles.min(), angles.max(), 400)
    if barrier is not None:
        reference = angles[int(np.argmin(energies))]
        ax.plot(
            phi, barrier * (1 - np.cos(fold * np.radians(phi - reference))) / 2, color="#EE6677",
            label=f"$V_0$ = {barrier:.1f} kJ/mol, n = {fold}",
        )  # fmt: skip
    if terms is not None:
        fit = fit_cosines(angles, energies, terms)
        ax.plot(
            phi, fit(phi), color="#228833",
            label=f"$c_0 + \\sum_{{k=1}}^{{{terms}}} a_k \\cos k\\varphi$",
        )  # fmt: skip
    ax.axhline(R * T / 1e3, color="0.5", lw=0.8, ls="--")
    ax.annotate("$k_BT$", (angles.max(), R * T / 1e3), ha="right", va="bottom", color="0.4")
    _angle_ticks(ax, angles)
    ax.set_xlim(angles.min() - 0.03 * np.ptp(angles), angles.max() + 0.03 * np.ptp(angles))
    ax.set_xlabel("dihedral angle / degree")
    ax.set_ylabel("V / kJ mol$^{-1}$")
    # above the axes: a full turn leaves no free corner for the legend
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncols=3, borderaxespad=0.2)
    return ax


def fit_barrier(angles, energies, fold: int = 3) -> float:
    """Least-squares barrier V_0 (kJ/mol) of V_0 (1 - cos n phi) / 2 to a scan."""
    angles = np.asarray(angles, dtype=float)
    energies = np.asarray(energies, dtype=float)
    shape = (1 - np.cos(fold * np.radians(angles - angles[int(np.argmin(energies))]))) / 2
    return float(shape @ energies / (shape @ shape))


_SCAN_SCRIPT = """
(function () {
  var data = DATA, tries = 0;
  function start() {
    var root = document.getElementById("tlscan_" + data.id);
    if (!root) { if (tries++ < 200) setTimeout(start, 50); return; }
    var slider = root.querySelector("input"), button = root.querySelector("button");
    var marker = root.querySelector(".tl-marker"), readout = root.querySelector(".tl-readout");
    var viewer = null, current = 0, timer = null, n = data.angles.length;
    function show(i) {
      current = i;
      marker.style.left = (100 * data.x[i]) + "%";
      marker.style.top = (100 * data.y[i]) + "%";
      readout.textContent = "step " + (i + 1) + " of " + n + ": dihedral angle "
        + data.angles[i].toFixed(0) + "\u00b0, V = " + data.energies[i].toFixed(1) + " kJ/mol";
      if (viewer) {
        var done = viewer.setFrame(i);
        if (done && done.then) done.then(function () { viewer.render(); }); else viewer.render();
      }
    }
    function stop() { clearInterval(timer); timer = null; button.textContent = "\u25b6 play"; }
    slider.addEventListener("input", function () { if (timer) stop(); show(+slider.value); });
    button.addEventListener("click", function () {
      if (timer) { stop(); return; }
      button.textContent = "\u275a\u275a pause";
      timer = setInterval(function () {
        if (!document.body.contains(root)) { clearInterval(timer); return; }  // cell re-run
        var i = (current + 1) % n;
        slider.value = i;
        show(i);
      }, data.interval);
    });
    show(0);
    var waited = 0;
    (function connect() {  // 3Dmol.js may load after this script has run
      var ready = window["viewer_ready_" + data.viewer];
      if (ready && ready.then) { ready.then(function (v) { viewer = v; show(current); }); return; }
      if (window["viewer_" + data.viewer]) { viewer = window["viewer_" + data.viewer]; show(current); return; }
      if (waited++ < 600 && document.body.contains(root)) setTimeout(connect, 100);
    })();
  }
  start();
})();
"""


def scan(
    angles,
    energies,
    structures,
    barrier: float | None = None,
    fold: int = 3,
    terms: int | None = None,
    T: float = 298.15,
    width: int = 370,
    height: int = 310,
    interval: int = 150,
    along: tuple[int, int] | None = None,
):
    """A scan with its structures: the curve of :func:`torsion` and a 3D view, linked.

    The slider (or the play button) moves a marker along the curve and shows the
    structure of that step. ``barrier``, ``fold`` and ``terms`` are passed to
    :func:`torsion`. ``along=(i, j)`` looks along the bond between these atoms, as in
    a Newman projection. Everything runs in the browser.
    """
    import base64
    import io
    import json
    import uuid

    import matplotlib.pyplot as plt
    import py3Dmol
    from IPython.display import HTML, display

    angles = np.asarray(angles, dtype=float)
    energies = np.asarray(energies, dtype=float)
    if not len(angles) == len(energies) == len(structures):
        raise InvalidInput(
            f"viz.scan needs as many angles, energies and structures; got {len(angles)}, "
            f"{len(energies)} and {len(structures)}. Pass the three results of tl.scan."
        )
    figure, ax = plt.subplots(figsize=(5.6, 3.6), layout="constrained")
    torsion(angles, energies, barrier, fold, T, ax, terms)
    figure.canvas.draw()
    figure.set_layout_engine("none")  # keep the positions measured below for savefig
    pixels = ax.transData.transform(np.column_stack([angles, energies]))
    size = figure.bbox.size
    x = (pixels[:, 0] / size[0]).round(5).tolist()
    y = (1 - pixels[:, 1] / size[1]).round(5).tolist()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=160)
    plt.close(figure)
    picture = base64.b64encode(buffer.getvalue()).decode()

    molecules = [_molecule(s) for s in structures]
    facing = _facing(molecules[0]) if along is None else _along(molecules[0], *along)
    turned = [m.with_coords(np.asarray(m.coords) @ facing) for m in molecules]
    viewer = py3Dmol.view(width=width, height=height)
    viewer.addModelsAsFrames("".join(m.to_xyz() for m in turned), "xyz")
    viewer.setStyle(STYLE)
    _closer(viewer, turned[0])
    identifier = uuid.uuid4().hex
    # py3Dmol numbers its views by the clock; a random number is unique on any page
    molecule_html = viewer._make_html().replace(viewer.uniqueid, identifier)
    data = {
        "id": identifier, "viewer": identifier, "angles": angles.round(2).tolist(),
        "energies": energies.round(3).tolist(), "x": x, "y": y, "interval": int(interval),
    }  # fmt: skip
    script = _SCAN_SCRIPT.replace("DATA", json.dumps(data))
    image_width = round(figure.get_figwidth() * 90)
    page = f"""
<div id="tlscan_{identifier}" style="font-family: sans-serif; font-size: 13px;">
  <div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start;">
    <div style="position: relative; width: {image_width}px; max-width: 100%;">
      <img src="data:image/png;base64,{picture}" alt="torsion scan"
           style="display: block; width: 100%; height: auto;">
      <div class="tl-marker" style="position: absolute; width: 14px; height: 14px;
           border: 3px solid #EE6677; border-radius: 50%; transform: translate(-50%, -50%);
           box-sizing: border-box; pointer-events: none;"></div>
    </div>
    <div style="width: {width}px; max-width: 100%;">
      <div style="color: #555; margin-bottom: 2px;">structure at the marked point</div>
      {molecule_html}
    </div>
  </div>
  <div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin-top: 6px;">
    <button type="button" style="min-width: 6em;">▶ play</button>
    <input type="range" min="0" max="{len(angles) - 1}" value="0" step="1"
           style="width: 320px; max-width: 100%;" aria-label="step of the scan">
    <span class="tl-readout" style="font-variant-numeric: tabular-nums;"></span>
  </div>
</div>
<script>{script}</script>
"""
    display(HTML(page))


def rotor_levels(
    barrier: float,
    inertia: float,
    fold: int = 3,
    T: float = 298.15,
    ax=None,
    levels: int = 24,
    V_max: float | None = None,
):
    """Potential and energy levels of a hindered rotor (barrier in kJ/mol)."""
    ax = _axes(ax, (4.6, 3.8))
    phi = np.linspace(-180, 180, 400)
    ax.plot(phi, barrier * (1 - np.cos(fold * np.radians(phi))) / 2, color="#EE6677", lw=2)
    energies = hindered.rotor_levels(barrier * 1e3 / N_A, inertia, fold) * N_A / 1e3
    for e in energies[:levels]:
        ax.axhline(e, color="#4477AA", lw=0.8, alpha=0.8)
    kT = K_B * T * N_A / 1e3
    ax.axhline(kT, color="0.4", lw=1, ls="--")
    ax.annotate("$k_BT$", (180, kT), xytext=(-2, 2), textcoords="offset points", ha="right",
                va="bottom", color="0.3", backgroundcolor="white")  # fmt: skip
    ax.set_xlabel("$\\varphi$ / degree")
    ax.set_ylabel("energy / kJ mol$^{-1}$")
    ax.set_xlim(-180, 180)
    ax.set_xticks(range(-180, 181, 90))
    if V_max is not None:
        ax.set_ylim(0, V_max)
    return ax


def rotor_models(
    barrier: float,
    inertia: float,
    fold: int = 3,
    T: float = 298.15,
    V_max: float | None = None,
    S_max: float | None = None,
):
    """Left: potential and levels of a hindered rotor. Right: the entropy of this torsion
    as oscillator and as hindered rotor (bars), and as free rotor (line; it has no barrier).

    ``barrier`` in kJ/mol, ``inertia`` in kg m^2; the rotor gets sigma_r = ``fold``.
    """
    import matplotlib.pyplot as plt

    from .thermo import free_rotor, hindered_rotor, torsion_wavenumber

    barrier_J = barrier * 1e3 / N_A
    nu = torsion_wavenumber(barrier_J, inertia, fold)
    entropies = {
        "oscillator": vibration.oscillator_entropy(nu, T) * N_A,
        "hindered rotor": hindered_rotor(barrier_J, inertia, T, fold).S * N_A,
    }
    free = free_rotor(inertia, T, sigma=fold).S * N_A
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(8.4, 3.8), layout="constrained", width_ratios=[1.35, 1]
    )
    rotor_levels(barrier, inertia, fold, T, ax=left, V_max=V_max)
    left.set_title(f"$V_0$ = {barrier:.1f} kJ/mol", fontsize=11)
    right.spines[["top", "right"]].set_visible(False)
    top = S_max if S_max is not None else 1.6 * free
    colors = [MODEL_COLORS["harmonic"], COLORS["hindered rotor"]]
    values = list(entropies.values())
    right.bar(range(2), [min(v, top) for v in values], 0.55, color=colors)
    for x, value in enumerate(values):
        if value > top:  # the bar is cut at the top of the panel
            right.annotate("\u2191", (x, top), xytext=(0, 2), textcoords="offset points",
                           ha="center", va="bottom")  # fmt: skip
    right.axhline(free, color=MODEL_COLORS["free rotor"], lw=2)
    right.annotate(f"free rotor\nS = {free:.1f}", (1.45, free), xytext=(0, 4),
                   textcoords="offset points", ha="left", va="bottom",
                   color=MODEL_COLORS["free rotor"])  # fmt: skip
    # the values stay below the axis, away from the line of the free rotor
    names = [f"{name}\nS = {v:.1f}" for name, v in entropies.items()]
    names[0] += f"\n({nu:.0f} cm$^{{-1}}$)"
    right.set_xticks(range(2), names)
    right.tick_params(axis="x", length=0)
    right.set_xlim(-0.5, 2.2)
    right.set_ylim(0, top * 1.12)
    right.set_ylabel("S of the torsion / J mol$^{-1}$ K$^{-1}$")
    return left, right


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
