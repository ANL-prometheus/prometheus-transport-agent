"""Run one OpenMC model script and summarize the result.

Usage (inside the container, from the OpenMC conda env, never prometheus_api's):

    /opt/openmc/bin/python /app/runner.py <workdir>
    /opt/openmc/bin/python /app/runner.py <workdir> --plot   # plot only, no transport
    /opt/openmc/bin/python /app/runner.py <workdir> --plot-results   # plot a tally
    /opt/openmc/bin/python /app/runner.py <workdir> --validate   # check a built model

The working directory holds ``model.py``, the user's (or orchestrator's) script.
The script builds the model and exports the XML inputs. A call to
``model.run()`` or ``openmc.run()`` in the script is intercepted: the model is
exported and the script stops there. The runner then checks the run's size
against OPENMC_MAX_PARTICLE_HISTORIES, runs OpenMC itself, and writes
``result.json`` next to the script:

    {"status": "success", "keff": 1.16, "keff_std": 0.0005, "statepoint": "...",
     "estimators": {...}, "tallies": [...], "geometry_plot": "geometry.png", ...}
    {"status": "error", "error": "...", "stage": "script" | "budget" | "openmc" | "statepoint"}

The size check is a guard against oversized requests, not a security boundary:
a script can still start OpenMC some other way. The agent's wall-clock limit
bounds those runs.

After the run it also draws an x-y slice of the geometry (``geometry.png``),
coloured by material. A failed plot is reported in ``plot_error`` and never fails
the run.

The agent reads only ``result.json``; stdout and stderr are captured by the agent.
"""

import json
import math
import os
import re
import runpy
import sys
import time
import traceback
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT = "model.py"
RESULT = "result.json"
INPUT_FILES = ("model.xml", "settings.xml")
PLOT = "geometry.png"
PLOT_OPTIONS = "plot_options.json"  # plot modes: the options for the plot
STATEPOINT = "statepoint.h5"  # results-plot mode: the statepoint to plot from
RESULTS_PLOT = "tally.png"
PLOT_PIXELS = (600, 600)
# Tallies larger than this are summarized by size only; the statepoint has them all.
MAX_TALLY_ROWS = 50
MAX_TALLIES = 20


class RunRequested(Exception):
    """Raised in place of running OpenMC from inside the script."""


def _write(workdir: Path, result: dict) -> int:
    (workdir / RESULT).write_text(json.dumps(result, indent=2))
    return 0 if result["status"] == "success" else 1


def _error(workdir: Path, stage: str, message: str) -> int:
    return _write(workdir, {"status": "error", "stage": stage, "error": message})


def _newest_statepoint(workdir: Path) -> Path | None:
    statepoints = sorted(workdir.rglob("statepoint.*.h5"), key=lambda p: p.stat().st_mtime)
    return statepoints[-1] if statepoints else None


def _intercept_runs():
    """Make model.run() and openmc.run() export and stop, so every run goes
    through the size check. Returns the real openmc.run, or None without OpenMC."""
    try:
        import openmc
        import openmc.executor
    except ImportError:
        return None
    # From openmc.executor, which is never patched, so calling this twice is safe.
    real_run = openmc.executor.run

    def model_run(self, *args, **kwargs):
        self.export_to_model_xml()
        raise RunRequested

    def run(*args, **kwargs):
        raise RunRequested

    openmc.model.Model.run = model_run
    openmc.run = run
    return real_run


def _settings(workdir: Path) -> ET.Element | None:
    # OpenMC reads model.xml when it exists, otherwise the separate XML files.
    if (workdir / "model.xml").is_file():
        return ET.parse(workdir / "model.xml").getroot().find("settings")
    if (workdir / "settings.xml").is_file():
        return ET.parse(workdir / "settings.xml").getroot()
    return None


def check_budget(workdir: Path) -> str | None:
    """Why the run is too large to start, or None if it is within the limit."""
    limit = int(float(os.getenv("OPENMC_MAX_PARTICLE_HISTORIES") or 0))
    settings = _settings(workdir)
    if limit <= 0 or settings is None:
        return None
    try:
        particles = int(float(settings.findtext("particles")))
        batches = int(float(settings.findtext("batches")))
    except (TypeError, ValueError):
        return None  # missing or odd settings: OpenMC reports those itself
    if particles * batches <= limit:
        return None
    return (
        f"The run asks for {particles * batches:,} particle histories "
        f"({batches} batches x {particles:,} particles); the limit is {limit:,}. "
        "Use fewer particles or batches."
    )


def _column_name(column) -> str:
    # Mesh filters give two-level columns such as ("mesh 1", "x").
    if isinstance(column, tuple):
        return " ".join(str(part) for part in column if part)
    return str(column)


def summarize_tally(tally) -> dict:
    """One tally's description, plus its values when it is small."""
    summary = {
        "id": int(tally.id),
        "name": tally.name or "",
        "scores": [str(s) for s in tally.scores],
        "nuclides": [str(n) for n in tally.nuclides],
        "filters": [type(f).__name__ for f in tally.filters],
    }
    try:
        df = tally.get_pandas_dataframe()
        df.columns = [_column_name(c) for c in df.columns]
        summary["n_rows"] = len(df)
        if len(df) <= MAX_TALLY_ROWS:
            summary["rows"] = json.loads(df.to_json(orient="records"))
        else:
            summary["note"] = (
                f"{len(df)} rows: too many to list; read them from the statepoint."
            )
    except Exception as exc:  # an odd filter shouldn't lose the whole result
        summary["error"] = f"Could not read this tally: {exc}"
    return summary


def _finite(value) -> float | None:
    """A float, or None for NaN/inf (e.g. the std. dev. of a single batch), which
    JSON can't carry."""
    value = float(value)
    return value if math.isfinite(value) else None


def _global_estimators(sp) -> dict:
    """The k-eff estimators and leakage fraction, as {name: {mean, std_dev}}."""
    estimators = {}
    for row in sp.global_tallies:
        name = row["name"].decode() if isinstance(row["name"], bytes) else str(row["name"])
        estimators[name] = {"mean": _finite(row["mean"]), "std_dev": _finite(row["std_dev"])}
    return estimators


def summarize(statepoint: Path, workdir: Path, runtime_s: float) -> dict:
    """The numbers the agent returns, read from one statepoint file."""
    import openmc

    with openmc.StatePoint(statepoint) as sp:
        result = {
            "status": "success",
            # Statepoint values are NumPy scalars; JSON needs plain Python types.
            "run_mode": str(sp.run_mode),
            "batches": int(sp.n_batches),
            # Fixed-source runs have no inactive batches (OpenMC gives None).
            "inactive": int(sp.n_inactive) if sp.n_inactive is not None else None,
            "particles": int(sp.n_particles),
            "openmc_version": ".".join(str(int(v)) for v in sp.version),
            "statepoint": str(statepoint.relative_to(workdir)),
            "runtime_s": round(runtime_s, 2),
        }
        if sp.run_mode == "eigenvalue" and sp.keff is not None:
            result["keff"] = _finite(sp.keff.n)
            result["keff_std"] = _finite(sp.keff.s)
        estimators = _global_estimators(sp)
        if "leakage" in estimators:
            result["leakage_fraction"] = estimators.pop("leakage")
        if sp.run_mode == "eigenvalue":
            result["keff_estimators"] = estimators
        tallies = list(sp.tallies.values())
        result["tallies"] = [summarize_tally(t) for t in tallies[:MAX_TALLIES]]
        if len(tallies) > MAX_TALLIES:
            result["tallies_omitted"] = len(tallies) - MAX_TALLIES
    return result


def _load_model(workdir: Path):
    import openmc

    if (workdir / "model.xml").is_file():
        return openmc.Model.from_model_xml(workdir / "model.xml")
    return openmc.Model.from_xml(
        geometry=workdir / "geometry.xml",
        materials=workdir / "materials.xml",
        settings=workdir / "settings.xml",
    )


# In OpenMC's slice data: a cell with no material, and a point in no cell at all.
VOID_MATERIAL = -1
OUTSIDE_GEOMETRY = -2
VOID_COLOR = (0.92, 0.92, 0.92)  # very pale grey, so void differs from "outside" (white)
# The plot's horizontal, vertical and normal axes (x=0, y=1, z=2) for each basis.
BASIS_AXES = {"xy": (0, 1, 2), "xz": (0, 2, 1), "yz": (1, 2, 0)}
DEFAULT_PLOT_WIDTH = 10.0  # cm, for a geometry unbounded in both plot directions


def slice_defaults(model, basis: str, origin=None, width=None):
    """The slice's centre and width: the geometry's bounding box where it is finite.
    An unbounded direction (e.g. z in a 2D pin cell) is centred on 0 and given the
    other direction's width, or DEFAULT_PLOT_WIDTH if both are unbounded."""
    import numpy as np

    box = model.bounding_box
    lower, upper = np.asarray(box.lower_left, float), np.asarray(box.upper_right, float)
    finite = np.isfinite(lower) & np.isfinite(upper)
    if origin is None:
        origin = [float((lower[i] + upper[i]) / 2) if finite[i] else 0.0 for i in range(3)]
    if width is None:
        h, v, _ = BASIS_AXES[basis]
        spans = [float(upper[i] - lower[i]) if finite[i] else None for i in (h, v)]
        known = [w for w in spans if w]
        fallback = max(known) if known else DEFAULT_PLOT_WIDTH
        width = [w or fallback for w in spans]
    return tuple(float(o) for o in origin), tuple(float(w) for w in width)


def _pixels(width) -> tuple[int, int]:
    """PLOT_PIXELS on the longer side, keeping the slice's aspect ratio."""
    longest = max(PLOT_PIXELS)
    ratio = width[1] / width[0]
    if ratio <= 1:
        return longest, max(1, round(longest * ratio))
    return max(1, round(longest / ratio)), longest


def _shade_void(model, ax, *, basis: str, origin, width, pixels) -> None:
    """Paint void cells pale grey on Model.plot's image and add "Void" to its legend.
    Points outside the geometry stay white."""
    import numpy as np
    from matplotlib.patches import Patch

    image = ax.images[0]
    rgb = np.array(image.get_array())
    id_map, _ = model.slice_data(
        origin=origin, width=width, pixels=pixels, basis=basis, include_properties=False
    )
    void = (id_map[..., 2] == VOID_MATERIAL) & (id_map[..., 0] != OUTSIDE_GEOMETRY)
    if not void.any():
        return
    rgb[void] = VOID_COLOR
    image.set_data(rgb)
    legend = ax.get_legend()
    handles = list(legend.legend_handles) if legend else []
    handles.append(Patch(color=VOID_COLOR, label="Void"))
    # Model.plot's own legend placement.
    ax.legend(handles=handles, bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.0)


def plot_geometry(
    workdir: Path,
    basis: str = "xy",
    origin=None,
    width=None,
    color_by: str = "material",
    filename: str = PLOT,
    show_overlaps: bool = False,
) -> dict:
    """Draw a slice of the geometry, coloured by material or cell, with a legend.
    By default it is the x-y slice through the centre of the geometry. Void cells are
    very pale grey; anything outside the geometry is white; with show_overlaps,
    overlapping cells are red. Returns the file name and the slice actually drawn."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        # Reloading the model re-uses the IDs the script already created.
        warnings.simplefilter("ignore")
        model = _load_model(workdir)
        origin, width = slice_defaults(model, basis, origin, width)
        pixels = _pixels(width)
        if color_by == "cell":
            keys = list(model.geometry.get_all_cells().values())
        else:
            keys = list(model.materials or model.geometry.get_all_materials().values())
        # OpenMC takes RGB as 0-255 integers; matplotlib's palettes are 0-1 floats.
        palette = [tuple(round(255 * c) for c in rgb) for rgb in plt.get_cmap("tab20").colors]
        colors = {k: palette[i % len(palette)] for i, k in enumerate(keys)}
        ax = model.plot(
            basis=basis, origin=origin, width=width, pixels=pixels,
            color_by=color_by, colors=colors, legend=True, show_overlaps=show_overlaps,
        )
        _shade_void(model, ax, basis=basis, origin=origin, width=width, pixels=pixels)
    normal = "xyz"[BASIS_AXES[basis][2]]
    ax.set_title(
        f"Geometry, {basis[0]}-{basis[1]} slice at {normal} = "
        f"{origin[BASIS_AXES[basis][2]]:g} cm (coloured by {color_by})"
        + (", overlaps in red" if show_overlaps else "")
    )
    ax.figure.savefig(workdir / filename, dpi=100, bbox_inches="tight")
    plt.close(ax.figure)
    return {"geometry_plot": filename, "basis": basis, "origin": list(origin),
            "width": list(width), "color_by": color_by}


# --- Validation (--validate): checks on a built model, without a real run -----------

OVERLAP = -4  # in slice data with show_overlaps: a point inside more than one cell
DEBUG_DIR = "debug"
DEBUG_PARTICLES = 1000
DEBUG_BATCHES = 3


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _element(nuclide: str) -> str:
    """'U235' -> 'U', 'Am242_m1' -> 'Am'."""
    return re.match(r"[A-Z][a-z]?", nuclide).group(0)


def describe_materials(model) -> list[dict]:
    """What the model's materials actually contain, for comparison with the spec."""
    described = []
    for mat in model.materials:
        try:
            density = round(float(mat.get_mass_density()), 6)
        except Exception:  # e.g. no density at all; reported by the densities check
            density = None
        nuclides = {n.name: n.percent for n in mat.nuclides}
        described.append(
            {
                "id": int(mat.id),
                "name": mat.name or "",
                "density_g_cm3": density,
                "elements": sorted({_element(n) for n in nuclides}),
                "nuclides": nuclides,
                "s_alpha_beta": sorted(name for name, _ in mat._sab),
                "temperature_K": mat.temperature,
            }
        )
    return described


def _library_names() -> set[str] | None:
    import openmc.data

    path = os.getenv("OPENMC_CROSS_SECTIONS")
    if not path or not Path(path).is_file():
        return None
    library = openmc.data.DataLibrary.from_xml(path)
    return {name for lib in library.libraries for name in lib["materials"]}


def _check_nuclear_data(model) -> dict:
    available = _library_names()
    if available is None:
        return _check("nuclear data", False, "OPENMC_CROSS_SECTIONS is not set, so nothing could be checked.")
    missing = set()
    for mat in model.materials:
        missing |= {n.name for n in mat.nuclides if n.name not in available}
        missing |= {name for name, _ in mat._sab if name not in available}
    if missing:
        return _check("nuclear data", False, f"Not in the nuclear data library: {', '.join(sorted(missing))}.")
    return _check("nuclear data", True, "Every nuclide and thermal scattering table is in the library.")


def _check_densities(materials: list[dict]) -> dict:
    bad = [m["name"] or f"material {m['id']}" for m in materials if not m["density_g_cm3"]]
    if bad:
        return _check("densities", False, f"No usable density: {', '.join(bad)}.")
    return _check("densities", True, "Every material has a density.")


def _check_settings(model) -> dict:
    s = model.settings
    problems = []
    if not s.particles or not s.batches:
        problems.append("particles and batches must both be set")
    if s.run_mode == "eigenvalue":
        if s.inactive is None:
            problems.append("eigenvalue runs need inactive batches")
        elif s.batches and s.inactive >= s.batches:
            problems.append(f"inactive ({s.inactive}) must be less than batches ({s.batches})")
    elif s.source is None or not s.source:
        problems.append("fixed-source runs need a source")
    if problems:
        return _check("run settings", False, "; ".join(problems).capitalize() + ".")
    return _check(
        "run settings", True,
        f"{s.run_mode}: {s.batches} batches"
        + (f", {s.inactive} inactive" if s.run_mode == "eigenvalue" else "")
        + f", {s.particles} particles per batch.",
    )


def _check_plot_overlaps(model) -> dict:
    """Overlaps in the central x-y and x-z slices, found by the plotter."""
    import numpy as np

    found = []
    for basis in ("xy", "xz"):
        origin, width = slice_defaults(model, basis)
        ids, _ = model.slice_data(
            origin=origin, width=width, pixels=_pixels(width), basis=basis,
            show_overlaps=True, include_properties=False,
        )
        if np.any(ids[..., 0] == OVERLAP):
            found.append(f"{basis[0]}-{basis[1]}")
    if found:
        return _check("overlaps in plots", False,
                      f"Overlapping cells in the central {' and '.join(found)} slice(s); they are red in the plots.")
    return _check("overlaps in plots", True, "No overlaps in the central x-y and x-z slices.")


def _debug_run(model, workdir: Path, real_run) -> list[dict]:
    """A short run in OpenMC's geometry-debug mode: finds overlapping cells and
    regions no cell covers (lost particles) anywhere particles go."""
    import openmc

    names = ("overlaps", "lost particles", "short test run")
    if real_run is None:
        return [_check(n, False, "OpenMC is not installed in this Python environment.") for n in names]
    s = model.settings
    s.particles, s.batches = DEBUG_PARTICLES, DEBUG_BATCHES
    if s.run_mode == "eigenvalue":
        s.inactive = 1
    model.tallies = openmc.Tallies()  # not needed, and they slow the run
    debug = workdir / DEBUG_DIR
    debug.mkdir(exist_ok=True)
    model.export_to_model_xml(debug / "model.xml")
    run = f"{DEBUG_BATCHES} batches of {DEBUG_PARTICLES} particles in geometry-debug mode"
    try:
        real_run(geometry_debug=True, output=False, cwd=str(debug))
    except Exception as exc:
        message = " ".join(str(exc).split())
        message = message.split(" ERROR: ")[0]  # OpenMC repeats the message
        if "Overlapping cells" in message:
            return [_check("overlaps", False, f"{message} (cell IDs)."),
                    _check("lost particles", True, "Not reached: the run stopped at the overlap."),
                    _check("short test run", False, "Stopped by the overlap.")]
        if "lost particles" in message:
            return [_check("overlaps", True, "None found before the run stopped."),
                    _check("lost particles", False,
                           f"{message} Some region is covered by no cell, or a boundary is missing."),
                    _check("short test run", False, "Stopped by lost particles.")]
        return [_check("overlaps", True, "None found before the run stopped."),
                _check("lost particles", True, "None before the run stopped."),
                _check("short test run", False, message[-1500:])]
    return [_check("overlaps", True, f"None found in {run}."),
            _check("lost particles", True, f"None in {run}."),
            _check("short test run", True, f"Completed {run}.")]


def validate(workdir: Path, real_run) -> dict:
    """Check the exported model without running it for real. Every check is
    reported; the agent decides what to do about the failures."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _load_model(workdir)
        materials = describe_materials(model)
        checks = [
            _check_nuclear_data(model),
            _check_densities(materials),
            _check_settings(model),
        ]
        settings = {
            "run_mode": model.settings.run_mode,
            "particles": model.settings.particles,
            "batches": model.settings.batches,
            "inactive": model.settings.inactive,
        }
    result = {"status": "success", "checks": checks, "materials": materials,
              "settings": settings, "plots": []}
    # Plots and runs load the materials into OpenMC's library, which ends this
    # process on a missing nuclide or density: check those first.
    if not all(c["passed"] for c in checks[:2]):
        checks.append(_check("geometry and test run", False,
                             "Skipped: fix the nuclear data and densities first."))
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks.append(_check_plot_overlaps(model))
    plot_errors = []
    for basis in ("xy", "xz"):
        try:
            result["plots"].append(plot_geometry(
                workdir, basis=basis, filename=f"geometry_{basis}.png", show_overlaps=True
            )["geometry_plot"])
        except Exception as exc:
            plot_errors.append(f"{basis}: {type(exc).__name__}: {exc}")
    checks.append(_check("geometry plots", not plot_errors,
                         "; ".join(plot_errors) or "x-y and x-z slices drawn."))
    # Last: it changes the model's settings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks += _debug_run(_load_model(workdir), workdir, real_run)
    return result


class PlotError(Exception):
    """A tally that can't be plotted; the message says why (no traceback needed)."""


def _pick_tally(sp, tally):
    tallies = list(sp.tallies.values())
    names = ", ".join(f"{t.id} ({t.name})" if t.name else str(t.id) for t in tallies)
    if tally in (None, ""):
        if len(tallies) == 1:
            return tallies[0]
        raise PlotError(f"Say which tally to plot: {names or 'there are none'}.")
    for t in tallies:
        if t.name == str(tally) or str(t.id) == str(tally):
            return t
    raise PlotError(f"No tally {tally!r}. The tallies are: {names or 'none'}.")


def _series(tally, score, nuclide):
    """[(label, score, nuclide)] to plot: one score/nuclide, or all scores."""
    scores = [score] if score else list(tally.scores)
    nuclides = [nuclide] if nuclide else (["total"] if "total" in tally.nuclides else tally.nuclides[:1])
    for name, wanted, have in (("score", scores, tally.scores), ("nuclide", nuclides, tally.nuclides)):
        missing = [w for w in wanted if w not in have]
        if missing:
            raise PlotError(f"Tally {tally.id} has no {name} {missing[0]!r}; it has {list(have)}.")
    return [
        (s if len(nuclides) == 1 and nuclides[0] == "total" else f"{s} ({n})", s, n)
        for n in nuclides for s in scores
    ]


def plot_tally(
    workdir: Path,
    tally=None,
    score: str | None = None,
    nuclide: str | None = None,
    log_x: bool | None = None,
    log_y: bool = False,
    per_lethargy: bool = False,
) -> dict:
    """Plot one tally from the statepoint, choosing the plot from its filter: an
    energy spectrum, a mesh map, or a bar chart over cells/materials/surfaces."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import openmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp = openmc.StatePoint(workdir / STATEPOINT, autolink=False)
        t = _pick_tally(sp, tally)
        # Plot over the one filter with several bins; filters with a single bin (e.g. the
        # detector cell a pulse-height tally requires) just fix that bin.
        varying = [f for f in t.filters if f.num_bins > 1]
        fixed = [f for f in t.filters if f.num_bins == 1]
        if len(varying) != 1:
            kinds = [f"{type(f).__name__} ({f.num_bins} bins)" for f in t.filters] or ["no filter"]
            raise PlotError(
                f"Tally {t.id} has filters {kinds}; a plot needs exactly one filter with "
                "more than one bin."
            )
        filt = varying[0]
        series = _series(t, score, nuclide)
        values = {
            label: (
                t.get_values(scores=[s], nuclides=[n], value="mean").ravel(),
                t.get_values(scores=[s], nuclides=[n], value="std_dev").ravel(),
            )
            for label, s, n in series
        }

    title = f"Tally {t.id}" + (f" ({t.name})" if t.name else "")
    for f in fixed:
        kind = type(f).__name__.removesuffix("Filter").lower()
        title += f", {kind} {np.asarray(f.bins).ravel()[0]}" if kind in (
            "cell", "material", "universe", "surface") else ""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    if isinstance(filt, (openmc.EnergyFilter, openmc.EnergyoutFilter)):
        plot_type = "spectrum"
        edges = np.asarray(filt.values, dtype=float)
        lethargy = np.log(edges[1:] / np.where(edges[:-1] > 0, edges[:-1], np.nan))
        use_lethargy = per_lethargy and np.all(np.isfinite(lethargy))
        top = edges.max()
        unit, scale = ("MeV", 1e6) if top >= 1e6 else ("keV", 1e3) if top >= 1e3 else ("eV", 1.0)
        mids = (edges[:-1] + edges[1:]) / 2 / scale
        for label, (mean, std) in values.items():
            if use_lethargy:
                mean, std = mean / lethargy, std / lethargy
            ax.stairs(mean, edges / scale, label=label)
            ax.errorbar(mids, mean, yerr=std, fmt="none", ecolor="grey", elinewidth=0.6)
        if log_x is None:  # a spectrum over decades reads best on a log axis
            log_x = edges[0] > 0 and top / edges[0] > 1e3
        ax.set_xlabel(f"Energy [{unit}]")
        ax.set_ylabel("Tally value per unit lethargy" if use_lethargy else "Tally value per bin")
    elif isinstance(filt, openmc.MeshFilter):
        plot_type = "mesh map"
        mesh = filt.mesh
        if not isinstance(mesh, openmc.RegularMesh):
            raise PlotError(f"Only regular meshes can be mapped; this is a {type(mesh).__name__}.")
        dims = [int(d) for d in mesh.dimension]
        label, (mean, _) = next(iter(values.items()))
        grid = mean.reshape(dims, order="F")  # OpenMC orders mesh bins with x fastest
        if grid.ndim == 3:
            title += f", middle z layer ({dims[2] // 2 + 1} of {dims[2]})"
            grid = grid[:, :, dims[2] // 2]
        elif grid.ndim == 1:
            grid = grid[:, None]
        lower, upper = np.asarray(mesh.lower_left, float), np.asarray(mesh.upper_right, float)
        if lower.size == 1:
            lower, upper = np.append(lower, 0.0), np.append(upper, 1.0)
        norm = matplotlib.colors.LogNorm() if log_y and np.any(grid > 0) else None
        image = ax.imshow(
            grid.T, origin="lower", extent=(lower[0], upper[0], lower[1], upper[1]),
            norm=norm, interpolation="nearest",
        )
        fig.colorbar(image, ax=ax, label=label)
        ax.set_xlabel("x [cm]")
        ax.set_ylabel("y [cm]")
        ax.set_aspect("equal")
        log_x, log_y = False, False  # the colour scale carries log_y
    elif isinstance(filt, (openmc.CellFilter, openmc.MaterialFilter, openmc.UniverseFilter,
                           openmc.SurfaceFilter)):
        plot_type = "bar chart"
        kind = type(filt).__name__.removesuffix("Filter").lower()
        bins = [f"{kind} {b}" for b in np.asarray(filt.bins).ravel()]
        x = np.arange(len(bins))
        n = len(values)
        for i, (label, (mean, std)) in enumerate(values.items()):
            ax.bar(x + (i - (n - 1) / 2) * 0.8 / n, mean, 0.8 / n, yerr=std, capsize=2, label=label)
        ax.set_xticks(x, bins, rotation=45 if len(bins) > 6 else 0, ha="right" if len(bins) > 6 else "center")
        ax.set_ylabel("Tally value")
        log_x = False
    else:
        raise PlotError(f"Tally {t.id} has a {type(filt).__name__}; plots support energy, mesh, "
                        "cell, material, universe and surface filters.")

    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if plot_type != "mesh map" and len(values) > 1:
        ax.legend()
    elif plot_type != "mesh map":
        ax.set_ylabel(f"{ax.get_ylabel()}: {next(iter(values))}")
    ax.set_title(title)
    fig.savefig(workdir / RESULTS_PLOT, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {"results_plot": RESULTS_PLOT, "tally": int(t.id), "tally_name": t.name or "",
            "plot_type": plot_type, "series": list(values)}


def main(
    workdir: Path, plot_only: bool = False, plot_results: bool = False, validate_only: bool = False
) -> int:
    """Run the script and OpenMC. With plot_only, build the model and plot its
    geometry instead; with plot_results, plot a tally from statepoint.h5 (no
    script); with validate_only, build the model and check it (validate()).
    Plot options come from plot_options.json."""
    if plot_results:
        options_path = workdir / PLOT_OPTIONS
        options = json.loads(options_path.read_text()) if options_path.is_file() else {}
        try:
            return _write(workdir, {"status": "success", **plot_tally(workdir, **options)})
        except PlotError as exc:
            return _error(workdir, "plot", str(exc))
        except Exception:
            return _error(workdir, "plot", traceback.format_exc(limit=4))

    script = workdir / SCRIPT
    if not script.is_file():
        return _error(workdir, "script", f"{SCRIPT} not found in {workdir}")

    real_run = _intercept_runs()
    start = time.monotonic()
    try:
        runpy.run_path(str(script), run_name="__main__")
    except RunRequested:
        pass  # the model is exported; the run happens below
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return _error(workdir, "script", f"The script exited with status {exc.code}.")
    except Exception:
        # The traceback is what lets the orchestrator fix the script and retry.
        return _error(workdir, "script", traceback.format_exc(limit=6))

    if not any((workdir / f).is_file() for f in INPUT_FILES):
        return _error(
            workdir,
            "script",
            "The script produced no OpenMC XML inputs. "
            "End it with model.export_to_model_xml().",
        )
    if validate_only:
        try:
            return _write(workdir, validate(workdir, real_run))
        except Exception:
            return _error(workdir, "validate", traceback.format_exc(limit=6))
    if plot_only:
        options_path = workdir / PLOT_OPTIONS
        options = json.loads(options_path.read_text()) if options_path.is_file() else {}
        try:
            return _write(workdir, {"status": "success", **plot_geometry(workdir, **options)})
        except Exception:
            return _error(workdir, "plot", traceback.format_exc(limit=4))

    too_large = check_budget(workdir)
    if too_large:
        return _error(workdir, "budget", too_large)

    if real_run is None:
        return _error(workdir, "openmc", "OpenMC is not installed in this Python environment.")
    try:
        real_run(cwd=str(workdir))
    except Exception as exc:  # openmc.run raises on a non-zero exit
        return _error(workdir, "openmc", str(exc))

    statepoint = _newest_statepoint(workdir)
    if statepoint is None:
        return _error(workdir, "openmc", "OpenMC finished but wrote no statepoint file.")
    try:
        result = summarize(statepoint, workdir, time.monotonic() - start)
    except Exception:
        return _error(workdir, "statepoint", traceback.format_exc(limit=4))
    try:
        result["geometry_plot"] = plot_geometry(workdir)["geometry_plot"]
    except Exception as exc:
        result["plot_error"] = f"{type(exc).__name__}: {exc}"
    return _write(workdir, result)


if __name__ == "__main__":
    workdir = Path(sys.argv[1]).resolve()
    # Relative paths in the user's script resolve inside the workdir.
    os.chdir(workdir)
    flags = sys.argv[2:]
    sys.exit(main(workdir, plot_only="--plot" in flags, plot_results="--plot-results" in flags,
                  validate_only="--validate" in flags))
