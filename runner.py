"""Run one OpenMC model script and summarize the result.

Usage (inside the container, from the OpenMC conda env, never prometheus_api's):

    /opt/openmc/bin/python /app/runner.py <workdir>
    /opt/openmc/bin/python /app/runner.py <workdir> --plot   # plot only, no transport
    /opt/openmc/bin/python /app/runner.py <workdir> --plot-results   # plot a tally
    /opt/openmc/bin/python /app/runner.py <workdir> --validate   # check a built model
    /opt/openmc/bin/python /app/runner.py <workdir> --estimate   # a pilot, to estimate a run

The working directory holds ``model.py``, the user's (or orchestrator's) script.
The script builds the model and exports the XML inputs. A call to
``model.run()`` or ``openmc.run()`` in the script is intercepted: the model is
exported and the script stops there. The runner then checks the run's size
against OPENMC_MAX_PARTICLE_HISTORIES, runs OpenMC itself, and writes
``result.json`` next to the script:

    {"status": "success", "keff": 1.16, "keff_std": 0.0005, "statepoint": "...",
     "estimators": {...}, "tallies": [...], ...}
    {"status": "error", "error": "...", "stage": "script" | "budget" | "openmc" | "statepoint"}

The size check is a guard against oversized requests, not a security boundary:
a script can still start OpenMC some other way. The agent's wall-clock limit
bounds those runs.

Geometry plots are drawn only on request (``--plot``).

The agent reads only ``result.json``; stdout and stderr are captured by the agent.
"""

import json
import math
import os
import re
import runpy
import statistics
import sys
import time
import traceback
import warnings
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

SCRIPT = "model.py"
RESULT = "result.json"
INPUT_FILES = ("model.xml", "settings.xml")
PLOT_OPTIONS = "plot_options.json"  # plot modes: the options for the plot
RUN_OPTIONS = "run_options.json"  # run mode: run size, targets and seed from the request
STATEPOINT = "statepoint.h5"  # results-plot mode: the statepoint to plot from
PLOT_PIXELS = (1200, 1200)
DPI = 200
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


RUN_SETTINGS = ("particles", "batches", "inactive")
PCM = 1e-5  # k-eff targets are given in pcm


def _history_limit() -> int:
    """OPENMC_MAX_PARTICLE_HISTORIES; 0 means no limit."""
    return int(float(os.getenv("OPENMC_MAX_PARTICLE_HISTORIES") or 0))


def _set(parent: ET.Element, tag: str, value) -> None:
    element = parent.find(tag)
    if element is None:
        element = ET.SubElement(parent, tag)
    element.text = str(value)


def _fresh(parent: ET.Element, tag: str) -> ET.Element:
    """An empty child element in place of any the script wrote."""
    for old in parent.findall(tag):
        parent.remove(old)
    return ET.SubElement(parent, tag)


def apply_run_options(workdir: Path) -> tuple[str | None, dict]:
    """Apply run_options.json to the exported XML: the run size (particles, batches,
    inactive), precision targets (OpenMC's triggers) and the seed. Only those
    elements change, so the model itself can't, and the script is never touched.

    Returns (why the options can't be applied, or None; what was applied:
    options, the script's own values of the overridden size settings,
    max_batches for a target, and the input files that changed)."""
    path = workdir / RUN_OPTIONS
    if not path.is_file():
        return None, {}
    options = json.loads(path.read_text())
    combined = (workdir / "model.xml").is_file()
    xml = workdir / ("model.xml" if combined else "settings.xml")
    if not xml.is_file():
        return "The script exported no settings to change.", {}
    tree = ET.parse(xml)
    root = tree.getroot()
    settings = root if root.tag == "settings" else root.find("settings")
    if settings is None:
        return "The exported model has no settings to change.", {}
    fixed_source = (settings.findtext("run_mode") or "").strip() == "fixed source"
    if "inactive" in options and fixed_source:
        return "Inactive batches apply to eigenvalue runs only; leave inactive out.", {}
    if "keff_uncertainty_pcm" in options and fixed_source:
        return ("A k-eff target applies to eigenvalue runs only; use tally_relative_error "
                "for a fixed-source run."), {}
    applied = {"options": options, "script_settings": {}, "edited": [xml.name]}
    for key in RUN_SETTINGS:
        if key in options:
            element = settings.find(key)
            if element is not None and (element.text or "").strip():
                applied["script_settings"][key] = int(float(element.text))
            _set(settings, key, int(options[key]))
    if "seed" in options:
        _set(settings, "seed", int(options["seed"]))
    try:
        particles = int(float(settings.findtext("particles")))
        batches = int(settings.findtext("batches"))
        inactive = int(settings.findtext("inactive") or 0)
    except (TypeError, ValueError):
        return "The run settings need particles and batches; set them in the script or the request.", {}
    if inactive >= batches:
        return f"There must be more batches ({batches}) than inactive batches ({inactive}).", {}

    tally_tree = None
    keff_target, tally_target = options.get("keff_uncertainty_pcm"), options.get("tally_relative_error")
    if keff_target or tally_target:
        limit = _history_limit()
        max_batches = int(options.get("max_batches") or (limit // particles if limit > 0 else 10 * batches))
        if max_batches <= batches:
            if "max_batches" in options:
                return f"max_batches ({max_batches}) must be larger than the run's {batches} batches.", {}
            return (f"A target needs room for more than the run's {batches} batches, but the limit of "
                    f"{limit:,} particle histories allows at most {max_batches} batches of "
                    f"{particles:,} particles. Use fewer particles per batch."), {}
        trigger = _fresh(settings, "trigger")
        _set(trigger, "active", "true")
        _set(trigger, "max_batches", max_batches)
        applied["max_batches"] = max_batches
        if keff_target:
            keff = _fresh(settings, "keff_trigger")
            _set(keff, "type", "std_dev")
            _set(keff, "threshold", f"{keff_target * PCM:.6g}")
        if tally_target:
            if combined:
                tallies = root.find("tallies")
            elif (workdir / "tallies.xml").is_file():
                tally_tree = ET.parse(workdir / "tallies.xml")
                tallies = tally_tree.getroot()
            else:
                tallies = None
            tally_elements = tallies.findall("tally") if tallies is not None else []
            if not tally_elements:
                return "tally_relative_error needs tallies, and the model has none.", {}
            for tally in tally_elements:
                for old in tally.findall("trigger"):
                    tally.remove(old)
                # Bins that score nothing (e.g. mesh cells outside the fuel) can't meet it.
                ET.SubElement(tally, "trigger", {
                    "type": "rel_err", "threshold": f"{tally_target:.6g}", "ignore_zeros": "true"})
    tree.write(xml)
    if tally_tree is not None:
        tally_tree.write(workdir / "tallies.xml")
        applied["edited"].append("tallies.xml")
    return None, applied


def check_budget(workdir: Path) -> str | None:
    """Why the run is too large to start, or None if it is within the limit. A run
    with a target (active triggers) may run up to its max_batches."""
    limit = _history_limit()
    settings = _settings(workdir)
    if limit <= 0 or settings is None:
        return None
    try:
        particles = int(float(settings.findtext("particles")))
        batches = int(float(settings.findtext("batches")))
    except (TypeError, ValueError):
        return None  # missing or odd settings: OpenMC reports those itself
    trigger = settings.find("trigger")
    if trigger is not None and (trigger.findtext("active") or "").strip().lower() == "true":
        try:
            max_batches = int(float(trigger.findtext("max_batches")))
        except (TypeError, ValueError):
            max_batches = batches
        if max_batches > batches:
            if particles * max_batches <= limit:
                return None
            return (
                f"To reach its target the run may take up to {particles * max_batches:,} particle "
                f"histories ({max_batches} batches x {particles:,} particles); the limit is "
                f"{limit:,}. Use a smaller max_batches or fewer particles per batch."
            )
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


def _filter_label(f) -> str:
    """e.g. 'MeshFilter (136x136x1 bins)' or 'EnergyFilter (1 bin)': a tally can be
    plotted when only one of its filters has more than one bin."""
    mesh = getattr(f, "mesh", None)
    if mesh is not None and getattr(mesh, "dimension", None) is not None:
        size = "x".join(str(int(d)) for d in mesh.dimension) + " bins"
    else:
        size = f"{f.num_bins} bin" + ("" if f.num_bins == 1 else "s")
    return f"{type(f).__name__} ({size})"


def mesh_uncertainty(tally) -> dict:
    """Relative statistical uncertainty over a mesh tally's bins: median and 95th
    percentile over the scored bins, and the share of bins that scored nothing."""
    import numpy as np

    mean = np.asarray(tally.mean, float).ravel()
    std = np.asarray(tally.std_dev, float).ravel()
    scored = mean > 0
    if not scored.any():
        return {"scored_fraction": 0.0}
    rel = std[scored] / mean[scored]
    return {
        "median_relative": _finite(np.median(rel)),
        "p95_relative": _finite(np.percentile(rel, 95)),
        "unscored_fraction": _finite(1 - scored.mean()),
    }


def max_relative_error(tally) -> float | None:
    """The largest relative error over the bins that scored, as OpenMC's rel_err
    trigger with ignore_zeros measures it; None if nothing scored."""
    import numpy as np

    mean = np.abs(np.asarray(tally.mean, float)).ravel()
    std = np.asarray(tally.std_dev, float).ravel()
    scored = mean > 0
    if not scored.any():
        return None
    return _finite(np.nanmax(std[scored] / mean[scored]))


def summarize_tally(tally) -> dict:
    """One tally's description, plus its values when it is small."""
    summary = {
        "id": int(tally.id),
        "name": tally.name or "",
        "scores": [str(s) for s in tally.scores],
        "nuclides": [str(n) for n in tally.nuclides],
        "filters": [_filter_label(f) for f in tally.filters],
        "max_relative_error": max_relative_error(tally),
    }
    if any(type(f).__name__ == "MeshFilter" for f in tally.filters):
        summary["uncertainty"] = mesh_uncertainty(tally)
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


def threads() -> int:
    """OpenMC's threads: OMP_NUM_THREADS (the agent sets it), else every CPU."""
    return int(os.getenv("OMP_NUM_THREADS") or os.cpu_count() or 1)


def measured_rates(sp) -> dict:
    """Initialization time and particles per second in inactive and active
    batches, from the statepoint's runtime breakdown."""
    runtime = sp.runtime
    inactive = int(sp.n_inactive or 0)  # None for fixed source
    active = int(sp.current_batch) - inactive

    def rate(batches: int, seconds) -> float | None:
        return round(sp.n_particles * batches / seconds) if batches > 0 and seconds else None

    return {
        "initialization_s": round(float(runtime.get("total initialization", 0)), 2),
        "inactive_rate": rate(inactive, runtime.get("inactive batches")),
        "active_rate": rate(active, runtime.get("active batches")),
    }


def summarize(statepoint: Path, workdir: Path, runtime_s: float) -> dict:
    """The numbers the agent returns, read from one statepoint file."""
    import openmc

    with openmc.StatePoint(statepoint) as sp:
        result = {
            "status": "success",
            # Statepoint values are NumPy scalars; JSON needs plain Python types.
            "run_mode": str(sp.run_mode),
            # Batches run: a run with a target (triggers) goes past n_batches.
            "batches": int(sp.current_batch),
            # Fixed-source runs have no inactive batches (OpenMC gives None).
            "inactive": int(sp.n_inactive) if sp.n_inactive is not None else None,
            "particles": int(sp.n_particles),
            "seed": int(sp.seed),
            "openmc_version": ".".join(str(int(v)) for v in sp.version),
            "statepoint": str(statepoint.relative_to(workdir)),
            "runtime_s": round(runtime_s, 2),
        }
        # What the run cost: the wall time (script and OpenMC) on this many threads.
        result["cost"] = {"wall_time_s": round(runtime_s, 1), "threads": threads(),
                          "core_hours": round(runtime_s * threads() / 3600, 4), **measured_rates(sp)}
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


def targets_reached(result: dict, applied: dict) -> dict:
    """For each precision target asked for: the target, the value reached, and
    whether it was met; with the batches run and the most allowed."""
    options, targets = applied.get("options") or {}, {}
    if "keff_uncertainty_pcm" in options:
        std = result.get("keff_std")
        reached = None if std is None else round(std / PCM, 1)
        targets["keff_uncertainty_pcm"] = {
            "target": options["keff_uncertainty_pcm"], "reached": reached,
            "met": reached is not None and reached <= options["keff_uncertainty_pcm"]}
    if "tally_relative_error" in options:
        worst = max(((t["max_relative_error"], t.get("name") or f"tally {t['id']}")
                     for t in result.get("tallies") or [] if t.get("max_relative_error") is not None),
                    default=(None, None))
        targets["tally_relative_error"] = {
            "target": options["tally_relative_error"], "reached": worst[0], "tally": worst[1],
            "met": worst[0] is not None and worst[0] <= options["tally_relative_error"]}
    if targets:
        targets["batches_run"] = result.get("batches")
        targets["max_batches"] = applied.get("max_batches")
    return targets


def _load_model(workdir: Path):
    import openmc

    if (workdir / "model.xml").is_file():
        return openmc.Model.from_model_xml(workdir / "model.xml")
    return openmc.Model.from_xml(
        geometry=workdir / "geometry.xml",
        materials=workdir / "materials.xml",
        settings=workdir / "settings.xml",
        tallies=workdir / "tallies.xml",  # optional: skipped if absent
        plots=workdir / "plots.xml",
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


# --- Plot style -----------------------------------------------------------------------

FONT_DIR = Path("/opt/fonts")  # Fira Sans, installed by the Dockerfile
FONT = "Fira Sans"
STYLE = {
    "font.family": [FONT, "DejaVu Sans"],  # DejaVu (matplotlib's own) if Fira is missing
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.sf": FONT,
    "mathtext.cal": FONT,  # otherwise matplotlib looks for a cursive font
    "mathtext.tt": "DejaVu Sans Mono",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "figure.figsize": (8, 6.5),
}
OUTLINE_COLOR = "#1a1a1a"


@contextmanager
def _figure_style():
    """matplotlib (headless) with the agent's plot style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for font in sorted(FONT_DIR.glob("*.ttf")):
        font_manager.fontManager.addfont(str(font))
    with warnings.catch_warnings(), plt.rc_context(STYLE):
        warnings.filterwarnings("ignore", message="findfont")  # the DejaVu fallback
        yield plt


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def flux_cmap():
    """cmocean's balance colormap (blue, white, red); matplotlib's RdBu_r without it."""
    try:
        with warnings.catch_warnings():  # cmocean trips matplotlib deprecation warnings
            warnings.simplefilter("ignore")
            import cmocean

        return cmocean.cm.balance
    except ImportError:
        import matplotlib

        return matplotlib.colormaps["RdBu_r"]


def series_colors() -> list:
    """Line and bar colours that match the flux maps: deep blue, red, then lighter."""
    cmap = flux_cmap()
    return [cmap(x) for x in (0.12, 0.88, 0.3, 0.7, 0.02, 0.98)]


# Material colours by kind (RGB 0-255), so the same kind of material looks the same
# in every plot. Fuel shades from orange to deep red with enrichment.
MATERIAL_COLORS = {
    "water": (74, 144, 217),
    "heavy water": (52, 101, 164),
    "zirconium": (184, 188, 194),
    "steel": (127, 133, 140),
    "absorber": (35, 35, 35),
    "graphite": (90, 90, 90),
    "concrete": (200, 179, 138),
    "gas": (232, 240, 245),
    "lead": (98, 106, 128),
}
FUEL_LOW, FUEL_HIGH = (247, 178, 103), (178, 24, 43)  # natural U ... 20% and above
OTHER_COLORS = [(141, 160, 203), (166, 216, 84), (231, 138, 195), (255, 217, 47),
                (102, 194, 165), (229, 196, 148), (179, 179, 179), (252, 141, 98)]


def material_kind(material) -> tuple[str, float]:
    """(kind, enrichment) from the material's name, nuclides and S(a,b) tables.
    Enrichment is the U-235 (or fissile Pu) atom fraction of U (or Pu), for fuel."""
    name = (material.name or "").lower()
    try:
        density = float(material.get_mass_density())
    except Exception:
        density = None
    atoms = {}
    for n in material.nuclides:
        atoms[n.name] = atoms.get(n.name, 0.0) + float(n.percent)
    by_element = {}
    for nuc, frac in atoms.items():
        el = _element(nuc)
        by_element[el] = by_element.get(el, 0.0) + frac
    total = sum(by_element.values()) or 1.0
    share = {el: f / total for el, f in by_element.items()}
    sab = " ".join(n for n, _ in material._sab).lower()

    if "U" in share or "Pu" in share:
        heavy = share.get("U", 0.0) + share.get("Pu", 0.0)
        fissile = sum(atoms.get(n, 0.0) for n in ("U235", "U233", "Pu239", "Pu241"))
        heavy_atoms = sum(f for n, f in atoms.items() if _element(n) in ("U", "Pu"))
        if heavy > 0.05 or "fuel" in name:
            return "fuel", fissile / heavy_atoms if heavy_atoms else 0.0
    if "d_in_d2o" in sab or "heavy water" in name or share.get("H", 0) == 0 and "H2" in atoms:
        return "heavy water", 0.0
    if "h_in_h2o" in sab or any(w in name for w in ("water", "moderator", "coolant", "h2o")):
        return "water", 0.0
    if "graphite" in sab or "graphite" in name or set(share) == {"C"}:
        return "graphite", 0.0
    if (share.get("B", 0) > 0.3 or {"Ag", "In", "Cd"} <= set(share) or share.get("Hf", 0) > 0.5
            or any(w in name for w in ("b4c", "absorber", "control", "poison"))):
        return "absorber", 0.0
    if share.get("Zr", 0) > 0.5 or "zirc" in name or "zr" in name.split():
        return "zirconium", 0.0
    if share.get("Fe", 0) > 0.4 or "steel" in name or "ss304" in name or "ss316" in name:
        return "steel", 0.0
    if share.get("Pb", 0) > 0.5:
        return "lead", 0.0
    if "concrete" in name or {"Si", "Ca", "O"} <= set(share):
        return "concrete", 0.0
    if (density is not None and density < 0.01) or any(
            w in name for w in ("air", "helium", "gas", "gap", "nitrogen", "argon")):
        return "gas", 0.0
    return "other", 0.0


def _blend(a, b, t: float):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def material_colors(materials) -> dict:
    """{material: RGB 0-255} by kind. Two materials of the same kind (and enrichment)
    get slightly different shades so the legend still tells them apart."""
    colors, used, others = {}, {}, 0
    for mat in materials:
        kind, enrichment = material_kind(mat)
        if kind == "fuel":
            # log scale from natural uranium (0.7%) to 20%
            t = (math.log(max(enrichment, 0.007)) - math.log(0.007)) / (math.log(0.2) - math.log(0.007))
            color = _blend(FUEL_LOW, FUEL_HIGH, min(max(t, 0.0), 1.0))
        elif kind == "other":
            color = OTHER_COLORS[others % len(OTHER_COLORS)]
            others += 1
        else:
            color = MATERIAL_COLORS[kind]
        repeat = used.get(color, 0)
        used[color] = repeat + 1
        if repeat:  # alternate darker and lighter shades
            step = 0.18 * ((repeat + 1) // 2)
            color = _blend(color, (0, 0, 0) if repeat % 2 else (255, 255, 255), min(step, 0.6))
        colors[mat] = color
    return colors


def _legend_outside(ax, handles=None) -> None:
    """The legend to the right of the plot, without a frame."""
    if handles is None:
        legend = ax.get_legend()
        handles = list(legend.legend_handles) if legend else []
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  borderaxespad=0.0, handlelength=1.4, handleheight=1.2)


MAX_OUTLINED_REGIONS = 300  # more distinct regions in a slice than this: no outlines


def draw_boundaries(ax, id_map, extent, *, color, linewidth, alpha=1.0) -> None:
    """Smooth lines along the material boundaries (and the geometry's edge) of a
    slice; each void cell counts as its own region. Cells of the same material
    (e.g. the water of neighbouring lattice elements) get no line between them.
    id_map is slice_data's (rows, cols, 3) id array, its first row the top."""
    import contourpy
    import numpy as np
    from matplotlib.collections import LineCollection

    cells, materials = id_map[..., 0], id_map[..., 2]
    regions = np.where(materials == VOID_MATERIAL, -1000 - cells, materials)
    regions[cells == OUTSIDE_GEOMETRY] = OUTSIDE_GEOMETRY
    ids = np.unique(regions)
    if len(ids) > MAX_OUTLINED_REGIONS:
        return
    rows, cols = regions.shape
    # Pixel centres in plot coordinates (row 0 is the top of the slice).
    x = extent[0] + (np.arange(cols) + 0.5) * (extent[1] - extent[0]) / cols
    y = extent[3] - (np.arange(rows) + 0.5) * (extent[3] - extent[2]) / rows
    lines = []
    for region in ids:
        if region == OUTSIDE_GEOMETRY:
            continue
        mask = (regions == region).astype(float)
        lines += contourpy.contour_generator(x, y, mask, line_type="Separate").lines(0.5)
    # Each boundary piece is its own line: drawn as one contour path, separate pieces
    # could be joined by faint straight lines across the plot.
    ax.add_collection(LineCollection(lines, colors=[color], linewidths=linewidth,
                                     alpha=alpha, zorder=3))


def _shade_void(id_map, ax) -> list:
    """Paint void cells pale grey on Model.plot's image. Points outside the geometry
    stay white. Returns the legend handles, with "Void" added if there is any."""
    import numpy as np
    from matplotlib.patches import Patch

    legend = ax.get_legend()
    handles = list(legend.legend_handles) if legend else []
    image = ax.images[0]
    rgb = np.array(image.get_array())
    void = (id_map[..., 2] == VOID_MATERIAL) & (id_map[..., 0] != OUTSIDE_GEOMETRY)
    if void.any():
        rgb[void] = VOID_COLOR
        image.set_data(rgb)
        handles.append(Patch(facecolor=VOID_COLOR, edgecolor="#999999", linewidth=0.5,
                             label="Void"))
    return handles


def plot_geometry(
    workdir: Path,
    basis: str = "xy",
    origin=None,
    width=None,
    color_by: str = "material",
    filename: str | None = None,
    show_overlaps: bool = False,
) -> dict:
    """Draw a slice of the geometry, coloured by material or cell, with cell
    boundaries outlined and a legend. By default it is the x-y slice through the
    centre of the geometry. Void cells are very pale grey; anything outside the
    geometry is white; with show_overlaps, overlapping cells are red. Returns the file
    name and the slice actually drawn."""
    if filename is None:  # e.g. geometry_xy.png, or geometry_xy_zoom.png for a closer view
        zoomed = origin is not None or width is not None
        filename = f"geometry_{basis}{'_zoom' if zoomed else ''}.png"
    with _figure_style() as plt, warnings.catch_warnings():
        # Reloading the model re-uses the IDs the script already created.
        warnings.simplefilter("ignore")
        model = _load_model(workdir)
        origin, width = slice_defaults(model, basis, origin, width)
        pixels = _pixels(width)
        if color_by == "cell":
            keys = list(model.geometry.get_all_cells().values())
            colors = {k: OTHER_COLORS[i % len(OTHER_COLORS)] for i, k in enumerate(keys)}
        else:
            keys = list(model.materials or model.geometry.get_all_materials().values())
            colors = material_colors(keys)
        _, ax = plt.subplots(figsize=(8, 8 * width[1] / width[0]) if width[1] < width[0]
                             else (8 * max(width[0] / width[1], 0.5), 8))
        ax = model.plot(
            basis=basis, origin=origin, width=width, pixels=pixels, axes=ax,
            color_by=color_by, colors=colors, legend=True, show_overlaps=show_overlaps,
        )
        id_map, _ = model.slice_data(
            origin=origin, width=width, pixels=pixels, basis=basis, include_properties=False
        )
        handles = _shade_void(id_map, ax)
        h, v, _ = BASIS_AXES[basis]
        extent = (origin[h] - width[0] / 2, origin[h] + width[0] / 2,
                  origin[v] - width[1] / 2, origin[v] + width[1] / 2)
        draw_boundaries(ax, id_map, extent, color=OUTLINE_COLOR, linewidth=0.4, alpha=0.7)
        _legend_outside(ax, handles)
        normal = "xyz"[BASIS_AXES[basis][2]]
        ax.set_title(
            f"{basis[0]}-{basis[1]} slice at {normal} = {origin[BASIS_AXES[basis][2]]:g} cm"
            + (" (cells)" if color_by == "cell" else "")
            + (", overlaps in red" if show_overlaps else "")
        )
        ax.set_xlabel(f"{basis[0]} [cm]")
        ax.set_ylabel(f"{basis[1]} [cm]")
        _save(ax.figure, workdir / filename)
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
    return _check("nuclear data", True, "Required nuclide and thermal scattering data are available.")


def _check_densities(materials: list[dict]) -> dict:
    bad = [m["name"] or f"material {m['id']}" for m in materials if not m["density_g_cm3"]]
    if bad:
        return _check("densities", False, f"No usable density: {', '.join(bad)}.")
    return _check("densities", True, "All materials have assigned densities.")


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
    return _check("overlaps in plots", True,
                  "No overlaps detected in the sampled central x-y and x-z slices.")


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
    run = f"{DEBUG_BATCHES} batches of {DEBUG_PARTICLES:,} particles"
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
    return [_check("overlaps", True, f"No overlaps detected during geometry-debug transport ({run})."),
            _check("lost particles", True, f"No lost particles in the geometry-debug test transport ({run})."),
            _check("short test run", True, f"{run[0].upper()}{run[1:]} completed in geometry-debug mode.")]




def _energy_text(f) -> str:
    import numpy as np

    edges = np.asarray(f.values, float)
    if f.num_bins == 1:
        return _energy_range(edges[0], edges[1])
    return f"{f.num_bins} energy groups, {_energy(edges[0])} to {_energy(edges[-1])}"


def describe_tallies(model) -> list[dict]:
    """Each tally as {name, scores, filters: [readable text]}, from the actual model."""
    import openmc

    names = {}
    for kind, items in (("cell", model.geometry.get_all_cells()),
                        ("material", model.geometry.get_all_materials()),
                        ("surface", model.geometry.get_all_surfaces())):
        names[kind] = {i: getattr(v, "name", "") or f"{kind} {i}" for i, v in items.items()}
    described = []
    for t in model.tallies:
        filters = []
        for f in t.filters:
            if isinstance(f, openmc.MeshFilter) and getattr(f.mesh, "dimension", None) is not None:
                dims = [int(d) for d in f.mesh.dimension]
                text = " × ".join(map(str, dims)) + " mesh"
                lower, upper = f.mesh.lower_left, f.mesh.upper_right
                if lower is not None and upper is not None and dims:
                    text += f", {(upper[0] - lower[0]) / dims[0] * 10:.3g} mm bins"
                filters.append(text)
            elif isinstance(f, (openmc.EnergyFilter, openmc.EnergyoutFilter)):
                filters.append(_energy_text(f))
            else:
                kind = type(f).__name__.removesuffix("Filter").lower()
                bins = [int(b) for b in f.bins] if kind in names else []
                labels = [names[kind].get(b, f"{kind} {b}") for b in bins]
                filters.append(", ".join(labels) if labels and len(labels) <= 3
                               else _filter_label(f))
        described.append({"name": t.name or f"tally {t.id}", "scores": [str(x) for x in t.scores],
                          "filters": filters})
    return described


def validate(workdir: Path, real_run, review_plots: bool = False) -> dict:
    """Check the exported model without running it for real. Every check is
    reported; the agent decides what to do about the failures. The x-y and x-z
    slices are drawn when overlaps are found (the evidence) or with review_plots."""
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
        tallies = describe_tallies(model)
    import openmc

    result = {"status": "success", "checks": checks, "materials": materials,
              "settings": settings, "tallies": tallies, "warnings": [],
              "openmc_version": openmc.__version__, "plots": []}
    # Plots and runs load the materials into OpenMC's library, which ends this
    # process on a missing nuclide or density: check those first.
    if not all(c["passed"] for c in checks[:2]):
        checks.append(_check("geometry and test run", False,
                             "Skipped: fix the nuclear data and densities first."))
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks.append(_check_plot_overlaps(model))
    overlaps = not checks[-1]["passed"]
    if review_plots or overlaps:
        # Overlaps in red: evidence for the user. A build of a good model gets no
        # plots (transport_plot_geometry draws them on request); a validation does.
        # The check used these same central slices, so only mark overlaps it found.
        for basis in ("xy", "xz"):
            try:
                result["plots"].append(plot_geometry(
                    workdir, basis=basis, filename=f"geometry_{basis}.png", show_overlaps=overlaps
                )["geometry_plot"])
            except Exception as exc:  # plots are extra: the checks are the result
                result["plot_error"] = f"{basis}: {type(exc).__name__}: {exc}"
    # Last: it changes the model's settings.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checks += _debug_run(_load_model(workdir), workdir, real_run)
    return result


# The estimate's pilot: a few batches with the model's tallies, at most this many
# particles per batch. Rates and the fall of the uncertainties are measured on it.
PILOT_PARTICLES = 1000
PILOT_INACTIVE = 2
PILOT_ACTIVE = 40
PILOT_DIR = "pilot"
COMBINED_TO_MEDIAN = 0.8  # see pilot_run


def pilot_run(workdir: Path, real_run, script_s: float) -> dict:
    """Run the exported model briefly, as it is but at the pilot's size and without
    triggers, and measure: initialization time, particles per second in inactive
    and active batches, and k-eff's and the tallies' uncertainties after the
    pilot's active batches. transport_estimate_run scales these to the run asked for."""
    import openmc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = _load_model(workdir)
    s = model.settings
    eigenvalue = s.run_mode == "eigenvalue"
    if not s.particles or not s.batches:
        return {"status": "error", "stage": "settings",
                "error": "The run settings need particles and batches; set them in the script or the request."}
    requested = {"run_mode": s.run_mode, "particles": int(s.particles), "batches": int(s.batches),
                 "inactive": int(s.inactive or 0) if eigenvalue else 0}
    if real_run is None:
        return {"status": "error", "stage": "openmc", "error": "OpenMC is not installed in this Python environment."}
    particles = min(requested["particles"], PILOT_PARTICLES)
    s.particles = particles
    if eigenvalue:
        s.inactive = PILOT_INACTIVE
    s.batches = (PILOT_INACTIVE if eigenvalue else 0) + PILOT_ACTIVE
    s.trigger_active = False  # the pilot's size is fixed
    pilot = workdir / PILOT_DIR
    pilot.mkdir(exist_ok=True)
    model.export_to_model_xml(pilot / "model.xml")
    try:
        real_run(output=False, cwd=str(pilot))
    except Exception as exc:
        message = " ".join(str(exc).split()).split(" ERROR: ")[0]  # OpenMC repeats it
        return {"status": "error", "stage": "openmc", "error": f"The pilot run failed: {message[-1500:]}"}
    statepoint = _newest_statepoint(pilot)
    if statepoint is None:
        return {"status": "error", "stage": "openmc", "error": "The pilot run wrote no statepoint file."}
    with openmc.StatePoint(statepoint) as sp:
        measured = {"particles": particles, "inactive": PILOT_INACTIVE if eigenvalue else 0,
                    "active": PILOT_ACTIVE, **measured_rates(sp)}
        if eigenvalue:
            # OpenMC's combined k-eff uncertainty is unreliable from a few batches (one
            # assembly pilot gave a third of the true value). The median of the three
            # estimators' is robust, and in full runs the combined one (which OpenMC's
            # trigger uses) came out at 0.7-0.9 times it (a pin cell, an assembly).
            stds = [e["std_dev"] for name, e in _global_estimators(sp).items()
                    if name.startswith("k-") and e["std_dev"] is not None]
            measured["keff_std"] = (_finite(COMBINED_TO_MEDIAN * statistics.median(stds))
                                    if stds else None)
        scored = [(error, t.name or f"tally {t.id}") for t in sp.tallies.values()
                  if (error := max_relative_error(t)) is not None]
        measured["max_relative_error"], measured["tally"] = max(scored, default=(None, None))
        measured["n_tallies"] = len(sp.tallies)
    return {"status": "success", "requested": requested, "pilot": measured,
            "script_s": round(script_s, 2), "threads": threads(), "history_limit": _history_limit()}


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


# Colour-bar labels for common scores; tallies are per source particle.
SCORE_LABELS = {
    "flux": "Flux [particle·cm / source particle]",
    "fission": "Fission rate [per source particle]",
    "nu-fission": "Neutron production [per source particle]",
    "absorption": "Absorption rate [per source particle]",
    "total": "Total reaction rate [per source particle]",
    "heating": "Heating [eV / source particle]",
    "kappa-fission": "Fission energy [eV / source particle]",
}
LOG_RANGE = 100.0  # mesh maps go to a log colour scale when max / median exceeds this
FROM_ZERO_BELOW = 0.5  # linear maps start at zero when their minimum is below this x max
SPECTRUM_LOG_RATIO = 30.0  # spectra get a log value axis when peak / median exceeds this


def _slug(text: str) -> str:
    """A file-name-safe version of a name: 'Thermal flux map' -> 'thermal_flux_map'."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60] or "plot"


def _spectrum_label(scores: list[str], per_lethargy: bool) -> str:
    """e.g. 'Flux per unit lethargy [particle·cm / source particle]'."""
    per = "per unit lethargy" if per_lethargy else "per energy bin"
    if len(set(scores)) == 1 and scores[0] in SCORE_LABELS:
        name, units = SCORE_LABELS[scores[0]].split(" [", 1)
        return f"{name} {per} [{units}"
    return f"Tally value {per} [per source particle]"


def score_is(label: str, score: str) -> bool:
    """Whether a series label ('flux' or 'flux (U235)') is for this score."""
    return label.split(" (")[0] == score


def _bin_names(filt, model) -> list[str]:
    """Bar labels: the cell/material/universe/surface names from the model, else ids."""
    import numpy as np

    kind = type(filt).__name__.removesuffix("Filter").lower()
    ids = [int(b) for b in np.asarray(filt.bins).ravel()]
    named = {}
    if model is not None:
        geometry = model.geometry
        named = {
            "cell": geometry.get_all_cells,
            "material": geometry.get_all_materials,
            "universe": geometry.get_all_universes,
            "surface": geometry.get_all_surfaces,
        }[kind]()
    return [getattr(named.get(i), "name", "") or f"{kind} {i}" for i in ids]


def _energy(value: float) -> str:
    for unit, scale in (("MeV", 1e6), ("keV", 1e3)):
        if value >= scale:
            return f"{value / scale:g} {unit}"
    return f"{value:g} eV"


def _energy_range(low: float, high: float) -> str:
    """'E < 0.625 eV' or '0.625 eV < E < 20 MeV'."""
    return f"E < {_energy(high)}" if low <= 0 else f"{_energy(low)} < E < {_energy(high)}"


def _outline_mesh(ax, model, lower, upper, z: float, alpha: float) -> None:
    """Draw the model's cell boundaries over a mesh map (x-y slice at z)."""
    width = (float(upper[0] - lower[0]), float(upper[1] - lower[1]))
    origin = (float(lower[0] + upper[0]) / 2, float(lower[1] + upper[1]) / 2, z)
    id_map, _ = model.slice_data(origin=origin, width=width, pixels=_pixels(width),
                                 basis="xy", include_properties=False)
    extent = (lower[0], upper[0], lower[1], upper[1])
    draw_boundaries(ax, id_map, extent, color=OUTLINE_COLOR, linewidth=0.4, alpha=alpha)


def plot_tally(
    workdir: Path,
    tally=None,
    score: str | None = None,
    nuclide: str | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    per_lethargy: bool | None = None,
    model=None,
) -> dict:
    """Plot one tally from the statepoint, choosing the plot from its filter: an
    energy spectrum, a mesh map, or a bar chart over cells/materials/surfaces. With
    the model, mesh maps show its material boundaries and bars are named."""
    import matplotlib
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

    title = t.name or f"Tally {t.id}"
    for f in fixed:
        kind = type(f).__name__.removesuffix("Filter").lower()
        if kind in ("cell", "material", "universe", "surface"):
            title += f", {_bin_names(f, model)[0]}"
        elif isinstance(f, openmc.EnergyFilter):
            title += f", {_energy_range(*np.asarray(f.values, float)[:2])}"
    colors = series_colors()
    outlined = False
    with _figure_style() as plt:
        if isinstance(filt, (openmc.EnergyFilter, openmc.EnergyoutFilter)):
            plot_type = "spectrum"
            fig, ax = plt.subplots(figsize=(9, 5.5))
            edges = np.asarray(filt.values, dtype=float)
            lethargy = np.log(edges[1:] / np.where(edges[:-1] > 0, edges[:-1], np.nan))
            if per_lethargy is None:  # flux spectra read best per unit lethargy
                per_lethargy = all(s == "flux" for _, s, _ in series)
            use_lethargy = per_lethargy and np.all(np.isfinite(lethargy))
            top = edges.max()
            unit, scale = "eV", 1.0  # resonances and thermal energies are discussed in eV
            plotted = []
            for i, (label, (mean, std)) in enumerate(values.items()):
                if use_lethargy:
                    mean, std = mean / lethargy, std / lethargy
                plotted.append(mean)
                color = colors[i % len(colors)]
                ax.stairs(mean + std, edges / scale, baseline=np.clip(mean - std, 0, None),
                          fill=True, color=color, alpha=0.25, linewidth=0)
                ax.stairs(mean, edges / scale, label=label if len(values) > 1 else "mean",
                          color=color, linewidth=1.6)
            if log_x is None:  # a spectrum over decades reads best on a log axis
                log_x = edges[0] > 0 and top / edges[0] > 1e3
            # Trim empty bins at both ends (e.g. a group structure up to 1 GeV).
            nonzero = np.flatnonzero(np.any([m > 0 for m, _ in values.values()], axis=0))
            if nonzero.size:
                lo, hi = edges[nonzero[0]] / scale, edges[nonzero[-1] + 1] / scale
                ax.set_xlim(lo, hi)
            if log_y is None:  # e.g. an uncollided source peak that dwarfs the rest
                shown = np.concatenate([m[m > 0] for m in plotted])
                log_y = shown.size > 0 and shown.max() / np.median(shown) > SPECTRUM_LOG_RATIO
            ax.set_xlabel(f"Energy [{unit}]")
            ax.set_ylabel(_spectrum_label([s for _, s, _ in series], use_lethargy))
            ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
            ax.set_axisbelow(True)
        elif isinstance(filt, openmc.MeshFilter):
            plot_type = "mesh map"
            fig, ax = plt.subplots(figsize=(8, 6.5))
            mesh = filt.mesh
            if not isinstance(mesh, openmc.RegularMesh):
                raise PlotError(f"Only regular meshes can be mapped; this is a {type(mesh).__name__}.")
            dims = [int(d) for d in mesh.dimension]
            label, (mean, _) = next(iter(values.items()))
            grid = mean.reshape(dims, order="F")  # OpenMC orders mesh bins with x fastest
            lower = np.asarray(mesh.lower_left, float)
            upper = np.asarray(mesh.upper_right, float)
            z = 0.0
            if grid.ndim == 3:
                layer = dims[2] // 2
                if dims[2] > 1:
                    title += f", z layer {layer + 1} of {dims[2]}"
                dz = (upper[2] - lower[2]) / dims[2]
                z = float(lower[2] + (layer + 0.5) * dz)
                grid = grid[:, :, layer]
            elif grid.ndim == 1:
                grid = grid[:, None]
            if lower.size == 1:
                lower, upper = np.append(lower, 0.0), np.append(upper, 1.0)
            positive = grid[grid > 0]
            if log_y is None:
                # Log only when the bulk of the map is decades below its peak (e.g. a
                # point source in a shield); low edges alone (vacuum corners) don't count.
                log_y = bool(positive.size) and positive.max() / np.median(positive) > LOG_RANGE
            relative = not log_y and positive.size and score_is(label, "flux")
            if relative:  # a linear flux map reads best relative to its mean
                grid = grid / positive.mean()
                positive = grid[grid > 0]
            if log_y and positive.size:
                # From the 1st percentile: a few near-empty bins don't add decades.
                norm = matplotlib.colors.LogNorm(np.percentile(positive, 1), positive.max(), clip=True)
            elif positive.size:
                # Linear from zero, so low flux is deep blue; a nearly flat map (e.g. a
                # reflected assembly) keeps its own range so its structure shows.
                top = float(grid.max())
                bottom = 0.0 if grid.min() < FROM_ZERO_BELOW * top else float(grid.min())
                norm = matplotlib.colors.Normalize(bottom, top)
            else:
                norm = None
            cmap = flux_cmap().with_extremes(bad=(1, 1, 1, 0))  # zero bins stay background
            image = ax.imshow(
                np.ma.masked_less_equal(grid.T, 0) if log_y else grid.T,
                origin="lower", extent=(lower[0], upper[0], lower[1], upper[1]),
                norm=norm, cmap=cmap,
                interpolation="nearest",  # the actual mesh bins, never smoothed
            )
            if model is not None and len(dims) >= 2:
                _outline_mesh(ax, model, lower, upper, z, alpha=0.45)
                outlined = True
            score_name = label.split(" (")[0]
            bar_label = "Relative flux (mean = 1)" if relative else SCORE_LABELS.get(score_name, label)
            fig.colorbar(image, ax=ax, label=bar_label,
                         fraction=0.046, pad=0.04)
            ax.set_xlabel("x [cm]")
            ax.set_ylabel("y [cm]")
            ax.set_aspect("equal")
            for side in ("top", "right"):
                ax.spines[side].set_visible(True)
            if len(values) > 1:
                title += f": {label}"
            log_x, log_y = False, False  # the colour scale carries log_y
        elif isinstance(filt, (openmc.CellFilter, openmc.MaterialFilter, openmc.UniverseFilter,
                               openmc.SurfaceFilter)):
            plot_type = "bar chart"
            fig, ax = plt.subplots(figsize=(9, 5.5))
            bins = _bin_names(filt, model)
            x = np.arange(len(bins))
            n = len(values)
            for i, (label, (mean, std)) in enumerate(values.items()):
                ax.bar(x + (i - (n - 1) / 2) * 0.8 / n, mean, 0.8 / n, yerr=std, capsize=3,
                       label=label, color=colors[i % len(colors)],
                       error_kw={"elinewidth": 1, "ecolor": "#333333"})
            rotate = len(bins) > 6 or max(len(b) for b in bins) > 12
            ax.set_xticks(x, bins, rotation=35 if rotate else 0, ha="right" if rotate else "center")
            ax.set_ylabel("Tally value [per source particle]")
            ax.grid(True, axis="y", color="#dddddd", linewidth=0.6)
            ax.set_axisbelow(True)
            log_x = False
        else:
            raise PlotError(f"Tally {t.id} has a {type(filt).__name__}; plots support energy, mesh, "
                            "cell, material, universe and surface filters.")

        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
            if plot_type == "spectrum":  # empty bins would stretch the axis down to 0
                shown = np.concatenate([m[m > 0] for m in plotted])
                if shown.size:
                    ax.set_ylim(bottom=shown.min() / 2)
        if plot_type == "spectrum":
            # Name the uncertainty band, which can be too thin to notice on its own.
            from matplotlib.patches import Patch

            handles, _ = ax.get_legend_handles_labels()
            band = colors[0] if len(values) == 1 else "#888888"
            handles.append(Patch(facecolor=band, alpha=0.25, label="±1σ"))
            ax.legend(handles=handles)
        elif plot_type != "mesh map" and len(values) > 1:
            ax.legend()
        elif plot_type != "mesh map":
            only = next(iter(values))
            ax.set_ylabel(SCORE_LABELS.get(only, ax.get_ylabel()))
        ax.set_title(title)
        filename = _slug(t.name or f"tally {t.id}") + ".png"
        _save(fig, workdir / filename)
    return {"results_plot": filename, "tally": int(t.id), "tally_name": t.name or "",
            "plot_type": plot_type, "series": list(values), "geometry_outlined": outlined}


def _model_for_plot(workdir: Path):
    """(model, None) from model.py, for outlines and names on a results plot, or
    (None, why not). The plot still works without it."""
    _intercept_runs()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                runpy.run_path(str(workdir / SCRIPT), run_name="__main__")
            except RunRequested:
                pass
            return _load_model(workdir), None
    except BaseException as exc:  # incl. SystemExit from the script
        return None, f"The script did not build the model: {type(exc).__name__}: {exc}"


def main(
    workdir: Path,
    plot_only: bool = False,
    plot_results: bool = False,
    validate_only: bool = False,
    review_plots: bool = False,
    estimate_only: bool = False,
) -> int:
    """Run the script and OpenMC. With plot_only, build the model and plot its
    geometry instead; with plot_results, plot a tally from statepoint.h5
    (and the model from model.py, if given); with validate_only, build the model and check it (validate()).
    Plot options come from plot_options.json."""
    if plot_results:
        options_path = workdir / PLOT_OPTIONS
        options = json.loads(options_path.read_text()) if options_path.is_file() else {}
        model, problem = None, None
        if (workdir / SCRIPT).is_file():
            model, problem = _model_for_plot(workdir)
        try:
            result = {"status": "success", **plot_tally(workdir, model=model, **options)}
            if problem:
                result["geometry_error"] = problem
            return _write(workdir, result)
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
    script_s = time.monotonic() - start
    if estimate_only:  # a short pilot of the run asked for: run_options.json sets its size
        problem, _ = apply_run_options(workdir)
        if problem:
            return _error(workdir, "settings", problem)
        try:
            return _write(workdir, pilot_run(workdir, real_run, script_s))
        except Exception:
            return _error(workdir, "estimate", traceback.format_exc(limit=4))
    if validate_only:
        try:
            return _write(workdir, validate(workdir, real_run, review_plots))
        except Exception:
            return _error(workdir, "validate", traceback.format_exc(limit=6))
    if plot_only:
        options_path = workdir / PLOT_OPTIONS
        options = json.loads(options_path.read_text()) if options_path.is_file() else {}
        try:
            return _write(workdir, {"status": "success", **plot_geometry(workdir, **options)})
        except Exception:
            return _error(workdir, "plot", traceback.format_exc(limit=4))

    problem, applied = apply_run_options(workdir)
    if problem:
        return _error(workdir, "settings", problem)
    if applied:
        # A malformed edit should fail here, clearly, not deep inside OpenMC.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _load_model(workdir)
        except Exception as exc:
            return _error(workdir, "settings",
                          f"The run settings could not be applied: {type(exc).__name__}: {exc}")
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
    if applied:  # settings from the request, not the script
        result["run_options"] = applied["options"]
        result["run_inputs"] = applied["edited"]  # the exact inputs, to reproduce the run
        if applied["script_settings"]:
            result["script_settings"] = applied["script_settings"]
        targets = targets_reached(result, applied)
        if targets:
            result["targets"] = targets
    return _write(workdir, result)


if __name__ == "__main__":
    workdir = Path(sys.argv[1]).resolve()
    # Relative paths in the user's script resolve inside the workdir.
    os.chdir(workdir)
    flags = sys.argv[2:]
    sys.exit(main(workdir, plot_only="--plot" in flags, plot_results="--plot-results" in flags,
                  validate_only="--validate" in flags, review_plots="--plots" in flags,
                  estimate_only="--estimate" in flags))
