"""Run one OpenMC model script and summarize the result.

Usage (inside the container, from the OpenMC conda env, never prometheus_api's):

    /opt/openmc/bin/python /app/runner.py <workdir>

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


def _shade_void(model, ax) -> None:
    """Paint void cells pale grey on Model.plot's image and add "Void" to its legend.
    Points outside the geometry stay white."""
    import numpy as np
    from matplotlib.patches import Patch

    image = ax.images[0]
    x_min, x_max, y_min, y_max = image.get_extent()
    rgb = np.array(image.get_array())
    # The same slice Model.plot drew: same centre, width and pixels. Its z follows
    # Model.plot's rule: 0 if the geometry is unbounded in x or y, else the centre.
    box = model.bounding_box
    xy_bounded = np.all(np.isfinite([box.lower_left[:2], box.upper_right[:2]]))
    z = float(np.nan_to_num(box.center[2])) if xy_bounded else 0.0
    id_map, _ = model.slice_data(
        origin=((x_min + x_max) / 2, (y_min + y_max) / 2, z),
        width=(x_max - x_min, y_max - y_min),
        pixels=(rgb.shape[1], rgb.shape[0]),
        basis="xy",
        include_properties=False,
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


def plot_geometry(workdir: Path) -> str:
    """Draw an x-y slice through the geometry's centre, coloured by material, with a
    legend. Returns the file name."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        # Reloading the model re-uses the IDs the script already created.
        warnings.simplefilter("ignore")
        model = _load_model(workdir)
        materials = model.materials or model.geometry.get_all_materials().values()
        # OpenMC takes RGB as 0-255 integers; matplotlib's palettes are 0-1 floats.
        palette = [tuple(round(255 * c) for c in rgb) for rgb in plt.get_cmap("tab20").colors]
        colors = {m: palette[i % len(palette)] for i, m in enumerate(materials)}
        ax = model.plot(
            basis="xy", pixels=PLOT_PIXELS, color_by="material", colors=colors, legend=True
        )
        _shade_void(model, ax)
    ax.set_title("Geometry, x-y slice (coloured by material)")
    ax.figure.savefig(workdir / PLOT, dpi=100, bbox_inches="tight")
    plt.close(ax.figure)
    return PLOT


def main(workdir: Path) -> int:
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
        result["geometry_plot"] = plot_geometry(workdir)
    except Exception as exc:
        result["plot_error"] = f"{type(exc).__name__}: {exc}"
    return _write(workdir, result)


if __name__ == "__main__":
    workdir = Path(sys.argv[1]).resolve()
    # Relative paths in the user's script resolve inside the workdir.
    os.chdir(workdir)
    sys.exit(main(workdir))
