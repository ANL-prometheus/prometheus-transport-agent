"""Run one OpenMC model script and summarize the result.

Usage (inside the container, from the OpenMC conda env, never prometheus_api's):

    /opt/openmc/bin/python /app/runner.py <workdir>

The working directory holds ``model.py``, the user's (or orchestrator's) script.
The script builds the model and exports the XML inputs. A call to
``model.run()`` or ``openmc.run()`` in the script is intercepted: the model is
exported and the script stops there. The runner then checks the run's size
against OPENMC_MAX_PARTICLE_HISTORIES, runs OpenMC itself, and writes
``result.json`` next to the script:

    {"status": "success", "keff": 1.16, "keff_std": 0.0005, "statepoint": "...", ...}
    {"status": "error", "error": "...", "stage": "script" | "budget" | "openmc" | "statepoint"}

The size check is a guard against oversized requests, not a security boundary:
a script can still start OpenMC some other way. The agent's wall-clock limit
bounds those runs.

The agent reads only ``result.json``; stdout and stderr are captured by the agent.
"""

import json
import os
import runpy
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT = "model.py"
RESULT = "result.json"
INPUT_FILES = ("model.xml", "settings.xml")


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


def summarize(statepoint: Path, workdir: Path, runtime_s: float) -> dict:
    """The numbers the agent returns, read from one statepoint file."""
    import openmc

    with openmc.StatePoint(statepoint) as sp:
        result = {
            "status": "success",
            # Statepoint values are NumPy scalars; JSON needs plain Python types.
            "run_mode": str(sp.run_mode),
            "batches": int(sp.n_batches),
            "inactive": int(sp.n_inactive),
            "particles": int(sp.n_particles),
            "openmc_version": ".".join(str(int(v)) for v in sp.version),
            "statepoint": str(statepoint.relative_to(workdir)),
            "runtime_s": round(runtime_s, 2),
        }
        if sp.run_mode == "eigenvalue" and sp.keff is not None:
            result["keff"] = float(sp.keff.n)
            result["keff_std"] = float(sp.keff.s)
    return result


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
        return _write(workdir, summarize(statepoint, workdir, time.monotonic() - start))
    except Exception:
        return _error(workdir, "statepoint", traceback.format_exc(limit=4))


if __name__ == "__main__":
    workdir = Path(sys.argv[1]).resolve()
    # Relative paths in the user's script resolve inside the workdir.
    os.chdir(workdir)
    sys.exit(main(workdir))
