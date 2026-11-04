"""Run one OpenMC model script and summarize the result.

Usage (inside the container, from the OpenMC conda env, never prometheus_api's):

    /opt/openmc/bin/python /app/runner.py <workdir>

The working directory holds ``model.py``, the user's (or orchestrator's) script.
The script builds the model and either exports the XML inputs or calls
``model.run()`` itself. If it leaves no statepoint, this runner runs OpenMC on
the exported XML. It then writes ``result.json`` next to the script:

    {"status": "success", "keff": 1.16, "keff_std": 0.0005, "statepoint": "...", ...}
    {"status": "error", "error": "...", "stage": "script" | "openmc" | "statepoint"}

The agent reads only ``result.json``; stdout and stderr are captured by the agent.
"""

import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

SCRIPT = "model.py"
RESULT = "result.json"
INPUT_FILES = ("model.xml", "settings.xml")


def _write(workdir: Path, result: dict) -> int:
    (workdir / RESULT).write_text(json.dumps(result, indent=2))
    return 0 if result["status"] == "success" else 1


def _error(workdir: Path, stage: str, message: str) -> int:
    return _write(workdir, {"status": "error", "stage": stage, "error": message})


def _newest_statepoint(workdir: Path) -> Path | None:
    statepoints = sorted(workdir.rglob("statepoint.*.h5"), key=lambda p: p.stat().st_mtime)
    return statepoints[-1] if statepoints else None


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

    start = time.monotonic()
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return _error(workdir, "script", f"The script exited with status {exc.code}.")
    except Exception:
        # The traceback is what lets the orchestrator fix the script and retry.
        return _error(workdir, "script", traceback.format_exc(limit=6))

    if _newest_statepoint(workdir) is None:
        if not any((workdir / f).is_file() for f in INPUT_FILES):
            return _error(
                workdir,
                "script",
                "The script produced neither a statepoint nor OpenMC XML inputs. "
                "End it with model.export_to_model_xml() or model.run().",
            )
        import openmc

        try:
            openmc.run(cwd=str(workdir))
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
