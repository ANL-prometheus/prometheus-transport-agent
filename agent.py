# This file is part of Prometheus
# https://inl.gov/super-intelligence/prometheus/
#
# Copyright 2026 Battelle Energy Alliance, LLC
# All rights reserved, see NOTICE.txt for full restrictions
# https://github.com/idaholab/prometheus_core/blob/main/NOTICE.txt
#
# Licensed under the MIT License, please see LICENSE for details
# https://github.com/idaholab/prometheus_core/blob/main/LICENSE
#
# SPDX-License-Identifier: MIT

"""
Prometheus Transport Agent: OpenMC for the Prometheus platform (minimal, task 14.2.1).

Runs an OpenMC Monte Carlo model given as a Python script and returns k-eff
with its statistical uncertainty, plus the statepoint and the script as
artifacts. No model-building skills yet: the caller (usually the orchestrator)
writes the script.

The script runs in a separate process (runner.py, in the OpenMC conda env) as an
unprivileged user, with an environment that holds no platform secrets, in a
fresh working directory, under a wall-clock limit.
"""

import json
import logging
import os
import pwd
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from prometheus_api.agent import EventQueue, PrometheusAgent, PrometheusWorker, RequestContext
from prometheus_api.storage_client import ConnectionConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

OPENMC_PYTHON = os.getenv("OPENMC_PYTHON", "/opt/openmc/bin/python")
RUNNER = Path(__file__).with_name("runner.py")
# Empty runs the script as the agent's own user (local testing outside Docker).
RUN_USER = os.getenv("OPENMC_RUN_USER", "openmc")
MAX_SCRIPT_BYTES = 200_000
PROGRESS_INTERVAL_S = 5.0
OUTPUT_TAIL_CHARS = 3000


def run_timeout_s() -> float:
    return float(os.getenv("OPENMC_RUN_TIMEOUT_S") or 600)


def scrubbed_env(home: Path) -> dict[str, str]:
    """The only variables the model script sees: no platform or provider secrets."""
    env = {
        "PATH": f"{Path(OPENMC_PYTHON).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS", "4"),
    }
    if os.getenv("OPENMC_CROSS_SECTIONS"):
        env["OPENMC_CROSS_SECTIONS"] = os.environ["OPENMC_CROSS_SECTIONS"]
    return env


def tail(path: Path, chars: int = OUTPUT_TAIL_CHARS) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(errors="replace")
    return text[-chars:]


class OpenMCRunWorker(PrometheusWorker):
    """Runs runner.py on a worker thread and reports progress while it runs."""

    def __init__(self, workdir: Path, logdir: Path, timeout_s: float) -> None:
        super().__init__()
        self.workdir = workdir
        self.logdir = logdir
        self.timeout_s = timeout_s

    def run(self) -> dict[str, Any]:
        stdout_path, stderr_path = self.logdir / "stdout.log", self.logdir / "stderr.log"
        user_kwargs: dict[str, Any] = {}
        if RUN_USER:
            user_kwargs = {"user": RUN_USER, "group": RUN_USER}
        start = time.monotonic()
        outcome = "finished"
        with stdout_path.open("w") as out, stderr_path.open("w") as err:
            proc = subprocess.Popen(
                [OPENMC_PYTHON, str(RUNNER), str(self.workdir)],
                cwd=self.workdir,
                env=scrubbed_env(self.workdir),
                stdout=out,
                stderr=err,
                start_new_session=True,  # its own process group, so we can stop openmc too
                **user_kwargs,
            )
            while True:
                try:
                    proc.wait(timeout=PROGRESS_INTERVAL_S)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - start
                    if self.cancelled or elapsed > self.timeout_s:
                        outcome = "cancelled" if self.cancelled else "timed_out"
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                        break
                    self.emit_status_update(f"Running OpenMC… {elapsed:.0f} s")

        result_path = self.workdir / "result.json"
        return {
            "outcome": outcome,
            "returncode": proc.returncode,
            "elapsed_s": round(time.monotonic() - start, 1),
            "result": json.loads(result_path.read_text()) if result_path.is_file() else None,
            "stdout_tail": tail(stdout_path),
            "stderr_tail": tail(stderr_path),
        }


class PrometheusTransportAgent(PrometheusAgent):
    """Prometheus Transport Agent: runs OpenMC models."""

    async def _execute(
        self,
        params: dict[str, Any],
        context: RequestContext,
        event_queue: EventQueue,
    ) -> dict[str, Any]:
        if params.get("skill_id") not in (None, "transport_run_openmc"):
            return {"status": "error", "error": f"Unknown skill: {params.get('skill_id')}"}

        script = params.get("script")
        if not isinstance(script, str) or not script.strip():
            return {"status": "error", "error": "script is required: a complete OpenMC Python script"}
        if len(script.encode()) > MAX_SCRIPT_BYTES:
            return {"status": "error", "error": f"script is larger than {MAX_SCRIPT_BYTES} bytes"}

        root = Path(tempfile.mkdtemp(prefix="openmc-run-"))
        # mkdtemp makes it 0700; the run user must pass through it to reach work/
        # (but cannot list it: the logs next to work/ belong to the agent).
        root.chmod(0o711)
        try:
            workdir = root / "work"
            workdir.mkdir()
            (workdir / "model.py").write_text(script)
            if RUN_USER:
                user = pwd.getpwnam(RUN_USER)
                os.chown(workdir, user.pw_uid, user.pw_gid)
                os.chown(workdir / "model.py", user.pw_uid, user.pw_gid)

            await self.send_status_update(
                context=context, event_queue=event_queue, message="Running OpenMC…"
            )
            run = await self.run_worker(
                OpenMCRunWorker(workdir, root, run_timeout_s()), context, event_queue
            )
            return await self._report(run, workdir, script, context, event_queue)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def _report(
        self,
        run: dict[str, Any],
        workdir: Path,
        script: str,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> dict[str, Any]:
        """Turn the runner's outcome into the skill result, uploading artifacts on success."""
        output = {"stdout_tail": run["stdout_tail"], "stderr_tail": run["stderr_tail"]}
        if run["outcome"] == "timed_out":
            return {
                "status": "error",
                "error": f"The OpenMC run exceeded {run_timeout_s():.0f} s and was stopped. "
                "Use fewer particles or batches.",
                **output,
            }
        if run["outcome"] == "cancelled":
            return {"status": "error", "error": "The OpenMC run was cancelled.", **output}

        result = run["result"]
        if not result:
            return {
                "status": "error",
                "error": f"The runner exited with status {run['returncode']} and no result.",
                **output,
            }
        if result.get("status") != "success":
            return {
                "status": "error",
                "error": f"OpenMC {result.get('stage', 'run')} failed: {result.get('error')}",
                **output,
            }

        library = os.getenv("NUCLEAR_DATA_LIBRARY", "")
        statepoint = workdir / result["statepoint"]
        statepoint_ref = await self._upload(
            context,
            event_queue,
            path=statepoint,
            description="OpenMC statepoint (HDF5)",
            mime_type="application/octet-stream",
        )
        script_path = workdir / "model.py"
        script_path.write_text(script)  # the script may have been edited in place
        script_ref = await self._upload(
            context,
            event_queue,
            path=script_path,
            description="The OpenMC model script that was run",
            mime_type="text/x-python",
        )

        summary = {
            key: result.get(key)
            for key in (
                "keff",
                "keff_std",
                "run_mode",
                "batches",
                "inactive",
                "particles",
                "openmc_version",
                "runtime_s",
            )
        }
        summary["nuclear_data_library"] = library
        summary_id = await self.send_json_artifact(
            context,
            event_queue,
            summary,
            name="openmc_run_summary",
            description="OpenMC run summary",
            catalog_artifact=True,
        )

        if "keff" in result:
            message = f"k-eff = {result['keff']:.5f} ± {result['keff_std']:.5f}"
        else:
            message = f"OpenMC {result.get('run_mode')} run finished"
        message += (
            f" ({result['batches']} batches, {result['inactive']} inactive, "
            f"{result['particles']} particles/batch, {library or 'default'} data)."
        )
        return {
            "status": "success",
            "message": message,
            **summary,
            "statepoint_artifact_id": statepoint_ref.artifact_id,
            "script_artifact_id": script_ref.artifact_id,
            "summary_artifact_id": summary_id,
        }

    async def _upload(
        self,
        context: RequestContext,
        event_queue: EventQueue,
        *,
        path: Path,
        description: str,
        mime_type: str,
    ) -> Any:
        return await self.send_deeplynx_artifact(
            context=context,
            event_queue=event_queue,
            file_path=path,
            name=path.name,
            description=description,
            storage_config=ConnectionConfig.from_env(),
            mime_type=mime_type,
            tags=["openmc"],
        )


if __name__ == "__main__":
    agent = PrometheusTransportAgent(agent_name="Prometheus Transport Agent")
    agent.run()
