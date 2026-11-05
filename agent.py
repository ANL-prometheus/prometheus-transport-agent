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

Every run shares this container's CPUs, so runs take turns: at most
OPENMC_MAX_CONCURRENT_RUNS at once, first come first served, with a bounded
queue and a per-user cap. Runs that wait in the queue or run long are handed
to the background (declare_long_running) so the chat isn't held up.
"""

import asyncio
import json
import logging
import os
import pwd
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, suppress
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
QUEUE_POLL_S = 1.0
OUTPUT_TAIL_CHARS = 3000


def _env_number(name: str, default: float) -> float:
    return float(os.getenv(name) or default)


def run_timeout_s() -> float:
    return _env_number("OPENMC_RUN_TIMEOUT_S", 600)


def background_after_s() -> float:
    """How long a run may hold the chat before it is handed to the background."""
    return _env_number("OPENMC_BACKGROUND_AFTER_S", 60)


def max_particle_histories() -> int:
    """Largest particles x batches runner.py will start; 0 means no limit."""
    return int(_env_number("OPENMC_MAX_PARTICLE_HISTORIES", 10_000_000))


def scrubbed_env(home: Path) -> dict[str, str]:
    """The only variables the model script sees: no platform or provider secrets."""
    env = {
        "PATH": f"{Path(OPENMC_PYTHON).parent}:/usr/bin:/bin",
        "HOME": str(home),
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS", "4"),
        "OPENMC_MAX_PARTICLE_HISTORIES": str(max_particle_histories()),
    }
    if os.getenv("OPENMC_CROSS_SECTIONS"):
        env["OPENMC_CROSS_SECTIONS"] = os.environ["OPENMC_CROSS_SECTIONS"]
    return env


def _fmt(value: float | None) -> str:
    """A ± value; None when one batch gives no uncertainty."""
    return f"{value:.5f}" if value is not None else "n/a (one batch)"


def tail(path: Path, chars: int = OUTPUT_TAIL_CHARS) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(errors="replace")
    return text[-chars:]


class RunRefused(Exception):
    """The queue or the user's share of it is full; the message says which."""


class RunQueue:
    """First-come, first-served slots for OpenMC runs, shared by every request.

    At most ``max_running`` runs hold a slot at once; up to ``max_waiting`` more
    wait in line; one user may have at most ``max_per_user`` running or waiting.
    All of it lives on the agent's event loop, so no locking is needed.
    """

    def __init__(self, max_running: int, max_waiting: int, max_per_user: int) -> None:
        self.max_running = max(1, max_running)
        self.max_waiting = max(0, max_waiting)
        self.max_per_user = max(1, max_per_user)
        self.running = 0
        self.waiting: list[asyncio.Future] = []
        self.per_user: Counter[str] = Counter()

    @classmethod
    def from_env(cls) -> "RunQueue":
        return cls(
            max_running=int(_env_number("OPENMC_MAX_CONCURRENT_RUNS", 1)),
            max_waiting=int(_env_number("OPENMC_MAX_QUEUED_RUNS", 4)),
            max_per_user=int(_env_number("OPENMC_MAX_RUNS_PER_USER", 2)),
        )

    def refusal(self, user: str) -> str | None:
        if self.per_user[user] >= self.max_per_user:
            return (
                f"You already have {self.per_user[user]} OpenMC run(s) running or queued "
                f"(limit {self.max_per_user}). Wait for one to finish, then try again."
            )
        must_wait = self.running >= self.max_running or self.waiting
        if must_wait and len(self.waiting) >= self.max_waiting:
            return (
                f"The OpenMC queue is full ({len(self.waiting)} run(s) waiting). "
                "Try again in a few minutes."
            )
        return None

    @asynccontextmanager
    async def slot(self, user: str, on_wait: Callable[[int], Awaitable[None]]):
        """Hold a run slot for the body. ``on_wait(ahead)`` is awaited while
        queued, each time the number of runs ahead changes."""
        refusal = self.refusal(user)
        if refusal:
            raise RunRefused(refusal)
        self.per_user[user] += 1
        try:
            await self._acquire(on_wait)
            try:
                yield
            finally:
                self._release()
        finally:
            self.per_user[user] -= 1
            if not self.per_user[user]:
                del self.per_user[user]

    async def _acquire(self, on_wait: Callable[[int], Awaitable[None]]) -> None:
        if self.running < self.max_running and not self.waiting:
            self.running += 1
            return
        turn = asyncio.get_running_loop().create_future()
        self.waiting.append(turn)
        try:
            reported = None
            while not turn.done():
                ahead = self.running + self.waiting.index(turn)
                if ahead != reported:
                    reported = ahead
                    await on_wait(ahead)
                await asyncio.wait([turn], timeout=QUEUE_POLL_S)
        except BaseException:
            if turn.done():
                self._release()  # handed a slot we won't use: pass it on
            else:
                self.waiting.remove(turn)
            raise

    def _release(self) -> None:
        # A freed slot goes straight to the next in line, so `running` stays put.
        while self.waiting:
            turn = self.waiting.pop(0)
            if not turn.done():
                turn.set_result(None)
                return
        self.running -= 1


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

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.run_queue = RunQueue.from_env()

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

        backgrounded = False

        async def go_background(message: str) -> None:
            nonlocal backgrounded
            if backgrounded:
                await self.send_status_update(
                    context=context, event_queue=event_queue, message=message
                )
                return
            backgrounded = True
            await self.declare_long_running(context, event_queue, message=message)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot: {ahead} run(s) ahead.")

        # The verified identity, not params["user_id"]: the SDK fills that in only
        # when the request lacks it, so a model-supplied value would win.
        user = self.current_user_id() or "local"
        try:
            async with self.run_queue.slot(user, on_wait):
                return await self._run(script, context, event_queue, go_background)
        except RunRefused as exc:
            return {"status": "error", "error": str(exc), "retryable": True}

    async def _run(
        self,
        script: str,
        context: RequestContext,
        event_queue: EventQueue,
        go_background: Callable[[str], Awaitable[None]],
    ) -> dict[str, Any]:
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
            worker = OpenMCRunWorker(workdir, root, run_timeout_s())
            task = asyncio.create_task(self.run_worker(worker, context, event_queue))
            try:
                done, _ = await asyncio.wait({task}, timeout=background_after_s())
                if not done:
                    await go_background("OpenMC is still running; the result will follow.")
                run = await task
            except asyncio.CancelledError:
                task.cancel()  # run_worker stops the OpenMC process
                with suppress(asyncio.CancelledError):
                    await task
                raise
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
        if result.get("stage") == "budget":
            return {"status": "error", "error": f"Run too large: {result.get('error')}"}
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
        plot_ref = None
        plot_path = workdir / result["geometry_plot"] if result.get("geometry_plot") else None
        if plot_path and plot_path.is_file():
            plot_ref = await self._upload(
                context,
                event_queue,
                path=plot_path,
                description="Geometry: x-y slice through the centre, coloured by material",
                mime_type="image/png",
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
                "keff_estimators",
                "leakage_fraction",
                "tallies",
                "tallies_omitted",
            )
            if key in result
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

        if result.get("keff") is not None:
            message = f"k-eff = {result['keff']:.5f} ± {_fmt(result.get('keff_std'))}"
        else:
            message = f"OpenMC {result.get('run_mode')} run finished"
        batches = f"{result['batches']} batches"
        if result.get("inactive") is not None:  # eigenvalue runs only
            batches += f", {result['inactive']} inactive"
        message += (
            f" ({batches}, {result['particles']} particles/batch, "
            f"{library or 'default'} data)."
        )
        leakage = result.get("leakage_fraction")
        if leakage and (leakage.get("mean") or 0) > 0:
            message += f" Leakage fraction {leakage['mean']:.5f} ± {_fmt(leakage.get('std_dev'))}."
        if result.get("tallies"):
            message += f" {len(result['tallies'])} tally result(s) included."
        reply = {
            "status": "success",
            "message": message,
            **summary,
            "statepoint_artifact_id": statepoint_ref.artifact_id,
            "script_artifact_id": script_ref.artifact_id,
            "summary_artifact_id": summary_id,
        }
        if plot_ref is not None:
            reply["geometry_plot_artifact_id"] = plot_ref.artifact_id
        elif result.get("plot_error"):
            reply["plot_error"] = result["plot_error"]
        return reply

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
