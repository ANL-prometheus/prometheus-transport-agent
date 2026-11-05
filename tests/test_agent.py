"""Tests for the Prometheus Transport Agent. No OpenMC needed: runner.py is replaced by fakes."""

import asyncio
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import agent as agent_module
from agent import OpenMCRunWorker, PrometheusTransportAgent, RunQueue, RunRefused, scrubbed_env

PINCELL = "import openmc.examples\nopenmc.examples.pwr_pin_cell().export_to_model_xml()\n"


def fake_runner(tmp_path: Path, body: str) -> Path:
    """A stand-in for runner.py: gets the workdir as argv[1], like the real one."""
    path = tmp_path / "fake_runner.py"
    path.write_text(
        "import json, sys, time\nfrom pathlib import Path\nwork = Path(sys.argv[1])\n"
        + textwrap.dedent(body)
    )
    return path


SUCCESS = """
(work / "statepoint.20.h5").write_bytes(b"HDF")
(work / "result.json").write_text(json.dumps({
    "status": "success", "run_mode": "eigenvalue", "keff": 1.16054, "keff_std": 0.00056,
    "batches": 20, "inactive": 5, "particles": 1000, "openmc_version": "0.16.0",
    "statepoint": "statepoint.20.h5", "runtime_s": 1.2}))
print("OpenMC output")
"""


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_module, "OPENMC_PYTHON", sys.executable)
    monkeypatch.setattr(agent_module, "RUN_USER", "")
    monkeypatch.setattr(agent_module, "PROGRESS_INTERVAL_S", 0.05)
    monkeypatch.setenv("NUCLEAR_DATA_LIBRARY", "ENDF/B-VII.1")
    monkeypatch.setattr(agent_module.ConnectionConfig, "from_env", staticmethod(lambda: None))

    agent = PrometheusTransportAgent(agent_name="Prometheus Transport Agent")
    uploads = []

    async def fake_upload(**kw):
        uploads.append({**kw, "data": Path(kw["file_path"]).read_bytes()})
        return SimpleNamespace(artifact_id=f"art-{len(uploads)}")

    async def run_inline(worker, context, event_queue):
        worker.emit_status_update = lambda *a, **k: None  # needs a bound context otherwise
        return worker.run()

    monkeypatch.setattr(agent, "send_deeplynx_artifact", fake_upload)
    monkeypatch.setattr(agent, "send_json_artifact", AsyncMock(return_value="summary-1"))
    monkeypatch.setattr(agent, "run_worker", run_inline)
    monkeypatch.setattr(agent, "declare_long_running", AsyncMock())
    agent.uploads = uploads
    return agent


async def test_success_returns_keff_and_artifacts(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))

    result = await agent._execute(
        {"skill_id": "transport_run_openmc", "script": PINCELL}, context, event_queue
    )

    assert result["status"] == "success", result
    assert result["keff"] == 1.16054 and result["keff_std"] == 0.00056
    assert result["message"].startswith("k-eff = 1.16054 ± 0.00056")
    assert "ENDF/B-VII.1" in result["message"]
    assert result["statepoint_artifact_id"] == "art-1"
    assert result["script_artifact_id"] == "art-2"
    assert result["summary_artifact_id"] == "summary-1"
    statepoint, script = agent.uploads  # no plot without one from the runner
    assert "geometry_plot_artifact_id" not in result
    assert statepoint["mime_type"] == "application/octet-stream"  # x-hdf5 would open as a mesh
    assert statepoint["data"] == b"HDF"
    assert script["mime_type"] == "text/x-python"
    assert script["data"].decode() == PINCELL


SUCCESS_WITH_EXTRAS = """
(work / "statepoint.20.h5").write_bytes(b"HDF")
(work / "geometry.png").write_bytes(b"PNG")
(work / "result.json").write_text(json.dumps({
    "status": "success", "run_mode": "eigenvalue", "keff": 1.0, "keff_std": 0.001,
    "batches": 20, "inactive": 5, "particles": 1000, "openmc_version": "0.16.0",
    "statepoint": "statepoint.20.h5", "runtime_s": 1.2,
    "keff_estimators": {"k-collision": {"mean": 1.001, "std_dev": 0.002}},
    "leakage_fraction": {"mean": 0.25, "std_dev": 0.001},
    "tallies": [{"id": 1, "name": "flux", "n_rows": 1,
                 "rows": [{"score": "flux", "mean": 2.0, "std. dev.": 0.1}]}],
    "geometry_plot": "geometry.png"}))
"""


async def test_success_includes_tallies_estimators_and_the_geometry_plot(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS_WITH_EXTRAS))

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "success", result
    assert result["keff_estimators"]["k-collision"]["mean"] == 1.001
    assert result["leakage_fraction"]["mean"] == 0.25
    assert result["tallies"][0]["rows"][0]["mean"] == 2.0
    assert "Leakage fraction 0.25000" in result["message"]
    assert "1 tally result(s)" in result["message"]
    plot = agent.uploads[2]
    assert plot["mime_type"] == "image/png" and plot["data"] == b"PNG"
    assert result["geometry_plot_artifact_id"] == "art-3"


async def test_a_failed_plot_is_reported_without_failing_the_run(
    agent, monkeypatch, tmp_path, context, event_queue
):
    body = SUCCESS.replace('"runtime_s": 1.2}', '"runtime_s": 1.2, "plot_error": "ValueError: no"}')
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body))

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "success", result
    assert result["plot_error"] == "ValueError: no"
    assert "geometry_plot_artifact_id" not in result
    assert len(agent.uploads) == 2  # statepoint and script only


FIXED_SOURCE = """
(work / "statepoint.5.h5").write_bytes(b"HDF")
(work / "result.json").write_text(json.dumps({
    "status": "success", "run_mode": "fixed source", "batches": 5, "inactive": None,
    "particles": 1000, "openmc_version": "0.16.0", "statepoint": "statepoint.5.h5",
    "runtime_s": 0.4, "leakage_fraction": {"mean": 0.6, "std_dev": None},
    "tallies": [{"id": 1, "name": "crystal", "n_rows": 1,
                 "rows": [{"score": "heating", "mean": 1.5e5, "std. dev.": 2e3}]}]}))
"""


async def test_fixed_source_run_reports_its_tallies(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, FIXED_SOURCE))

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "success", result
    assert result["message"].startswith("OpenMC fixed source run finished (5 batches, 1000")
    assert "inactive" not in result["message"] and "k-eff" not in result["message"]
    assert "Leakage fraction 0.60000 ± n/a" in result["message"]
    assert result["tallies"][0]["rows"][0]["score"] == "heating"
    assert "keff" not in result


PLOT_ONLY = """
assert sys.argv[2:] == ["--plot"]
options = json.loads((work / "plot_options.json").read_text())
(work / "geometry.png").write_bytes(b"PNG")
(work / "result.json").write_text(json.dumps({
    "status": "success", "geometry_plot": "geometry.png", "basis": options["basis"],
    "origin": options.get("origin", [0, 0, 0]), "width": [1.26, 1.26],
    "color_by": options["color_by"]}))
"""


async def test_plot_skill_plots_a_previous_runs_script(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, PLOT_ONLY))
    saved = tmp_path / "saved_model.py"
    saved.write_text(PINCELL)
    requested = []

    async def resolve(artifact_id, **kw):
        requested.append(artifact_id)
        return saved

    monkeypatch.setattr(agent, "get_artifact_file_path", resolve)

    result = await agent._execute(
        {"skill_id": "transport_plot_geometry", "script_artifact_id": "art-9", "basis": "xz",
         "origin": [0, 0, 5]},
        context, event_queue,
    )

    assert result["status"] == "success", result
    assert requested == ["art-9"]
    assert result["basis"] == "xz" and result["origin"] == [0.0, 0.0, 5.0]
    assert result["plot_artifact_id"] == "art-1"
    (plot,) = agent.uploads
    assert plot["mime_type"] == "image/png" and plot["data"] == b"PNG"


PLOT_RESULTS = """
assert sys.argv[2:] == ["--plot-results"]
assert (work / "statepoint.h5").read_bytes() == b"HDF"
options = json.loads((work / "plot_options.json").read_text())
(work / "tally.png").write_bytes(b"PNG")
(work / "result.json").write_text(json.dumps({
    "status": "success", "results_plot": "tally.png", "tally": 1,
    "tally_name": options["tally"], "plot_type": "spectrum", "series": ["flux"]}))
"""


async def test_results_skill_plots_a_tally_from_the_statepoint(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, PLOT_RESULTS))
    statepoint = tmp_path / "statepoint.100.h5"
    statepoint.write_bytes(b"HDF")

    async def resolve(artifact_id, **kw):
        assert artifact_id == "art-7"
        return statepoint

    monkeypatch.setattr(agent, "get_artifact_file_path", resolve)

    result = await agent._execute(
        {"skill_id": "transport_plot_results", "statepoint_artifact_id": "art-7",
         "tally": "spectrum"},
        context, event_queue,
    )

    assert result["status"] == "success", result
    assert result["plot_type"] == "spectrum" and result["tally_name"] == "spectrum"
    assert result["plot_artifact_id"] == "art-1"
    (plot,) = agent.uploads
    assert plot["mime_type"] == "image/png" and plot["data"] == b"PNG"


async def test_plot_skill_rejects_bad_options(agent, context, event_queue):
    result = await agent._execute(
        {"skill_id": "transport_plot_geometry", "script": PINCELL, "basis": "zz"},
        context, event_queue,
    )
    assert result["status"] == "error" and "basis" in result["error"]


async def test_script_error_is_returned_for_a_retry(agent, monkeypatch, tmp_path, context, event_queue):
    body = """
    (work / "result.json").write_text(json.dumps(
        {"status": "error", "stage": "script", "error": "NameError: name 'opnmc' is not defined"}))
    print("boom", file=sys.stderr)
    sys.exit(1)
    """
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body))

    result = await agent._execute({"script": "opnmc.Model()"}, context, event_queue)

    assert result["status"] == "error"
    assert "script failed" in result["error"] and "NameError" in result["error"]
    assert "boom" in result["stderr_tail"]
    assert agent.uploads == []


async def test_runner_crash_without_result(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, "sys.exit(3)\n"))

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "error"
    assert "status 3" in result["error"]


async def test_timeout_stops_the_run(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, "time.sleep(30)\n"))
    monkeypatch.setenv("OPENMC_RUN_TIMEOUT_S", "0.2")

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "error"
    assert "exceeded" in result["error"]


async def test_workdir_is_removed_afterwards(agent, monkeypatch, tmp_path, context, event_queue):
    seen = tmp_path / "seen.txt"
    body = f'Path({str(seen)!r}).write_text(str(work))\n' + SUCCESS
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body))

    await agent._execute({"script": PINCELL}, context, event_queue)

    assert not Path(seen.read_text()).exists()


async def test_run_user_can_reach_the_workdir(agent, monkeypatch, tmp_path, context, event_queue):
    # The real run user is unprivileged: the temp root must be traversable by others.
    seen = tmp_path / "mode.txt"
    body = f"import os, stat\nPath({str(seen)!r}).write_text(oct(stat.S_IMODE(os.stat(work.parent).st_mode)))\n"
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body + SUCCESS))

    await agent._execute({"script": PINCELL}, context, event_queue)

    assert seen.read_text() == "0o711"


@pytest.mark.parametrize(
    "params, error",
    [
        ({}, "script is required"),
        ({"script": "   "}, "script is required"),
        ({"script": 42}, "script is required"),
        ({"script": "x" * 200_001}, "larger than"),
        ({"skill_id": "nope", "script": PINCELL}, "Unknown skill"),
    ],
)
async def test_rejects_bad_input(agent, context, event_queue, params, error):
    result = await agent._execute(params, context, event_queue)

    assert result["status"] == "error"
    assert error in result["error"]


def test_scrubbed_env_holds_no_secrets(monkeypatch, tmp_path):
    for name in ("AGENT_SECRET", "LITELLM_MASTER_KEY", "LLM_API_KEY", "DEEPLYNX_KEY",
                 "DEEPLYNX_SECRET", "REDIS_PASSWORD", "EMBEDDING_API_KEY"):
        monkeypatch.setenv(name, "secret-value")
    monkeypatch.setenv("OPENMC_CROSS_SECTIONS", "/nuclear_data/cross_sections.xml")

    env = scrubbed_env(tmp_path)

    assert set(env) == {
        "PATH", "HOME", "MPLBACKEND", "OMP_NUM_THREADS", "OPENMC_CROSS_SECTIONS",
        "OPENMC_MAX_PARTICLE_HISTORIES",
    }
    assert "secret-value" not in env.values()
    assert env["HOME"] == str(tmp_path)


def test_worker_reports_progress_while_running(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_module, "OPENMC_PYTHON", sys.executable)
    monkeypatch.setattr(agent_module, "RUN_USER", "")
    monkeypatch.setattr(agent_module, "PROGRESS_INTERVAL_S", 0.05)
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, "time.sleep(0.3)\n" + SUCCESS))
    work = tmp_path / "work"
    work.mkdir()
    worker = OpenMCRunWorker(work, tmp_path, timeout_s=10)
    messages = []
    worker.emit_status_update = lambda message=None, **k: messages.append(message)

    run = worker.run()

    assert run["outcome"] == "finished" and run["result"]["status"] == "success"
    assert messages and messages[0].startswith("Running OpenMC…")


async def test_budget_refusal_is_returned_without_output(agent, monkeypatch, tmp_path, context, event_queue):
    body = """
    (work / "result.json").write_text(json.dumps({"status": "error", "stage": "budget",
        "error": "The run asks for 50,000,000 particle histories; the limit is 10,000,000."}))
    sys.exit(1)
    """
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body))

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "error"
    assert result["error"].startswith("Run too large: The run asks for 50,000,000")


async def test_long_run_is_handed_to_the_background(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))
    monkeypatch.setenv("OPENMC_BACKGROUND_AFTER_S", "0.05")

    async def slow_run(worker, context, event_queue):
        await asyncio.sleep(0.3)
        worker.emit_status_update = lambda *a, **k: None
        return worker.run()

    monkeypatch.setattr(agent, "run_worker", slow_run)

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "success"
    agent.declare_long_running.assert_awaited_once()


async def test_quick_run_stays_in_the_chat(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))

    await agent._execute({"script": PINCELL}, context, event_queue)

    agent.declare_long_running.assert_not_awaited()


async def test_queued_run_waits_its_turn_in_the_background(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))
    monkeypatch.setattr(agent_module, "QUEUE_POLL_S", 0.01)
    agent.run_queue = RunQueue(max_running=1, max_waiting=4, max_per_user=2)
    other_run = asyncio.Event()

    async def hold_slot():
        async with agent.run_queue.slot("someone-else", AsyncMock()):
            await other_run.wait()

    holder = asyncio.create_task(hold_slot())
    await asyncio.sleep(0)
    execute = asyncio.create_task(
        agent._execute({"script": PINCELL}, context, event_queue)
    )
    await asyncio.sleep(0.05)
    assert not execute.done()
    other_run.set()

    result = await execute
    await holder

    assert result["status"] == "success"
    message = agent.declare_long_running.await_args.kwargs["message"]
    assert "1 run(s) ahead" in message


async def test_refused_when_the_user_has_too_many_runs(agent, monkeypatch, context, event_queue):
    monkeypatch.setattr(agent, "current_user_id", lambda: "me")
    agent.run_queue = RunQueue(max_running=1, max_waiting=4, max_per_user=1)
    agent.run_queue.per_user["me"] = 1

    result = await agent._execute({"script": PINCELL}, context, event_queue)

    assert result["status"] == "error" and result["retryable"] is True
    assert "limit 1" in result["error"]


async def test_runs_are_counted_by_the_verified_user(agent, monkeypatch, context, event_queue):
    """A user_id parameter (which the model could write) doesn't change whose run it is."""
    monkeypatch.setattr(agent, "current_user_id", lambda: "me")
    agent.run_queue = RunQueue(max_running=1, max_waiting=4, max_per_user=1)
    agent.run_queue.per_user["me"] = 1

    result = await agent._execute({"script": PINCELL, "user_id": "someone-else"}, context, event_queue)

    assert result["status"] == "error" and "limit 1" in result["error"]


# RunQueue on its own


async def _hold(queue, user, release, log, name, waits=None):
    async def on_wait(ahead):
        if waits is not None:
            waits.append((name, ahead))

    async with queue.slot(user, on_wait):
        log.append(name)
        await release.wait()


async def test_queue_runs_in_arrival_order(monkeypatch):
    monkeypatch.setattr(agent_module, "QUEUE_POLL_S", 0.01)
    queue = RunQueue(max_running=1, max_waiting=4, max_per_user=4)
    gates = [asyncio.Event() for _ in range(3)]
    log, waits = [], []
    tasks = []
    for i in range(3):
        tasks.append(asyncio.create_task(_hold(queue, f"u{i}", gates[i], log, i, waits)))
        await asyncio.sleep(0)
    await asyncio.sleep(0.03)
    assert log == [0] and (2, 2) in waits  # run 2 sees 2 ahead: one running, one queued

    for gate in gates:
        gate.set()
        await asyncio.sleep(0.03)
    await asyncio.gather(*tasks)

    assert log == [0, 1, 2]
    assert queue.running == 0 and not queue.waiting and not queue.per_user


async def test_queue_refuses_when_full():
    queue = RunQueue(max_running=1, max_waiting=1, max_per_user=4)
    gate = asyncio.Event()
    tasks = [asyncio.create_task(_hold(queue, f"u{i}", gate, [], i)) for i in range(2)]
    await asyncio.sleep(0)

    with pytest.raises(RunRefused, match="queue is full"):
        async with queue.slot("u9", AsyncMock()):
            pass

    gate.set()
    await asyncio.gather(*tasks)


async def test_cancelled_waiter_leaves_the_queue(monkeypatch):
    monkeypatch.setattr(agent_module, "QUEUE_POLL_S", 0.01)
    queue = RunQueue(max_running=1, max_waiting=4, max_per_user=4)
    gate = asyncio.Event()
    log = []
    first = asyncio.create_task(_hold(queue, "a", gate, log, "a"))
    await asyncio.sleep(0)
    waiter = asyncio.create_task(_hold(queue, "b", gate, log, "b"))
    await asyncio.sleep(0.02)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    gate.set()
    await first

    assert log == ["a"]
    assert queue.running == 0 and not queue.waiting and not queue.per_user
