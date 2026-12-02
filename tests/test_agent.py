"""Tests for the Prometheus Transport Agent. No OpenMC needed: runner.py is replaced by fakes."""

import asyncio
import json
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
    assert result["report_artifact_id"] == "art-3"
    statepoint, script, report = agent.uploads  # no geometry plot: only on request
    assert "geometry_plot_artifact_id" not in result
    assert statepoint["mime_type"] == "application/octet-stream"  # x-hdf5 would open as a mesh
    assert statepoint["data"] == b"HDF"
    assert script["mime_type"] == "text/x-python"
    assert script["data"].decode() == PINCELL
    assert report["mime_type"] == "text/markdown"  # rendered inline, unlike JSON dumps
    text = report["data"].decode()
    assert "**k-eff = 1.16054 ± 0.00056**" in text
    # The hidden data line the evaluation reads k-eff back from.
    data = json.loads(text.split("<!-- openmc-run ")[1].split(" -->")[0])
    assert data["keff"] == 1.16054 and data["nuclear_data_library"] == "ENDF/B-VII.1"
    agent.send_json_artifact.assert_not_awaited()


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
                 "rows": [{"score": "flux", "mean": 2.0, "std. dev.": 0.1}]}]}))
"""


async def test_success_includes_tallies_and_estimators_but_no_geometry_plot(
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
    assert "geometry_plot_artifact_id" not in result
    names = [Path(u["file_path"]).name for u in agent.uploads]
    assert names == ["statepoint.20.h5", "model.py", "run_report.md"]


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


# --- transport_build_model: a fake LLM and a fake validator, no tokens or OpenMC -----

SPEC = {
    "title": "PWR pin cell",
    "summary": "A 2D UO2 pin cell in an infinite lattice.",
    "run_mode": "eigenvalue",
    "geometry": "Fuel r=0.39 cm, void gap to 0.40, clad to 0.46, water in a 1.26 cm reflective box.",
    "materials": [
        {"name": "UO2 fuel", "density": 10.4, "density_unit": "g/cm3",
         "composition": [{"component": "U", "fraction": 1, "fraction_type": "ao"},
                         {"component": "O", "fraction": 2, "fraction_type": "ao"}]},
        {"name": "Water", "density": 0.74, "density_unit": "g/cm3",
         "composition": [{"component": "H", "fraction": 2, "fraction_type": "ao"},
                         {"component": "O", "fraction": 1, "fraction_type": "ao"}],
         "s_alpha_beta": ["c_H_in_H2O"]},
    ],
    "settings": {"particles": 10000, "batches": 100, "inactive": 20},
    "parameters": [
        {"name": "enrichment", "value": 3.0, "unit": "wt%", "source": "request"},
        {"name": "fuel density", "value": 10.4, "unit": "g/cm3", "source": "assumed",
         "reason": "typical UO2"},
        {"name": "particles per batch", "value": 10000, "unit": "", "source": "setting"},
    ],
    "concerns": [],
}

# Reports the checks and materials a real validation would, steered by markers in
# the script: OVERLAP fails the overlap check, LOW_DENSITY changes the fuel density.
VALIDATE = """
assert sys.argv[2:] == ["--validate"]
script = (work / "model.py").read_text()
overlap = "OVERLAP" in script
plots = [f"geometry_{basis}.png" for basis in ("xy", "xz")] if overlap else []
for name in plots:  # only a model with overlaps gets plots, as evidence
    (work / name).write_bytes(b"PNG")
(work / "result.json").write_text(json.dumps({
    "status": "success",
    "checks": [{"name": "nuclear data", "passed": True, "detail": "ok"},
               {"name": "overlaps", "passed": not overlap,
                "detail": "Overlapping cells detected: 2, 1" if overlap else "none"}],
    "materials": [
        {"name": "UO2 fuel", "density_g_cm3": 5.0 if "LOW_DENSITY" in script else 10.4,
         "elements": ["O", "U"], "s_alpha_beta": []},
        {"name": "Water", "density_g_cm3": 0.74, "elements": ["H", "O"],
         "s_alpha_beta": ["c_H_in_H2O"]}],
    "settings": {"run_mode": "eigenvalue"},
    "plots": plots}))
"""


@pytest.fixture
def llm(agent, monkeypatch):
    """Canned LLM replies, in order; records each request."""
    fake = SimpleNamespace(replies=[], requests=[])

    async def ask(context, messages, flavor):
        fake.requests.append({"flavor": flavor, "messages": messages})
        return fake.replies.pop(0), {"total_tokens": 100}

    monkeypatch.setattr(agent, "_ask_llm", ask)
    return fake


def script_reply(marker: str) -> str:
    return f"Here it is:\n```python\n# {marker}\nmodel.export_to_model_xml()\n```\n"


async def build(agent, context, event_queue, **params):
    return await agent._execute(
        {"skill_id": "transport_build_model", "design_intent": "A PWR pin cell at 3% enrichment",
         **params},
        context, event_queue,
    )


async def test_build_returns_a_checked_model_with_its_assumptions(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("GOOD")]

    result = await build(agent, context, event_queue, parameters={"enrichment": "3 wt%"})

    assert result["status"] == "success", result
    assert result["valid"] and result["attempts"] == 1
    assert result["assumptions"] == ["fuel density = 10.4 g/cm3 (typical UO2)"]
    assert "fuel density = 10.4 g/cm3" in result["message"]
    assert "script_artifact_id" in result["message"]
    assert [r["flavor"] for r in llm.requests] == ["medium", "large"]
    assert '"enrichment": "3 wt%"' in llm.requests[0]["messages"][1]["content"]
    script, report = agent.uploads  # no geometry plots for a good model, no JSON dumps
    assert script["mime_type"] == "text/x-python"
    assert script["data"].decode() == "# GOOD\nmodel.export_to_model_xml()\n"
    assert "geometry_plot_artifact_ids" not in result
    assert report["mime_type"] == "text/markdown"
    text = report["data"].decode()
    assert "## From your request" in text and "| enrichment | 3 wt% |" in text
    assert "## Key assumptions (representative values, not from a cited benchmark)" in text and "| fuel density | 10.4 g/cm3 | typical UO2 |" in text
    assert "**All 4 automated checks passed.**" in text and "Built with 200 LLM tokens" in text
    # Settings and derived values come last, compactly, and are not "assumptions".
    assert text.index("## Checks") < text.index("## Derived values and settings")
    assert "particles per batch 10000." in text
    assert result["assumptions"] == ["fuel density = 10.4 g/cm3 (typical UO2)"]
    assert result["llm_tokens"] == 200
    agent.send_json_artifact.assert_not_awaited()


async def test_build_repairs_a_failed_check(agent, llm, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("OVERLAP"), script_reply("GOOD")]

    result = await build(agent, context, event_queue)

    assert result["status"] == "success", result
    assert result["attempts"] == 2
    repair = llm.requests[2]["messages"][1]["content"]
    assert "# OVERLAP" in repair and "overlaps: Overlapping cells detected: 2, 1" in repair


async def test_build_never_reports_a_failing_model_as_valid(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC)] + [script_reply("OVERLAP")] * agent_module.MAX_BUILD_ATTEMPTS

    result = await build(agent, context, event_queue)

    assert result["status"] == "error"
    assert result["valid"] is False and result["attempts"] == agent_module.MAX_BUILD_ATTEMPTS
    assert "NOT valid" in result["error"] and "overlaps" in result["error"]
    assert "did NOT pass its checks" in agent.uploads[0]["description"]  # kept for inspection
    assert len(result["geometry_plot_artifact_ids"]) == 2  # overlaps in red, as evidence


async def test_build_catches_a_model_that_differs_from_its_spec(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("LOW_DENSITY"), script_reply("GOOD")]

    result = await build(agent, context, event_queue)

    assert result["status"] == "success" and result["attempts"] == 2
    repair = llm.requests[2]["messages"][1]["content"]
    assert 'matches the spec: "UO2 fuel": density 5 g/cm3 in the model, 10.4 in the spec' in repair


async def test_build_gives_up_on_an_unusable_spec(agent, llm, context, event_queue):
    llm.replies = ["I can't do JSON", json.dumps({**SPEC, "parameters": []})]

    result = await build(agent, context, event_queue)

    assert result["status"] == "error"
    assert "usable model specification" in result["error"] and "parameters" in result["error"]
    assert "problems" in llm.requests[1]["messages"][-1]["content"]


def test_spec_comparison_flags_invented_materials_and_elements():
    materials = [
        {"name": "uo2 FUEL", "density_g_cm3": 10.4, "elements": ["O", "U", "Gd"], "s_alpha_beta": []},
        {"name": "Water", "density_g_cm3": 0.74, "elements": ["H", "O"], "s_alpha_beta": []},
        {"name": "Steel", "density_g_cm3": 7.9, "elements": ["Fe"], "s_alpha_beta": []},
    ]

    result = agent_module.compare_with_spec(SPEC, materials)

    assert not result["passed"]
    assert "elements differ (not in the spec: Gd)" in result["detail"]
    assert "thermal scattering [] in the model, ['c_H_in_H2O'] in the spec" in result["detail"]
    assert 'material "Steel" is not in the spec' in result["detail"]


async def test_run_skill_runs_a_script_artifact(agent, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))
    saved = tmp_path / "model.py"
    saved.write_text(PINCELL)

    async def resolve(artifact_id, **kw):
        assert artifact_id == "art-5"
        return saved

    monkeypatch.setattr(agent, "get_artifact_file_path", resolve)

    result = await agent._execute(
        {"skill_id": "transport_run_openmc", "script_artifact_id": "art-5"}, context, event_queue
    )

    assert result["status"] == "success", result
    assert result["script_artifact_id"] == "art-5"  # the same script, not a second copy
    assert [Path(u["file_path"]).name for u in agent.uploads] == ["statepoint.20.h5", "run_report.md"]


async def test_run_overrides_particles_and_batches_without_changing_the_script(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, SUCCESS))
    seen = {}
    real_make_workdir = agent_module.make_workdir

    def spy(files, copies=None):
        seen.update(files)
        return real_make_workdir(files, copies)

    monkeypatch.setattr(agent_module, "make_workdir", spy)

    result = await agent._execute(
        {"script": PINCELL, "particles": 50000, "batches": "100", "inactive": 20}, context, event_queue
    )

    assert result["status"] == "success", result
    assert json.loads(seen["run_options.json"]) == {"particles": 50000, "batches": 100, "inactive": 20}
    assert seen["model.py"] == PINCELL


@pytest.mark.parametrize("params", [{"particles": 0}, {"batches": 1.5}, {"batches": 10, "inactive": 10}])
async def test_bad_run_overrides_are_refused(agent, params, context, event_queue):
    result = await agent._execute({"script": PINCELL, **params}, context, event_queue)

    assert result["status"] == "error"


def test_run_report_notes_overrides_and_shows_leakage_in_percent():
    report = agent_module.run_report({
        "keff": 0.86341, "keff_std": 0.00049, "particles": 50000, "batches": 100, "inactive": 20,
        "leakage_fraction": {"mean": 0.02352, "std_dev": 0.00007},
        "script_settings": {"particles": 10000, "batches": 100},
    })

    # Rerunning model.py alone would not reproduce this run: the report says so.
    assert "50,000 particles/batch (the script sets 10,000)" in report
    assert "batches (the script sets" not in report  # unchanged settings aren't listed
    assert "| Leakage | 2.352 % ± 0.007 |" in report
    assert "| Particle histories | 5,000,000 (4,000,000 active) |" in report


def test_report_values_read_naturally():
    positions = [[2, 5], [2, 8], [2, 11], [3, 3]]
    assert agent_module._value(positions) == "4 positions: (2, 5), (2, 8), (2, 11), …"
    assert agent_module._value([0.0, 0.625]) == "0, 0.625"


async def attach(agent, monkeypatch, path):
    async def resolve(artifact_id, **kw):
        assert artifact_id == "art-9"
        return path

    monkeypatch.setattr(agent, "get_artifact_file_path", resolve)


async def test_build_reads_a_structured_design_document(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("GOOD")]
    spec_file = tmp_path / "assembly.yaml"
    spec_file.write_text("geometry:\n  pin_pitch_cm: 1.26\n")
    await attach(agent, monkeypatch, spec_file)

    result = await build(agent, context, event_queue, document_artifact_id="art-9")

    assert result["status"] == "success", result
    request = llm.requests[0]["messages"][1]["content"]
    assert 'Design document "assembly.yaml"' in request and '"pin_pitch_cm": 1.26' in request


async def test_build_reads_a_markdown_specification_as_text(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("GOOD")]
    spec_file = tmp_path / "spec.md"
    spec_file.write_text("# Assembly\n\n| Pin pitch | 1.26 cm |\n")
    await attach(agent, monkeypatch, spec_file)

    result = await build(agent, context, event_queue, document_artifact_id="art-9")

    assert result["status"] == "success", result
    assert "| Pin pitch | 1.26 cm |" in llm.requests[0]["messages"][1]["content"]


@pytest.mark.parametrize("name, content", [
    ("bad.json", b"not json"), ("list.yaml", b"- 1\n- 2\n"), ("drawing.pdf", b"%PDF-1.7\x00\x01"),
])
async def test_an_unusable_design_document_is_refused(
    agent, monkeypatch, tmp_path, name, content, context, event_queue
):
    spec_file = tmp_path / name
    spec_file.write_bytes(content)
    await attach(agent, monkeypatch, spec_file)

    result = await build(agent, context, event_queue, document_artifact_id="art-9")

    assert result["status"] == "error" and "design document" in result["error"]
