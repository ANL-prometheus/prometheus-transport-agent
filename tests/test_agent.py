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
    assert "<!--" not in text  # the platform shows HTML comments as text
    # The numbers travel as artifact metadata, and the evaluation reads them back
    # from the visible report.
    assert json.loads(report["metadata"]["openmc_run"])["keff"] == 1.16054  # flat: a string
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
    from run_eval import run_data

    data = run_data(text)
    assert data["keff"] == 1.16054 and data["keff_std"] == 0.00056
    assert data["nuclear_data_library"] == "ENDF/B-VII.1" and data["batches"] == 20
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
        {"name": "enrichment", "value": 3.0, "unit": "wt%", "source": "request", "category": "materials"},
        {"name": "fuel density", "value": 10.4, "unit": "g/cm3", "source": "assumed",
         "category": "materials", "reason": "typical UO2"},
        {"name": "pin pitch", "value": 1.26, "unit": "cm", "source": "assumed",
         "category": "geometry", "reason": "representative"},
        {"name": "U-235 atom fraction", "value": 0.0304, "unit": "", "source": "derived"},
    ],
    "limitations": ["Axially infinite pin cell."],
    "warnings": [],
}

# Reports the checks and materials a real validation would, steered by markers in
# the script: OVERLAP fails the overlap check, LOW_DENSITY changes the fuel density.
VALIDATE = """
assert sys.argv[2:] in (["--validate"], ["--validate", "--plots"])
script = (work / "model.py").read_text()
overlap = "OVERLAP" in script
review = "--plots" in sys.argv
plots = [f"geometry_{basis}.png" for basis in ("xy", "xz")] if overlap or review else []
for name in plots:  # a build gets plots only for overlaps, as evidence; a validation always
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
    "settings": {"run_mode": "eigenvalue", "particles": 10000, "batches": 100, "inactive": 20},
    "tallies": [{"name": "flux map", "scores": ["flux"], "filters": ["300 × 300 mesh, 0.042 mm bins"]}],
    "warnings": ["The 300 × 300 mesh of 'flux map' has about 9 active particle histories per bin."],
    "openmc_version": "0.16.0",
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
    assert "fuel density = 10.4 g/cm3" in result["message"]
    assert "script_artifact_id" in result["message"]
    assert [r["flavor"] for r in llm.requests] == ["medium", "large"]
    assert '"enrichment": "3 wt%"' in llm.requests[0]["messages"][1]["content"]
    script, report, spec = agent.uploads  # no geometry plots for a good model, no JSON dumps
    assert script["mime_type"] == "text/x-python"
    assert script["data"].decode() == "# GOOD\nmodel.export_to_model_xml()\n"
    assert "geometry_plot_artifact_ids" not in result
    assert report["mime_type"] == "text/markdown"
    text = report["data"].decode()
    assert "**All 4 automated checks passed.**" in text
    # The input is referenced once; its requirements aren't repeated in the report,
    # but the structured spec travels with it as metadata.
    assert "**Request:** A PWR pin cell at 3% enrichment" in text
    assert "User requirements" not in text and "| enrichment |" not in text
    assert "<!--" not in text
    assert json.loads(report["metadata"]["openmc_spec"])["parameters"][0] == SPEC["parameters"][0]
    # Assumptions are grouped by category, geometry first.
    assert text.index("**Geometry**") < text.index("| pin pitch | 1.26 cm | representative |")
    assert text.index("**Materials**") < text.index("| fuel density | 10.4 g/cm3 | typical UO2 |")
    # The sections come in the report's order; settings and tallies come from the model.
    order = ["## Assumptions", "## Modeling and simulation choices", "## Tallies",
             "## Derived quantities", "## Modeling limitations", "## Warnings",
             "## Automated checks", "Execution: 1 attempt, 200 LLM tokens"]
    assert [text.index(h) for h in order] == sorted(text.index(h) for h in order)
    assert "| Active particle histories | 800,000 |" in text
    assert "| flux map | flux | 300 × 300 mesh, 0.042 mm bins |" in text
    assert "about 9 active particle histories per bin" in text  # the validator's warnings
    assert result["warnings"] and result["limitations"] == ["Axially infinite pin cell."]
    assert result["assumptions"] == ["fuel density = 10.4 g/cm3 (typical UO2)",
                                     "pin pitch = 1.26 cm (representative)"]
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
    assert ('material specification consistency: "UO2 fuel": density 5 g/cm3 in the model, '
            "10.4 in the spec") in repair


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


@pytest.mark.parametrize("params", [
    {"particles": 0}, {"batches": 1.5}, {"batches": 10, "inactive": 10},
    {"keff_uncertainty_pcm": 0}, {"tally_relative_error": 5},  # 5 means 500%: not a fraction
    {"max_batches": 500},  # only with a target
    {"keff_uncertainty_pcm": 10, "batches": 100, "max_batches": 100},
])
async def test_bad_run_overrides_are_refused(agent, params, context, event_queue):
    result = await agent._execute({"script": PINCELL, **params}, context, event_queue)

    assert result["status"] == "error"


TARGET_MISSED = """
(work / "statepoint.300.h5").write_bytes(b"HDF")
(work / "model.xml").write_text("<model/>")
(work / "result.json").write_text(json.dumps({
    "status": "success", "run_mode": "eigenvalue", "keff": 1.16, "keff_std": 0.00017,
    "batches": 300, "inactive": 5, "particles": 1000, "openmc_version": "0.16.0",
    "statepoint": "statepoint.300.h5", "runtime_s": 3.0, "seed": 1,
    "run_options": {"keff_uncertainty_pcm": 10, "max_batches": 300},
    "run_inputs": ["model.xml"],
    "targets": {"keff_uncertainty_pcm": {"target": 10, "reached": 17.0, "met": False},
                "batches_run": 300, "max_batches": 300}}))
"""


async def test_a_missed_target_is_reported_and_the_exact_input_kept(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, TARGET_MISSED))

    result = await agent._execute(
        {"script": PINCELL, "keff_uncertainty_pcm": 10, "max_batches": 300}, context, event_queue
    )

    assert result["status"] == "success", result
    assert "Target ±10 pcm NOT met: ±17 pcm after 300 batches (max_batches)." in result["message"]
    # model.py alone wouldn't reproduce this run: the input that ran is kept.
    names = [Path(u["file_path"]).name for u in agent.uploads]
    assert names == ["statepoint.300.h5", "model.py", "model.xml", "run_report.md"]
    assert result["inputs_artifact_ids"] == ["art-3"]
    report = agent.uploads[-1]["data"].decode()
    assert "| k-eff uncertainty ±10 pcm | ±17 pcm | **no** |" in report
    assert "running `openmc` in a folder with it reproduces this run" in report


def test_run_report_notes_overrides_and_shows_leakage_in_percent():
    report = agent_module.run_report({
        "keff": 0.86341, "keff_std": 0.00049, "particles": 50000, "batches": 100, "inactive": 20,
        "leakage_fraction": {"mean": 0.02352, "std_dev": 0.00007},
        "script_settings": {"particles": 10000, "batches": 100},
        "cost": {"wall_time_s": 82.0, "threads": 4, "core_hours": 0.0911, "initialization_s": 2.6,
                 "inactive_rate": 140000, "active_rate": 121000},
    })

    # Rerunning model.py alone would not reproduce this run: the report says so.
    assert "50,000 particles/batch (the script sets 10,000)" in report
    assert "batches (the script sets" not in report  # unchanged settings aren't listed
    assert "| Leakage | 2.352 % ± 0.007 |" in report
    assert "| Particle histories | 5,000,000 (4,000,000 active) |" in report
    assert "| CPU core-hours | 0.091 |" in report and "| Rate, active batches | 121,000 particles/s |" in report


# What runner.py --estimate measures: a pilot of 2 + 10 batches of 1,000 particles.
MEASURED = {
    "status": "success", "script_s": 1.0, "threads": 4, "history_limit": 10_000_000,
    "requested": {"run_mode": "eigenvalue", "particles": 10000, "batches": 100, "inactive": 20},
    "pilot": {"particles": 1000, "inactive": 2, "active": 10, "initialization_s": 2.0,
              "inactive_rate": 50000, "active_rate": 40000, "keff_std": 0.008,
              "max_relative_error": None, "tally": None, "n_tallies": 0},
}


def test_an_estimate_scales_the_pilot_to_the_run_and_its_target():
    estimate = agent_module.run_estimate(MEASURED, {"keff_uncertainty_pcm": 20}, timeout_s=600)

    # 1 s script + 2 s initialization + 200,000 histories at 50,000/s + 800,000 at 40,000/s.
    assert estimate["run"]["wall_time_s"] == 27.0 and estimate["run"]["over_limits"] == []
    # ±800 pcm after 10,000 active histories: ±20 pcm needs 16,000,000, i.e. 1,600 active batches.
    target = estimate["targets"]["keff_uncertainty_pcm"]
    assert target["batches"] == 1620
    assert target["over_limits"] == ["the limit of 10,000,000 particle histories"]
    # The history limit leaves 9,800,000 active histories: 80,000 / sqrt(9,800,000) pcm.
    assert round(target["best_within_limits"], 1) == 25.6

    fixed_source = {**MEASURED, "requested": {**MEASURED["requested"], "run_mode": "fixed source"}}
    with pytest.raises(ValueError, match="eigenvalue runs only"):
        agent_module.run_estimate(fixed_source, {"keff_uncertainty_pcm": 20}, timeout_s=600)


async def test_estimate_skill_replies_with_the_estimate_and_uploads_nothing(
    agent, monkeypatch, tmp_path, context, event_queue
):
    body = f"(work / 'result.json').write_text(json.dumps({MEASURED!r}))\n"
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, body))

    result = await agent._execute(
        {"skill_id": "transport_estimate_run", "script": PINCELL, "keff_uncertainty_pcm": 20},
        context, event_queue,
    )

    assert result["status"] == "success", result
    assert "1,000,000 particle histories): about 27 s on 4 threads" in result["message"]
    assert "the best within them is about ±26 pcm" in result["message"]
    assert agent.uploads == []


def test_report_values_read_naturally():
    positions = [[2, 5], [2, 8], [2, 11], [3, 3]]
    assert agent_module._value(positions) == "4 positions: (2, 5), (2, 8), (2, 11), …"
    assert agent_module._value([0.0, 0.625]) == "0.0, 0.625"
    assert agent_module._value(10.29769) == "10.29769"  # supplied precision is kept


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


def test_an_older_spec_with_concerns_still_reports_them():
    old = {**SPEC, "concerns": ["Fresh fuel only."]}
    old.pop("limitations")
    report = agent_module.model_report(old, {"checks": []}, True, 1, {})
    assert "## Modeling limitations" in report and "- Fresh fuel only." in report


def test_report_omits_empty_sections_and_shows_multiline_values_as_blocks():
    spec = {**SPEC, "parameters": [
        {"name": "lattice layout", "value": "FFG\nFGF\nGFF", "source": "setting",
         "category": "geometry", "reason": "from the map"},
        {"name": "U-235 atom fraction", "value": 0.024299, "source": "derived",
         "category": "materials", "reason": "from 2.4 wt%"},
    ], "limitations": [], "warnings": []}

    report = agent_module.model_report(spec, {"checks": []}, True, 1, {},
                                       source=agent_module.input_label("2f4d8fc2b1c59d73-spec.md", ""))

    assert "**Specification:** spec.md" in report and "2f4d8fc2" not in report
    for absent in ("## Assumptions", "## Modeling limitations", "## Warnings", "## Automated checks"):
        assert absent not in report
    assert "| lattice layout | see below | from the map |" in report
    assert "```\nFFG\nFGF\nGFF\n```" in report
    assert "| U-235 atom fraction | 0.024299 | from 2.4 wt% |" in report


def test_run_report_shows_mesh_uncertainty():
    report = agent_module.run_report({"keff": 1.0, "keff_std": 0.001, "tallies": [
        {"name": "flux map", "scores": ["flux"], "filters": ["MeshFilter (300x300 bins)"],
         "uncertainty": {"median_relative": 0.031, "p95_relative": 0.074, "unscored_fraction": 0.008}},
    ]})
    assert "median 3.1%, 95th percentile 7.4%; 0.8% of bins unscored" in report


async def test_a_refused_metadata_upload_still_delivers_the_build(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    # DeepLynx refused nested metadata once ("maximum allowed depth of 3"), which lost
    # whole builds: the file must still be delivered, without the metadata.
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("GOOD")]
    real_upload = agent.send_deeplynx_artifact

    async def picky_upload(**kw):
        if kw.get("metadata"):
            raise RuntimeError("The depth of the JSON structure exceeds the maximum allowed depth")
        return await real_upload(**kw)

    monkeypatch.setattr(agent, "send_deeplynx_artifact", picky_upload)

    result = await build(agent, context, event_queue)

    assert result["status"] == "success", result
    script, report, spec = agent.uploads
    assert report["file_path"].name == "model_report.md" and report["metadata"] is None


# --- transport_validate_model: the same fake validator, no LLM -------------------------


async def validate(agent, context, event_queue, **params):
    return await agent._execute({"skill_id": "transport_validate_model", **params}, context, event_queue)


async def test_build_hands_over_its_spec_for_later_checks(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [json.dumps(SPEC), script_reply("GOOD")]

    result = await build(agent, context, event_queue)

    spec = agent.uploads[2]
    assert spec["file_path"].name == "model_spec.yaml" and spec["mime_type"] == "application/yaml"
    assert result["spec_artifact_id"] == "art-3" and "transport_validate_model" in result["message"]
    assert agent_module.yaml.safe_load(spec["data"]) == SPEC


async def test_validate_reports_a_good_model_with_slices_for_review(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))

    result = await validate(agent, context, event_queue, script="# GOOD\nmodel.export_to_model_xml()\n")

    assert result["status"] == "success" and result["valid"] is True, result
    assert len(result["geometry_plot_artifact_ids"]) == 2  # always drawn for review
    report = agent.uploads[0]
    assert report["file_path"].name == "validation_report.md"
    text = report["data"].decode()
    assert "**All 3 automated checks passed.**" in text and "| UO2 fuel | 10.4 | O, U | none |" in text
    assert "No specification was given" in text and "Suggested fix" not in text


async def test_validate_never_calls_a_failing_model_valid_and_suggests_fixes(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))

    result = await validate(agent, context, event_queue, script="# OVERLAP\nmodel.export_to_model_xml()\n")

    assert result["status"] == "success" and result["valid"] is False
    fix = agent_module.FIX_HINTS["overlaps"]
    assert "NOT valid" in result["message"] and f"Suggested fix: {fix}" in result["message"]
    text = agent.uploads[0]["data"].decode()
    assert "1 of 3 automated checks failed: the model is NOT valid" in text
    assert f"  - Suggested fix: {fix}" in text


async def test_validate_compares_the_materials_with_a_spec_artifact(
    agent, monkeypatch, tmp_path, context, event_queue
):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    spec_file = tmp_path / "model_spec.yaml"
    spec_file.write_text(agent_module.spec_yaml(SPEC))
    await attach(agent, monkeypatch, spec_file)

    result = await validate(agent, context, event_queue, spec_artifact_id="art-9",
                            script="# LOW_DENSITY\nmodel.export_to_model_xml()\n")

    assert result["valid"] is False
    (spec_check,) = [c for c in result["checks"] if c["name"] == agent_module.SPEC_CHECK]
    assert 'density 5 g/cm3 in the model, 10.4 in the spec' in spec_check["detail"]
    assert "# Model check: PWR pin cell" in agent.uploads[0]["data"].decode()


async def test_validate_refuses_a_file_that_is_not_a_spec(agent, monkeypatch, tmp_path, context, event_queue):
    not_spec = tmp_path / "notes.yaml"
    not_spec.write_text("pitch: 1.26\n")
    await attach(agent, monkeypatch, not_spec)

    result = await validate(agent, context, event_queue, spec_artifact_id="art-9", script=PINCELL)

    assert result["status"] == "error" and "not a model specification" in result["error"]


# --- transport_repair_model: the fake validator and a fake LLM ---------------------------


async def repair(agent, context, event_queue, **params):
    return await agent._execute({"skill_id": "transport_repair_model", **params}, context, event_queue)


async def test_repair_leaves_a_valid_model_alone(agent, llm, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))

    result = await repair(agent, context, event_queue, script="# GOOD\nmodel.export_to_model_xml()\n")

    assert result["status"] == "success" and result["attempts"] == 0
    assert "nothing to repair" in result["message"]
    assert llm.requests == [] and agent.uploads == []  # no tokens spent, no new script


async def test_repair_fixes_an_overlap_in_a_new_script(agent, llm, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [script_reply("GOOD  # REPAIRED: fuel overlapped the gap")]

    result = await repair(agent, context, event_queue, script="# OVERLAP\nmodel.export_to_model_xml()\n",
                          instructions="The fuel radius is 0.4096 cm.")

    assert result["status"] == "success" and result["valid"] and result["attempts"] == 1, result
    prompt = llm.requests[0]["messages"][1]["content"]
    assert "overlaps: Overlapping cells detected: 2, 1 (suggested fix:" in prompt
    assert "The fuel radius is 0.4096 cm." in prompt
    script, report = agent.uploads[:2]  # the repaired script is new; the original isn't re-uploaded
    assert script["data"].decode().startswith("# GOOD  # REPAIRED:")
    assert result["script_artifact_id"] == "art-1" and "Changes: fuel overlapped the gap" in result["message"]
    text = report["data"].decode()
    assert "-# OVERLAP" in text and "+# GOOD  # REPAIRED: fuel overlapped the gap" in text
    assert "✓ **materials kept**" in text and "✓ **tallies kept**" in text
    assert len(result["geometry_plot_artifact_ids"]) == 2


async def test_repair_that_changes_the_materials_is_never_valid(
    agent, llm, monkeypatch, tmp_path, context, event_queue
):
    # The fix for an overlap must not touch the materials: LOW_DENSITY halves the fuel density.
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    llm.replies = [script_reply("LOW_DENSITY")] * agent_module.MAX_REPAIR_ATTEMPTS

    result = await repair(agent, context, event_queue, script="# OVERLAP\nmodel.export_to_model_xml()\n")

    assert result["status"] == "error" and result["valid"] is False
    assert result["attempts"] == agent_module.MAX_REPAIR_ATTEMPTS
    assert "NOT valid" in result["error"] and '"UO2 fuel" changed' in result["error"]
    assert "materials kept" in llm.requests[1]["messages"][1]["content"]  # told to restore them
    report = agent.uploads[1]["data"].decode()
    assert "## Rejected attempts" in report and '- Attempt 2: materials kept: "UO2 fuel" changed' in report
    assert "did NOT pass its checks" in agent.uploads[0]["description"]


async def test_repair_follows_and_checks_a_spec(agent, llm, monkeypatch, tmp_path, context, event_queue):
    monkeypatch.setattr(agent_module, "RUNNER", fake_runner(tmp_path, VALIDATE))
    spec_file = tmp_path / "model_spec.yaml"
    spec_file.write_text(agent_module.spec_yaml(SPEC))
    await attach(agent, monkeypatch, spec_file)
    llm.replies = [script_reply("GOOD")]

    result = await repair(agent, context, event_queue, spec_artifact_id="art-9",
                          script="# LOW_DENSITY\nmodel.export_to_model_xml()\n")

    assert result["status"] == "success" and result["valid"], result
    assert "The model's specification:\n```yaml\ntitle: PWR pin cell" in llm.requests[0]["messages"][1]["content"]
    assert {"name": agent_module.SPEC_CHECK, "passed": True} in result["checks"]
    # The materials had to change to match the spec, so they aren't held to the original.
    assert "materials kept" not in [c["name"] for c in result["checks"]]
