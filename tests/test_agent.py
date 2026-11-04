"""Tests for the Prometheus Transport Agent. No OpenMC needed: runner.py is replaced by fakes."""

import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import agent as agent_module
from agent import OpenMCRunWorker, PrometheusTransportAgent, scrubbed_env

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
    statepoint, script = agent.uploads
    assert statepoint["mime_type"] == "application/octet-stream"  # x-hdf5 would open as a mesh
    assert statepoint["data"] == b"HDF"
    assert script["mime_type"] == "text/x-python"
    assert script["data"].decode() == PINCELL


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

    assert set(env) == {"PATH", "HOME", "MPLBACKEND", "OMP_NUM_THREADS", "OPENMC_CROSS_SECTIONS"}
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
