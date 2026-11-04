"""Tests for runner.py.

The error paths need no OpenMC. The pincell test is marked ``integration``: it
runs only where OpenMC and nuclear data exist (inside the agent container):

    docker run --rm -v "$PWD":/src -w /src -v "$NUCLEAR_DATA_DIR":/nuclear_data:ro \\
        -e OPENMC_CROSS_SECTIONS=/nuclear_data/cross_sections.xml \\
        -e PATH=/opt/openmc/bin:/usr/bin:/bin -e PYTHONPATH=/src \\
        --entrypoint sh prometheus_transport_agent-prometheus-transport-agent -c \\
        '/opt/openmc/bin/python -m pip install -q pytest &&
         /opt/openmc/bin/python -m pytest -p no:cacheprovider --noconftest \\
             -m integration tests/test_runner.py'

``--noconftest`` because conftest.py imports prometheus_api, which the OpenMC env
deliberately lacks.
"""

import importlib.util
import json
import os
from pathlib import Path

import pytest

import runner


def run(tmp_path: Path, script: str | None) -> dict:
    if script is not None:
        (tmp_path / "model.py").write_text(script)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        runner.main(tmp_path)
    finally:
        os.chdir(cwd)
    return json.loads((tmp_path / "result.json").read_text())


def test_missing_script(tmp_path):
    result = run(tmp_path, None)

    assert result["status"] == "error" and "model.py not found" in result["error"]


def test_script_exception_returns_traceback(tmp_path):
    result = run(tmp_path, "x = 1\nraise ValueError('bad enrichment')\n")

    assert result == {**result, "status": "error", "stage": "script"}
    assert "ValueError: bad enrichment" in result["error"]


def test_script_nonzero_exit(tmp_path):
    result = run(tmp_path, "import sys\nsys.exit(2)\n")

    assert result["status"] == "error" and "status 2" in result["error"]


def test_script_without_outputs(tmp_path):
    result = run(tmp_path, "print('built nothing')\n")

    assert result["status"] == "error"
    assert "export_to_model_xml" in result["error"]


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_pincell_runs_and_reports_keff(tmp_path):
    script = (
        "import openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.batches, model.settings.inactive, model.settings.particles = 20, 5, 1000\n"
        "model.export_to_model_xml()\n"
    )

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    assert result["run_mode"] == "eigenvalue"
    assert (result["batches"], result["inactive"], result["particles"]) == (20, 5, 1000)
    # Reference with ENDF/B-VII.1: 1.16054 ± 0.00056 (150 x 20,000). Loose check: tiny run.
    assert abs(result["keff"] - 1.16054) < 5 * result["keff_std"] + 0.002
    assert (tmp_path / result["statepoint"]).is_file()
