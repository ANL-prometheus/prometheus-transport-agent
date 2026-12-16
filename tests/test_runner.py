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
import xml.etree.ElementTree as ET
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


SETTINGS_XML = """<?xml version='1.0' encoding='utf-8'?>
<settings><run_mode>eigenvalue</run_mode><particles>{particles}</particles>
<batches>{batches}</batches><inactive>10</inactive></settings>
"""


def write_settings(particles: int, batches: int) -> str:
    """A script that writes settings.xml by hand, so no OpenMC is needed."""
    xml = SETTINGS_XML.format(particles=particles, batches=batches)
    return f"from pathlib import Path\nPath('settings.xml').write_text({xml!r})\n"


def test_oversized_run_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "1000000")

    result = run(tmp_path, write_settings(particles=100_000, batches=100))

    assert result["status"] == "error" and result["stage"] == "budget"
    assert "10,000,000 particle histories" in result["error"]
    assert "the limit is 1,000,000" in result["error"]


def test_budget_reads_settings_inside_model_xml(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "1000")
    xml = "<model>" + SETTINGS_XML.format(particles=500, batches=10).split("?>", 1)[1] + "</model>"
    (tmp_path / "model.xml").write_text(xml)

    assert "5,000 particle histories" in runner.check_budget(tmp_path)


def test_runs_within_the_budget_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "1000000")
    (tmp_path / "settings.xml").write_text(SETTINGS_XML.format(particles=1000, batches=100))

    assert runner.check_budget(tmp_path) is None


def model_xml(tmp_path: Path, run_mode: str = "eigenvalue", **options) -> Path:
    """A model.xml like OpenMC exports (settings and one tally), with run options."""
    (tmp_path / "model.xml").write_text(
        f"<model><settings><run_mode>{run_mode}</run_mode><particles>1000</particles>"
        "<batches>20</batches><inactive>5</inactive><keff_trigger><threshold>0.01</threshold>"
        "<type>std_dev</type></keff_trigger></settings><tallies><tally id=\"1\" name=\"flux\">"
        "<scores>flux</scores></tally></tallies></model>"
    )
    (tmp_path / "run_options.json").write_text(json.dumps(options))
    return tmp_path / "model.xml"


def test_targets_and_seed_become_openmc_triggers_in_the_exported_xml(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "1000000")
    xml = model_xml(tmp_path, keff_uncertainty_pcm=10, tally_relative_error=0.05, seed=7)

    problem, applied = runner.apply_run_options(tmp_path)

    assert problem is None
    settings = ET.parse(xml).getroot().find("settings")
    # The script's own k-eff trigger is replaced, not doubled.
    assert [(k.findtext("type"), k.findtext("threshold")) for k in settings.findall("keff_trigger")] == [
        ("std_dev", "0.0001")]
    assert settings.findtext("seed") == "7"
    # max_batches defaults to what the history budget allows.
    assert (settings.findtext("trigger/active"), settings.findtext("trigger/max_batches")) == ("true", "1000")
    tally_trigger = ET.parse(xml).getroot().find("tallies/tally/trigger").attrib
    assert tally_trigger == {"type": "rel_err", "threshold": "0.05", "ignore_zeros": "true"}
    assert applied["max_batches"] == 1000 and applied["edited"] == ["model.xml"]
    assert runner.check_budget(tmp_path) is None  # 1,000 x 1,000 fits the limit exactly


@pytest.mark.parametrize("options, error", [
    ({"keff_uncertainty_pcm": 10}, "eigenvalue runs only"),
    ({"tally_relative_error": 0.05, "max_batches": 20}, "larger than the run's 20 batches"),
])
def test_targets_that_cannot_apply_are_refused(tmp_path, options, error):
    model_xml(tmp_path, run_mode="fixed source" if "keff_uncertainty_pcm" in options else "eigenvalue",
              **options)

    problem, _ = runner.apply_run_options(tmp_path)

    assert error in problem


def test_a_target_run_is_budgeted_to_its_max_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "100000")
    model_xml(tmp_path, keff_uncertainty_pcm=10, max_batches=500)
    runner.apply_run_options(tmp_path)

    assert "up to 500,000 particle histories (500 batches" in runner.check_budget(tmp_path)


def test_zero_budget_means_no_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "0")
    (tmp_path / "settings.xml").write_text(SETTINGS_XML.format(particles=10**7, batches=10**3))

    assert runner.check_budget(tmp_path) is None


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_model_run_in_the_script_is_run_by_the_runner(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "1000000")
    script = (
        "import openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.batches, model.settings.inactive, model.settings.particles = 20, 5, 1000\n"
        "model.run()\n"
        "raise RuntimeError('not reached: model.run() hands the run to the runner')\n"
    )

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    assert (tmp_path / "model.xml").is_file()


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_model_run_over_budget_is_refused_before_running(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENMC_MAX_PARTICLE_HISTORIES", "500")  # the example is 10 x 100
    script = "import openmc.examples\nopenmc.examples.pwr_pin_cell().run()\n"

    result = run(tmp_path, script)

    assert result["stage"] == "budget"
    assert not list(tmp_path.glob("statepoint.*.h5"))


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_results_include_estimators_and_tallies(tmp_path):
    script = (
        "import openmc, openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.batches, model.settings.inactive, model.settings.particles = 20, 5, 1000\n"
        "spectrum = openmc.Tally(name='spectrum')\n"
        "spectrum.filters = [openmc.EnergyFilter([0.0, 0.625, 2e7])]\n"
        "spectrum.scores = ['flux', 'fission']\n"
        "mesh = openmc.RegularMesh()\n"
        "mesh.lower_left, mesh.upper_right, mesh.dimension = (-0.63, -0.63), (0.63, 0.63), (20, 20)\n"
        "flux_map = openmc.Tally(name='flux map')\n"
        "flux_map.filters = [openmc.MeshFilter(mesh)]\n"
        "flux_map.scores = ['flux']\n"
        "model.tallies = [spectrum, flux_map]\n"
        "model.export_to_model_xml()\n"
    )

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    assert set(result["keff_estimators"]) == {"k-collision", "k-absorption", "k-tracklength"}
    assert result["leakage_fraction"]["mean"] == 0.0  # reflective pin cell
    spectrum, flux_map = result["tallies"]
    assert spectrum["name"] == "spectrum" and spectrum["n_rows"] == 4
    assert {row["score"] for row in spectrum["rows"]} == {"flux", "fission"}
    assert all(row["mean"] > 0 for row in spectrum["rows"])
    assert flux_map["n_rows"] == 400 and "rows" not in flux_map  # too big to list
    u = flux_map["uncertainty"]  # measured, after the run
    assert 0 < u["median_relative"] <= u["p95_relative"] and 0 <= u["unscored_fraction"] < 1
    assert not list(tmp_path.glob("*.png"))  # geometry is plotted only on request


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_fixed_source_photon_run_reports_tallies(tmp_path):
    script = (
        "import openmc\n"
        "ge = openmc.Material(name='germanium')\n"
        "ge.add_element('Ge', 1.0)\n"
        "ge.set_density('g/cm3', 5.323)\n"
        "sphere = openmc.Sphere(r=3.0, boundary_type='vacuum')\n"
        "crystal = openmc.Cell(fill=ge, region=-sphere)\n"
        "settings = openmc.Settings()\n"
        "settings.run_mode = 'fixed source'\n"
        "settings.batches, settings.particles = 5, 1000\n"
        "settings.photon_transport = True\n"
        "settings.source = openmc.IndependentSource(\n"
        "    space=openmc.stats.Point(), angle=openmc.stats.Isotropic(),\n"
        "    energy=openmc.stats.Discrete([662e3], [1.0]), particle='photon')\n"
        "tally = openmc.Tally(name='crystal')\n"
        "tally.filters = [openmc.CellFilter([crystal])]\n"
        "tally.scores = ['flux', 'heating']\n"
        "model = openmc.Model(openmc.Geometry([crystal]), openmc.Materials([ge]), settings,\n"
        "                     tallies=openmc.Tallies([tally]))\n"
        "model.export_to_model_xml()\n"
    )

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    assert result["run_mode"] == "fixed source"
    assert result["inactive"] is None and "keff" not in result
    assert "keff_estimators" not in result
    assert 0 < result["leakage_fraction"]["mean"] < 1  # some photons escape the sphere
    (tally,) = result["tallies"]
    assert {row["score"] for row in tally["rows"]} == {"flux", "heating"}
    assert all(row["mean"] > 0 for row in tally["rows"])
    assert "NaN" not in (tmp_path / "result.json").read_text()


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_plot_only_draws_an_xz_slice_without_running(tmp_path):
    (tmp_path / "model.py").write_text(
        "import openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.run()\n"
    )
    (tmp_path / "plot_options.json").write_text(json.dumps({"basis": "xz", "color_by": "cell"}))
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        runner.main(tmp_path, plot_only=True)
    finally:
        os.chdir(cwd)
    result = json.loads((tmp_path / "result.json").read_text())

    assert result["status"] == "success", result
    assert result["basis"] == "xz" and result["color_by"] == "cell"
    # The pin cell is unbounded in z: the slice is square, as wide as the pitch.
    assert result["width"] == pytest.approx([1.26, 1.26])
    assert (tmp_path / "geometry_xz.png").read_bytes()[:4] == b"\x89PNG"
    assert not list(tmp_path.glob("statepoint.*.h5"))  # no transport was run


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_plot_results_draws_a_spectrum_from_a_statepoint(tmp_path):
    import shutil

    script = (
        "import numpy as np, openmc, openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.batches, model.settings.inactive, model.settings.particles = 10, 3, 500\n"
        "spectrum = openmc.Tally(name='spectrum')\n"
        "spectrum.filters = [openmc.EnergyFilter(np.logspace(-3, 7, 31))]\n"
        "spectrum.scores = ['flux']\n"
        "model.tallies = [spectrum]\n"
        "model.export_to_model_xml()\n"
    )
    assert run(tmp_path, script)["status"] == "success"
    plot_dir = tmp_path / "plot"
    plot_dir.mkdir()
    shutil.copy(next(tmp_path.glob("statepoint.*.h5")), plot_dir / "statepoint.h5")
    (plot_dir / "plot_options.json").write_text(json.dumps({"per_lethargy": True}))

    runner.main(plot_dir, plot_results=True)
    result = json.loads((plot_dir / "result.json").read_text())

    assert result["status"] == "success", result
    assert result["plot_type"] == "spectrum" and result["tally_name"] == "spectrum"
    assert (plot_dir / "spectrum.png").read_bytes()[:4] == b"\x89PNG"


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_run_size_overrides_and_tallies_with_one_bin_filters_plot(tmp_path):
    # The dry run's tallies: a thermal mesh map (mesh + one-bin energy filter) and a
    # fuel spectrum (one-material filter + energy). Overrides change the run size.
    import shutil

    script = (
        "import openmc, openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.batches, model.settings.inactive, model.settings.particles = 100, 20, 10000\n"
        "fuel = model.materials[0]\n"
        "mesh = openmc.RegularMesh()\n"
        "mesh.lower_left, mesh.upper_right, mesh.dimension = (-0.63, -0.63), (0.63, 0.63), (60, 60)\n"
        "thermal = openmc.Tally(name='thermal flux map')\n"
        "thermal.filters = [openmc.MeshFilter(mesh), openmc.EnergyFilter([0.0, 0.625])]\n"
        "thermal.scores = ['flux']\n"
        "spectrum = openmc.Tally(name='fuel flux spectrum')\n"
        "spectrum.filters = [openmc.MaterialFilter([fuel]),\n"
        "                    openmc.EnergyFilter.from_group_structure('CCFE-709')]\n"
        "spectrum.scores = ['flux']\n"
        "model.tallies = [thermal, spectrum]\n"
        "model.export_to_model_xml()\n"
    )
    (tmp_path / "run_options.json").write_text(json.dumps({"particles": 500, "batches": 6, "inactive": 2}))

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    assert (result["particles"], result["batches"], result["inactive"]) == (500, 6, 2)
    thermal, spectrum = result["tallies"]
    assert thermal["filters"] == ["MeshFilter (60x60 bins)", "EnergyFilter (1 bin)"]
    assert spectrum["filters"] == ["MaterialFilter (1 bin)", "EnergyFilter (709 bins)"]
    for tally, plot_type in (("thermal flux map", "mesh map"), ("fuel flux spectrum", "spectrum")):
        plot_dir = tmp_path / plot_type.replace(" ", "_")
        plot_dir.mkdir()
        shutil.copy(next(tmp_path.glob("statepoint.*.h5")), plot_dir / "statepoint.h5")
        (plot_dir / "model.py").write_text(script)
        (plot_dir / "plot_options.json").write_text(json.dumps({"tally": tally}))
        runner.main(plot_dir, plot_results=True)
        plotted = json.loads((plot_dir / "result.json").read_text())
        assert plotted["status"] == "success", plotted
        assert plotted["plot_type"] == plot_type


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_inactive_batches_must_be_fewer_than_batches(tmp_path):
    (tmp_path / "run_options.json").write_text(json.dumps({"inactive": 100}))
    script = "import openmc.examples\nopenmc.examples.pwr_pin_cell().export_to_model_xml()\n"

    result = run(tmp_path, script)

    assert result["stage"] == "settings" and "more batches" in result["error"]


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_a_run_continues_until_its_k_eff_target_is_met(tmp_path):
    (tmp_path / "run_options.json").write_text(
        json.dumps({"keff_uncertainty_pcm": 300, "max_batches": 1000, "seed": 3}))
    script = (
        "import openmc.examples\n"
        "model = openmc.examples.pwr_pin_cell()\n"
        "model.settings.particles, model.settings.batches, model.settings.inactive = 500, 10, 3\n"
        "model.export_to_model_xml()\n"
    )

    result = run(tmp_path, script)

    assert result["status"] == "success", result
    target = result["targets"]["keff_uncertainty_pcm"]
    assert target["met"] and target["reached"] <= 300
    assert 10 < result["batches"] == result["targets"]["batches_run"] < 1000  # past the script's 10
    assert result["seed"] == 3 and result["run_inputs"] == ["model.xml"]
    assert result["cost"]["threads"] >= 1 and result["cost"]["active_rate"] > 0


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_an_estimate_measures_a_short_pilot_of_the_run_asked_for(tmp_path):
    (tmp_path / "run_options.json").write_text(json.dumps({"particles": 20000, "batches": 200}))
    script = "import openmc.examples\nopenmc.examples.pwr_pin_cell().export_to_model_xml()\n"
    (tmp_path / "model.py").write_text(script)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        runner.main(tmp_path, estimate_only=True)
    finally:
        os.chdir(cwd)
    result = json.loads((tmp_path / "result.json").read_text())

    assert result["status"] == "success", result
    assert result["requested"] == {"run_mode": "eigenvalue", "particles": 20000, "batches": 200, "inactive": 5}
    pilot = result["pilot"]
    assert (pilot["particles"], pilot["inactive"], pilot["active"]) == (1000, 2, 40)
    assert pilot["inactive_rate"] > 0 and pilot["active_rate"] > 0 and pilot["keff_std"] > 0
    assert not list(tmp_path.glob("statepoint.*.h5"))  # nothing ran at full size


# --- --validate --------------------------------------------------------------------

EXAMPLES = sorted((Path(__file__).resolve().parents[1] / "examples").glob("*.py"))

SPHERES = """
import openmc
fuel = openmc.Material(name="fuel")
fuel.add_element("U", 1, enrichment=5)
fuel.add_element("O", 2)
fuel.set_density("g/cm3", 10)
water = openmc.Material(name="water")
water.add_element("H", 2)
water.add_element("O", 1)
water.set_density("g/cm3", 1)
water.add_s_alpha_beta("c_H_in_H2O")
{extra}
s1, s2 = openmc.Sphere(r=1), openmc.Sphere(r=2)
outer = openmc.Sphere(r=5, boundary_type="vacuum")
cells = [openmc.Cell(fill=fuel, region={fuel_region}), openmc.Cell(fill=water, region={water_region})]
model = openmc.Model(openmc.Geometry(cells), openmc.Materials([fuel, water]))
model.settings.particles, model.settings.batches, model.settings.inactive = 1000, 10, 5
model.export_to_model_xml()
"""


def validate(tmp_path: Path, script: str, review_plots: bool = False) -> dict:
    (tmp_path / "model.py").write_text(script)
    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        runner.main(tmp_path, validate_only=True, review_plots=review_plots)
    finally:
        os.chdir(cwd)
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["status"] == "success", result
    return {c["name"]: c for c in result["checks"]} | {"_result": result}


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
@pytest.mark.parametrize("example", EXAMPLES, ids=lambda p: p.stem)
def test_the_examples_pass_validation(tmp_path, example):
    checks = validate(tmp_path, example.read_text())

    failed = {name: c["detail"] for name, c in checks.items() if name != "_result" and not c["passed"]}
    assert not failed
    result = checks["_result"]
    assert result["plots"] == []  # plots only as evidence of overlaps
    assert result["openmc_version"]
    # The report's tally table comes from the model itself.
    if example.stem == "shielding_sphere":
        assert [t["name"] for t in result["tallies"]] == [
            "flux spectrum outside the shield", "current through the outer shield surface"]
        assert "709 energy groups" in result["tallies"][0]["filters"][1]
    assert all(m["density_g_cm3"] and m["elements"] for m in result["materials"])


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
def test_a_validation_draws_slices_of_a_good_model_for_review(tmp_path):
    checks = validate(tmp_path, (EXAMPLES[0].parent / "pincell.py").read_text(), review_plots=True)

    assert all(c["passed"] for name, c in checks.items() if name != "_result")
    assert checks["_result"]["plots"] == ["geometry_xy.png", "geometry_xz.png"]
    assert all((tmp_path / name).stat().st_size > 0 for name in checks["_result"]["plots"])


@pytest.mark.integration
@pytest.mark.skipif(importlib.util.find_spec("openmc") is None, reason="needs OpenMC")
@pytest.mark.parametrize(
    "fuel_region, water_region, extra, failing",
    [
        ("-s2", "+s1 & -outer", "", {"overlaps in plots", "overlaps", "short test run"}),
        ("-s1", "+s2 & -outer", "", {"lost particles", "short test run"}),
        ("-s1", "+s1 & -outer", 'fuel.add_nuclide("Tc95", 0.01)', {"nuclear data", "geometry and test run"}),
    ],
    ids=["overlap", "gap", "missing nuclide"],
)
def test_validation_catches_planted_errors(tmp_path, fuel_region, water_region, extra, failing):
    script = SPHERES.format(fuel_region=fuel_region, water_region=water_region, extra=extra)

    checks = validate(tmp_path, script)

    assert {name for name, c in checks.items() if name != "_result" and not c["passed"]} == failing
    expected = ["geometry_xy.png", "geometry_xz.png"] if "overlaps in plots" in failing else []
    assert checks["_result"]["plots"] == expected
