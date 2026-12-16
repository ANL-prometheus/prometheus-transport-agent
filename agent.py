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
artifacts. It can also build a model from a design intent
(transport_build_model): the agent's own LLM writes a specification that lists
every assumption, writes the script from it, and the runner validates the model
(overlaps, lost particles, nuclear data, spec vs model), repairing it until the
checks pass or the attempts run out. transport_validate_model runs the same checks
on any script, without an LLM, and transport_repair_model fixes a script that fails
them. transport_estimate_run estimates a run's time and cost from a short pilot.

The script runs in a separate process (runner.py, in the OpenMC conda env) as an
unprivileged user, with an environment that holds no platform secrets, in a
fresh working directory, under a wall-clock limit.

Every run shares this container's CPUs, so runs take turns: at most
OPENMC_MAX_CONCURRENT_RUNS at once, first come first served, with a bounded
queue and a per-user cap. Runs that wait in the queue or run long are handed
to the background (declare_long_running) so the chat isn't held up.
"""

import asyncio
import difflib
import json
import logging
import math
import os
import pwd
import re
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

import yaml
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
RUN_SKILL = "transport_run_openmc"
PLOT_SKILL = "transport_plot_geometry"
RESULTS_SKILL = "transport_plot_results"
BUILD_SKILL = "transport_build_model"
VALIDATE_SKILL = "transport_validate_model"
REPAIR_SKILL = "transport_repair_model"
ESTIMATE_SKILL = "transport_estimate_run"
PLOT_TIMEOUT_S = 60.0
PROGRESS_INTERVAL_S = 5.0
QUEUE_POLL_S = 1.0
OUTPUT_TAIL_CHARS = 3000

# Building models (transport_build_model).
PROMPTS = Path(__file__).with_name("prompts")
EXAMPLES = Path(__file__).with_name("examples")
MAX_INTENT_CHARS = 20_000
MAX_BUILD_ATTEMPTS = 3  # scripts written per build: the first plus repairs
MAX_REPAIR_ATTEMPTS = 3  # repaired scripts written per transport_repair_model call
VALIDATE_TIMEOUT_S = 180.0
ESTIMATE_TIMEOUT_S = 180.0  # the pilot run of transport_estimate_run
SPEC_FLAVOR = "medium"  # LLM flavors, mapped to models by LLM_CONFIG_PROFILE
SCRIPT_FLAVOR = "large"
DENSITY_TOLERANCE = 0.01  # relative; spec vs model
# Compares the model's materials with the spec; geometry and tallies aren't compared yet.
SPEC_CHECK = "material specification consistency"
MAX_DOCUMENT_BYTES = 100_000
STRUCTURED_SUFFIXES = {".json": "JSON", ".yaml": "YAML", ".yml": "YAML"}
# A suggested fix for each failed check, by check name: shown to the user by
# transport_validate_model and given to the LLM when a build repairs its script.
FIX_HINTS = {
    "script runs": "Fix the error the script raised, and end the script with "
    "model.export_to_model_xml().",
    "validation": "The checker stopped (see the detail): simplify the model, or try again.",
    "nuclear data": "Use only nuclides and thermal scattering tables the library has (e.g. "
    "add_element for natural elements), or drop the missing ones.",
    "densities": "Give every material a density, e.g. set_density('g/cm3', value).",
    "run settings": "Set particles and batches; for an eigenvalue run, inactive batches below "
    "batches; for a fixed-source run, a source.",
    "overlaps in plots": "Two cells claim the space shown in red: make their regions disjoint, "
    "e.g. bound the outer cell by the inner cell's surface.",
    "overlaps": "The listed cells overlap: make their regions disjoint.",
    "lost particles": "Some space belongs to no cell: make the cells fill everything inside the "
    "outer boundary, and put the boundary condition on the outermost surfaces.",
    "short test run": "Read the error: common causes are a source outside the geometry or the "
    "fissionable material, and missing settings.",
    "geometry and test run": "Fix the nuclear data and densities first; the geometry is checked "
    "after that.",
    SPEC_CHECK: "Make the materials match the specification exactly: names, densities, elements "
    "and thermal scattering tables, and no extra materials.",
    # transport_repair_model: what a repair must leave as it was.
    "materials kept": "Restore the original materials: change only what the failed checks need.",
    "run settings kept": "Restore the original run mode, particles, batches and inactive batches.",
    "tallies kept": "Restore the original tallies.",
}
# Failed checks whose fix has to change the materials or the run settings.
MATERIAL_CHECKS = {"nuclear data", "densities", "geometry and test run", SPEC_CHECK}
SETTINGS_CHECKS = {"run settings"}


def fix_hint(c: dict[str, Any]) -> str | None:
    """The suggested fix for a failed check. A test run stopped by a geometry error
    needs that error fixed, not its own."""
    if c["name"] == "short test run" and str(c.get("detail", "")).startswith("Stopped by"):
        return "Fix the geometry errors above first: the test run stops at the first one."
    return FIX_HINTS.get(c["name"])


def failure_lines(failed: list[dict[str, Any]]) -> str:
    """The failed checks for an LLM repair prompt, one per line, with their fixes."""
    return "\n".join(
        f"- {c['name']}: {c['detail']}" + (f" (suggested fix: {fix_hint(c)})" if fix_hint(c) else "")
        for c in failed
    )


# Report sections for assumed parameters, in order; anything else goes under "Other".
CATEGORIES = ("geometry", "materials", "boundary", "source", "settings", "tallies")

# Where a spec parameter comes from. Only "assumed" values need a reason; "derived"
# values are computed from others, "setting" ones configure the run or tallies.
PARAMETER_SOURCES = ("request", "document", "assumed", "derived", "setting")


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


def script_problem(script: Any) -> str | None:
    """Why the script can't be used, or None."""
    if not isinstance(script, str) or not script.strip():
        return "script is required: a complete OpenMC Python script"
    if len(script.encode()) > MAX_SCRIPT_BYTES:
        return f"script is larger than {MAX_SCRIPT_BYTES} bytes"
    return None


def make_workdir(
    files: dict[str, str], copies: dict[str, Path] | None = None
) -> tuple[Path, Path]:
    """A fresh temp root holding work/ with the given text files and copies of other
    files, all owned by the run user. Returns (root, workdir); the caller deletes root."""
    root = Path(tempfile.mkdtemp(prefix="openmc-run-"))
    # mkdtemp makes it 0700; the run user must pass through it to reach work/
    # (but cannot list it: the logs next to work/ belong to the agent).
    root.chmod(0o711)
    workdir = root / "work"
    workdir.mkdir()
    for name, text in files.items():
        (workdir / name).write_text(text)
    for name, source in (copies or {}).items():
        shutil.copyfile(source, workdir / name)
    if RUN_USER:
        user = pwd.getpwnam(RUN_USER)
        for path in [workdir, *(workdir / name for name in [*files, *(copies or {})])]:
            os.chown(path, user.pw_uid, user.pw_gid)
    return root, workdir


# Whole-number run inputs and their smallest values.
RUN_INTEGERS = {"particles": 1, "batches": 1, "inactive": 0, "keff_uncertainty_pcm": 1,
                "max_batches": 1, "seed": 1}
TARGETS = {"keff_uncertainty_pcm", "tally_relative_error"}
PCM = 1e-5  # k-eff targets are given in pcm


def run_options(params: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Run settings from the skill parameters, or an error message: the run size
    (particles, batches, inactive), precision targets with max_batches, and the
    seed. They change a run's precision and cost, never its answer, and apply
    without changing the script."""
    options: dict[str, Any] = {}
    for key, least in RUN_INTEGERS.items():
        value = params.get(key)
        if value in (None, ""):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            return {}, f"{key} must be a whole number"
        if number != float(value) or number < least:
            return {}, f"{key} must be a whole number of at least {least}"
        options[key] = number
    value = params.get("tally_relative_error")
    if value not in (None, ""):
        try:
            fraction = float(value)
        except (TypeError, ValueError):
            return {}, "tally_relative_error must be a number"
        if not 0 < fraction < 1:
            return {}, "tally_relative_error must be between 0 and 1, e.g. 0.05 for 5%"
        options["tally_relative_error"] = fraction
    if "batches" in options and options.get("inactive", 0) >= options["batches"]:
        return {}, "batches must be larger than inactive"
    if "max_batches" in options:
        if not TARGETS & options.keys():
            return {}, "max_batches applies only with a target (keff_uncertainty_pcm or tally_relative_error)"
        if options["max_batches"] <= options.get("batches", 0):
            return {}, "max_batches must be larger than batches"
    return options, None


def plot_options(params: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """The plot options from the skill parameters, or an error message."""
    options: dict[str, Any] = {}
    basis = params.get("basis") or "xy"
    if basis not in ("xy", "xz", "yz"):
        return None, "basis must be 'xy', 'xz' or 'yz'"
    options["basis"] = basis
    color_by = params.get("color_by") or "material"
    if color_by not in ("material", "cell"):
        return None, "color_by must be 'material' or 'cell'"
    options["color_by"] = color_by
    for key, size in (("origin", 3), ("width", 2)):
        value = params.get(key)
        if value is None:
            continue
        try:
            numbers = [float(v) for v in value]
        except (TypeError, ValueError):
            numbers = []
        if len(numbers) != size or (key == "width" and min(numbers) <= 0):
            what = "3 numbers [x, y, z]" if key == "origin" else "2 positive numbers"
            return None, f"{key} must be {what} in cm"
        options[key] = numbers
    return options, None


def check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    """One validation check, in the same shape as runner.py's."""
    return {"name": name, "passed": bool(passed), "detail": detail}


def no_validation() -> dict[str, Any]:
    """A validation result with nothing found yet, in the shape runner.py returns."""
    return {"checks": [], "materials": [], "settings": {}, "plots": [],
            "tallies": [], "warnings": [], "openmc_version": ""}


class _SpecDumper(yaml.SafeDumper):
    """YAML for people: multi-line values (e.g. lattice maps) as literal blocks."""


_SpecDumper.add_representer(str, lambda dumper, value: dumper.represent_scalar(
    "tag:yaml.org,2002:str", value, style="|" if "\n" in value else None))


def spec_yaml(spec: dict[str, Any]) -> str:
    return yaml.dump(spec, Dumper=_SpecDumper, sort_keys=False, allow_unicode=True, width=100)


def parse_json_object(text: str) -> Any:
    """The JSON object in an LLM reply, or None."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def extract_python(text: str) -> str:
    """The script in an LLM reply: its ```python block, or the whole reply."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return (max(blocks, key=len) if blocks else text).strip() + "\n"


def spec_problems(spec: Any) -> list[str]:
    """What is missing or malformed in a model specification."""
    if not isinstance(spec, dict):
        return ["the reply is not a JSON object"]
    problems = []
    for key in ("title", "summary", "geometry"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            problems.append(f'"{key}" must be a non-empty string')
    if spec.get("run_mode") not in ("eigenvalue", "fixed source"):
        problems.append('"run_mode" must be "eigenvalue" or "fixed source"')
    materials = spec.get("materials")
    if not isinstance(materials, list) or not materials:
        problems.append('"materials" must be a non-empty list')
        materials = []
    names = [m.get("name") for m in materials if isinstance(m, dict)]
    if len(names) != len(set(names)):
        problems.append("material names must be unique")
    for i, m in enumerate(materials):
        label = f"material {m.get('name') or i + 1}" if isinstance(m, dict) else f"material {i + 1}"
        if not isinstance(m, dict) or not m.get("name"):
            problems.append(f"{label}: needs a name")
            continue
        if not isinstance(m.get("density"), (int, float)) or m["density"] <= 0:
            problems.append(f"{label}: needs a positive density")
        comp = m.get("composition")
        if not isinstance(comp, list) or not comp or not all(
            isinstance(c, dict) and c.get("component") and isinstance(c.get("fraction"), (int, float))
            for c in comp
        ):
            problems.append(f"{label}: needs a composition of components with fractions")
        elif len({c.get("fraction_type", "ao") for c in comp}) > 1:
            problems.append(f"{label}: use one fraction_type (ao or wo) for all components")
    settings = spec.get("settings")
    if not isinstance(settings, dict) or not all(
        isinstance(settings.get(k), (int, float)) and settings[k] > 0 for k in ("particles", "batches")
    ):
        problems.append('"settings" needs positive "particles" and "batches"')
    elif spec.get("run_mode") == "eigenvalue" and not isinstance(settings.get("inactive"), (int, float)):
        problems.append('"settings" needs "inactive" for an eigenvalue run')
    params = spec.get("parameters")
    if not isinstance(params, list) or not params:
        problems.append('"parameters" must list every value the model uses')
        params = []
    for p in params:
        if not isinstance(p, dict) or not p.get("name") or "value" not in p:
            problems.append("each parameter needs a name and a value")
        elif p.get("source") not in PARAMETER_SOURCES:
            problems.append(f'parameter {p["name"]}: "source" must be one of {", ".join(PARAMETER_SOURCES)}')
        elif p["source"] == "assumed" and not p.get("reason"):
            problems.append(f'parameter {p["name"]} is assumed: give a "reason"')
    return problems


def _element(component: str) -> str:
    """'U235' -> 'U', 'Zr' -> 'Zr'."""
    match = re.match(r"[A-Z][a-z]?", str(component))
    return match.group(0) if match else str(component)


def compare_with_spec(spec: dict[str, Any], materials: list[dict[str, Any]]) -> dict[str, Any]:
    """Check that the model's materials are the spec's: same names, densities,
    elements and thermal scattering tables, and no materials the spec lacks."""
    model = {(m.get("name") or "").strip().casefold(): m for m in materials}
    problems = []
    for want in spec.get("materials") or []:
        name = str(want.get("name", ""))
        have = model.pop(name.strip().casefold(), None)
        if have is None:
            problems.append(f'no material named "{name}" in the model')
            continue
        unit = str(want.get("density_unit") or "g/cm3").replace(" ", "")
        if unit == "g/cm3" and have.get("density_g_cm3"):
            ratio = have["density_g_cm3"] / float(want["density"])
            if abs(ratio - 1) > DENSITY_TOLERANCE:
                problems.append(
                    f'"{name}": density {have["density_g_cm3"]:g} g/cm3 in the model, '
                    f'{want["density"]:g} in the spec'
                )
        wanted = {_element(c.get("component")) for c in want.get("composition") or []}
        got = set(have.get("elements") or [])
        if wanted != got:
            extra, missing = sorted(got - wanted), sorted(wanted - got)
            detail = "; ".join(
                part for part in (
                    f"not in the spec: {', '.join(extra)}" if extra else "",
                    f"missing: {', '.join(missing)}" if missing else "",
                ) if part
            )
            problems.append(f'"{name}": elements differ ({detail})')
        if set(want.get("s_alpha_beta") or []) != set(have.get("s_alpha_beta") or []):
            problems.append(
                f'"{name}": thermal scattering {sorted(have.get("s_alpha_beta") or [])} in the '
                f'model, {sorted(want.get("s_alpha_beta") or [])} in the spec'
            )
    for extra in model.values():
        problems.append(f'material "{extra.get("name")}" is not in the spec')
    if problems:
        return check(SPEC_CHECK, False, "; ".join(problems) + ".")
    return check(SPEC_CHECK, True,
                 "Material names, densities, elements and thermal scattering match the specification.")


def assumption_lines(spec: dict[str, Any]) -> list[str]:
    """The assumed parameters, one readable line each."""
    lines = []
    for p in spec.get("parameters") or []:
        if p.get("source") == "assumed":
            unit = f" {p['unit']}" if p.get("unit") else ""
            lines.append(f"{p['name']} = {p['value']}{unit} ({p.get('reason', 'no reason given')})")
    return lines


def _value(value: Any) -> str:
    """A parameter value for the report; long lists are shortened."""
    if isinstance(value, list):
        if value and all(isinstance(v, list) for v in value):  # e.g. lattice positions
            shown = ", ".join(f"({_value(v)})" for v in value[:3])
            return f"{len(value)} positions: {shown}" + (", …" if len(value) > 3 else "")
        if len(value) > 6:
            return f"{len(value)} values, {_value(value[0])} to {_value(value[-1])}"
        return ", ".join(_value(v) for v in value)
    if isinstance(value, float):
        return repr(value)  # shortest round-trip form: 10.29769 stays 10.29769
    return str(value)


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _with_unit(p: dict[str, Any]) -> str:
    value = _value(p.get("value"))
    return f"{value} {p['unit']}" if p.get("unit") else value


def _table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return lines


def input_label(document_name: str | None, intent: str) -> str:
    """How the report names its input: the specification file once, or the request."""
    if document_name:
        # Uploaded files carry an internal id prefix, e.g. "2f4d8fc2b1c59d73-spec.md".
        return f"**Specification:** {re.sub(r'^[0-9a-f]{8,}-', '', document_name)}"
    short = intent if len(intent) <= 200 else intent[:197].rstrip() + "…"
    return f"**Request:** {short}"


def _grouped(params: list[dict[str, Any]], with_reason: bool, reason: str = "Reason") -> list[str]:
    """Tables per category; multi-line values follow their table as blocks."""
    lines: list[str] = []
    groups = {c: [p for p in params if p.get("category") == c] for c in CATEGORIES}
    groups["other"] = [p for p in params if p.get("category") not in CATEGORIES]
    for category, rows in groups.items():
        if not rows:
            continue
        blocks = []
        table = []
        for p in rows:
            value = _with_unit(p)
            if "\n" in value.strip():
                blocks.append((p.get("name", ""), value.strip("\n")))
                value = "see below"
            row = (p.get("name", ""), value) + ((p.get("reason", ""),) if with_reason else ())
            table.append(row)
        lines += ["", f"**{category.capitalize()}**", ""]
        lines += _table(("Parameter", "Value") + ((reason,) if with_reason else ()), table)
        for name, block in blocks:
            lines += ["", f"{name}:", "", "```", block, "```"]
    return lines


def _settings_table(settings: dict[str, Any]) -> list[str]:
    particles, batches = settings["particles"], settings.get("batches") or 0
    eigenvalue = settings.get("run_mode") == "eigenvalue"
    inactive = (settings.get("inactive") or 0) if eigenvalue else 0
    rows = [("Run mode", settings.get("run_mode", "")), ("Particles per batch", f"{particles:,}"),
            ("Batches", batches)]
    if eigenvalue:
        rows += [("Inactive batches", inactive), ("Active batches", batches - inactive)]
    rows.append(("Active particle histories", f"{particles * (batches - inactive):,}"))
    return _table(("Setting", "Value"), rows)


def _tallies_table(tallies: list[dict[str, Any]]) -> list[str]:
    return _table(("Tally", "Scores", "Filters"), [
        (t["name"], ", ".join(t.get("scores") or []), "; ".join(t.get("filters") or []) or "none")
        for t in tallies
    ])


def checks_section(checks: list[dict[str, Any]], with_spec: bool, with_fixes: bool = False) -> list[str]:
    """The "Automated checks" section: one line per check, a suggested fix under each
    failed one (with_fixes), and what the checks do and don't cover."""
    lines = ["", "## Automated checks", ""]
    for c in checks:
        lines.append(f"- {'✓' if c['passed'] else '✗'} **{c['name']}**: {c['detail']}")
        if with_fixes and not c["passed"] and fix_hint(c):
            lines.append(f"  - Suggested fix: {fix_hint(c)}")
    scope = ("They compare the materials with the specification, but not the geometry or tallies"
             if with_spec else "No specification was given, so the model isn't compared with a design")
    lines += ["", f"These checks confirm that the model is well formed and runs. {scope}, and they "
              "do not validate physical accuracy."]
    return lines


def validation_report(validation: dict[str, Any], title: str, spec_given: bool) -> str:
    """transport_validate_model's report: the model as the checker found it and every
    check, with a suggested fix for each failure. Empty sections are left out."""
    checks = validation.get("checks") or []
    failed = [c for c in checks if not c["passed"]]
    status = (f"All {len(checks)} automated checks passed" if not failed
              else f"{len(failed)} of {len(checks)} automated checks failed: the model is NOT valid")
    lines = [f"# Model check: {title}", "", f"**{status}.**"]
    settings = validation.get("settings") or {}
    if settings.get("particles"):
        lines += ["", "## Run settings", ""] + _settings_table(settings)
    materials = validation.get("materials") or []
    if materials:
        lines += ["", "## Materials", ""] + _table(("Material", "Density (g/cm3)", "Elements",
                                                    "Thermal scattering"), [
            (m.get("name") or f"material {m.get('id', '')}".strip(),
             f"{m['density_g_cm3']:.6g}" if m.get("density_g_cm3") else "none",
             ", ".join(m.get("elements") or []), ", ".join(m.get("s_alpha_beta") or []) or "none")
            for m in materials
        ])
    tallies = validation.get("tallies") or []
    if tallies:
        lines += ["", "## Tallies", ""] + _tallies_table(tallies)
    warnings_ = [w for w in validation.get("warnings") or [] if w]
    if warnings_:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings_]
    if checks:
        lines += checks_section(checks, with_spec=spec_given, with_fixes=True)
    if validation.get("openmc_version"):
        lines += ["", f"<sub>OpenMC {validation['openmc_version']}.</sub>"]
    return "\n".join(lines) + "\n"


def _material_key(m: dict[str, Any]) -> tuple:
    density = m.get("density_g_cm3")
    return (round(density, 6) if density else None, tuple(m.get("elements") or []),
            tuple(m.get("s_alpha_beta") or []))


def kept_checks(
    before: dict[str, Any], after: dict[str, Any], fixed: set[str]
) -> list[dict[str, Any]]:
    """What a repair must leave as it was, compared between the validator's
    descriptions of the original and the repaired model. Materials and run
    settings may change only when a failed check was about them. Empty when the
    original never ran, as there is nothing to compare with."""
    if not (before.get("materials") or before.get("settings")):
        return []
    checks = []
    if not fixed & MATERIAL_CHECKS:
        old = {(m.get("name") or "").casefold(): m for m in before.get("materials") or []}
        new = {(m.get("name") or "").casefold(): m for m in after.get("materials") or []}
        changed = sorted(
            [f'"{old[k].get("name")}" removed' for k in old.keys() - new.keys()]
            + [f'"{new[k].get("name")}" added' for k in new.keys() - old.keys()]
            + [f'"{new[k].get("name")}" changed' for k in old.keys() & new.keys()
               if _material_key(old[k]) != _material_key(new[k])]
        )
        checks.append(check("materials kept", not changed,
                            "; ".join(changed) + "." if changed else
                            "Material names, densities, elements and thermal scattering are as in the original."))
    if not fixed & SETTINGS_CHECKS:
        keys = ("run_mode", "particles", "batches", "inactive")
        old_s, new_s = before.get("settings") or {}, after.get("settings") or {}
        changed = [f"{k} {old_s.get(k)} → {new_s.get(k)}" for k in keys if old_s.get(k) != new_s.get(k)]
        checks.append(check("run settings kept", not changed,
                            "Changed: " + ", ".join(changed) + "." if changed else
                            "Run mode, particles, batches and inactive batches are as in the original."))
    old_t, new_t = before.get("tallies") or [], after.get("tallies") or []
    checks.append(check("tallies kept", old_t == new_t,
                        "The tallies are as in the original." if old_t == new_t else
                        f"The original had {len(old_t)} tallies ({', '.join(t['name'] for t in old_t) or 'none'}); "
                        f"the repair has {len(new_t)} ({', '.join(t['name'] for t in new_t) or 'none'})."))
    return checks


def repair_report(
    title: str,
    failed_before: list[dict[str, Any]],
    validation: dict[str, Any],
    kept: list[dict[str, Any]],
    diff: str,
    attempts: int,
    usage: dict,
    spec_given: bool,
    rejected: list[list[dict[str, Any]]] | None = None,
) -> str:
    """transport_repair_model's report: what failed, the diff, what was kept, any
    rejected attempts, and the checks of the repaired model."""
    checks = validation.get("checks") or []
    failed = [c for c in checks + kept if not c["passed"]]
    total = len(checks) + len(kept)
    status = (f"Repaired: all {total} checks pass" + (f" (after {attempts} attempts)" if attempts > 1 else "")
              if not failed else f"{len(failed)} of {total} checks still fail: the repaired model is NOT valid")
    lines = [f"# Model repair: {title}", "", f"**{status}.**", "", "## What failed originally", ""]
    lines += [f"- **{c['name']}**: {c['detail']}" for c in failed_before]
    lines += ["", "## What changed", ""]
    lines += ["```diff", diff.rstrip("\n"), "```"] if diff else ["The repair changed nothing."]
    lines += ["", "## What was kept", ""]
    if kept:
        for c in kept:
            lines.append(f"- {'✓' if c['passed'] else '✗'} **{c['name']}**: {c['detail']}")
            if not c["passed"] and fix_hint(c):
                lines.append(f"  - Suggested fix: {fix_hint(c)}")
        fixed = {c["name"] for c in failed_before}
        for what, about in (("materials", fixed & MATERIAL_CHECKS), ("run settings", fixed & SETTINGS_CHECKS)):
            if about:
                lines.append(f"- The {what} could change: the failed {', '.join(sorted(about))} check "
                             "was about them.")
    else:
        lines.append("The original script didn't run, so there was nothing to compare the repair with.")
    if rejected:
        lines += ["", "## Rejected attempts", ""]
        lines += [f"- Attempt {i}: " + "; ".join(f"{c['name']}: {str(c['detail'])[:200]}" for c in failed)
                  for i, failed in enumerate(rejected, 1)]
    if checks:
        lines += checks_section(checks, with_spec=spec_given, with_fixes=True)
    meta = [f"{attempts} attempt{'s' if attempts != 1 else ''}"]
    if usage.get("total_tokens"):
        meta.append(f"{usage['total_tokens']:,} LLM tokens")
    if validation.get("openmc_version"):
        meta.append(f"OpenMC {validation['openmc_version']}")
    lines += ["", f"<sub>Execution: {', '.join(meta)}.</sub>"]
    return "\n".join(lines) + "\n"


def model_report(
    spec: dict[str, Any],
    validation: dict[str, Any],
    valid: bool,
    attempts: int,
    usage: dict,
    seconds: float | None = None,
    source: str = "",
) -> str:
    """The build as a Markdown page about the constructed model and the agent's part
    in it: assumptions, choices, tallies, derived quantities, limitations, checks.
    The input is referenced once, not repeated; the full structured spec (with every
    requirement and its provenance) travels as the artifact's metadata. Sections
    with nothing to say are left out. The GUI renders text/markdown inline."""
    params = [p for p in spec.get("parameters") or [] if isinstance(p, dict)]
    checks = validation.get("checks") or []
    passed = sum(c["passed"] for c in checks)
    status = (
        f"All {len(checks)} automated checks passed" if valid
        else f"{len(checks) - passed} of {len(checks)} automated checks FAILED: the model is not valid"
    )
    if attempts > 1:
        status += f" (after {attempts} attempts)"
    lines = [f"# {spec['title']}", ""]
    if source:
        lines += [source, ""]
    lines += [f"**{status}.**", "", spec.get("summary", "")]

    assumed = [p for p in params if p.get("source") == "assumed"]
    if assumed:
        # No reference library yet: every assumed value is representative, uncited.
        lines += ["", "## Assumptions (representative values, not from a cited benchmark)"]
        lines += _grouped(assumed, with_reason=True)

    chosen = [p for p in params if p.get("source") == "setting"]
    settings = validation.get("settings") or {}
    if chosen or settings.get("particles"):
        lines += ["", "## Modeling and simulation choices (made by the agent)"]
        if chosen:
            lines += _grouped(chosen, with_reason=True)
        if settings.get("particles"):
            lines += ["", "**Run settings**", ""] + _settings_table(settings)

    tallies = validation.get("tallies") or []
    if tallies:
        lines += ["", "## Tallies", ""] + _tallies_table(tallies)

    derived = [p for p in params if p.get("source") == "derived"]
    if derived:
        lines += ["", "## Derived quantities"]
        lines += _grouped(derived, with_reason=any(p.get("reason") for p in derived), reason="Basis")

    limitations = [c for c in (spec.get("limitations") or spec.get("concerns") or []) if c]
    if limitations:
        lines += ["", "## Modeling limitations", ""] + [f"- {c}" for c in limitations]
    warnings_ = [w for w in (spec.get("warnings") or []) if w] + list(validation.get("warnings") or [])
    if warnings_:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in warnings_]

    if checks:
        lines += checks_section(checks, with_spec=True)

    meta = [f"{attempts} attempt{'s' if attempts != 1 else ''}"]
    if usage.get("total_tokens"):
        meta.append(f"{usage['total_tokens']:,} LLM tokens")
    if seconds:
        meta.append(f"built in {seconds:.0f} s")
    if validation.get("openmc_version"):
        meta.append(f"OpenMC {validation['openmc_version']}")
    lines += ["", f"<sub>Execution: {', '.join(meta)}.</sub>"]
    return "\n".join(lines) + "\n"




def _percent(fraction: float) -> str:
    return f"{100 * fraction:.3g}%"


def _overrides(summary: dict[str, Any]) -> str:
    """The run settings that came from the request, not the script, e.g.
    '50,000 particles/batch (the script sets 10,000), a k-eff target of ±10 pcm';
    '' if none."""
    names = {"particles": "particles/batch", "batches": "batches", "inactive": "inactive batches"}
    parts = []
    options = summary.get("run_options") or {}
    for key, original in (summary.get("script_settings") or {}).items():
        # Batches run differ from the batches set when a target extended the run.
        value = options.get(key, summary.get(key))
        if value is not None and value != original:
            parts.append(f"{value:,} {names[key]} (the script sets {original:,})")
    if "keff_uncertainty_pcm" in options:
        parts.append(f"a k-eff target of ±{options['keff_uncertainty_pcm']} pcm")
    if "tally_relative_error" in options:
        parts.append(f"a tally target of {_percent(options['tally_relative_error'])} relative error")
    max_batches = (summary.get("targets") or {}).get("max_batches")
    if max_batches:
        parts.append(f"at most {max_batches:,} batches")
    if "seed" in options:
        parts.append(f"seed {options['seed']}")
    return ", ".join(parts)


def _core_hours(hours: float) -> str:
    return f"{hours:,.0f}" if hours >= 10 else f"{hours:.2g}"


def _duration(seconds: float) -> str:
    """e.g. '45 s', '3.5 min', '2.1 h'."""
    if seconds < 100:
        return f"{seconds:.0f} s"
    if seconds < 6000:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def cost_text(cost: dict[str, Any]) -> str:
    """e.g. 'Run time 82 s on 4 threads (0.091 CPU core-hours).'"""
    return (f"Run time {_duration(cost['wall_time_s'])} on {cost['threads']} threads "
            f"({_core_hours(cost['core_hours'])} CPU core-hours).")


def _compute_table(cost: dict[str, Any]) -> list[str]:
    rows = [
        ("Wall time", f"{_duration(cost['wall_time_s'])} (building the model and running OpenMC)"),
        ("Threads", cost.get("threads")),
        ("CPU core-hours", _core_hours(cost["core_hours"])),
        ("OpenMC initialization", f"{cost['initialization_s']:.1f} s (mostly reading nuclear data)"
         if cost.get("initialization_s") is not None else None),
        ("Rate, inactive batches", f"{cost['inactive_rate']:,.0f} particles/s" if cost.get("inactive_rate") else None),
        ("Rate, active batches", f"{cost['active_rate']:,.0f} particles/s" if cost.get("active_rate") else None),
    ]
    return ["", "## Compute", "", "| | |", "|---|---|",
            *[f"| {name} | {_cell(value)} |" for name, value in rows if value is not None]]


RUN_SIZE = ("particles", "batches", "inactive")


def run_estimate(measured: dict[str, Any], options: dict[str, Any], timeout_s: float) -> dict[str, Any]:
    """Scale a pilot run (runner.py --estimate) to the run asked for: its wall time and
    CPU cost and, for each target, the batches it needs, each checked against the
    run limits. Times scale with the particle histories at the pilot's rates; an
    uncertainty falls as 1/sqrt(active histories). Raises ValueError for a target
    the model can't have."""
    req, pilot = measured["requested"], measured["pilot"]
    particles, batches, inactive = req["particles"], req["batches"], req["inactive"]
    active_rate = pilot["active_rate"]
    if not active_rate:
        raise ValueError("The pilot run measured no transport rate.")
    inactive_rate = pilot.get("inactive_rate") or active_rate
    fixed_s = (measured.get("script_s") or 0) + (pilot.get("initialization_s") or 0)
    inactive_s = inactive * particles / inactive_rate
    threads, history_limit = measured["threads"], measured.get("history_limit") or 0

    def run_of(n_batches: int) -> dict[str, Any]:
        wall = fixed_s + inactive_s + (n_batches - inactive) * particles / active_rate
        over = []
        if wall > timeout_s:
            over.append(f"the run time limit ({_duration(timeout_s)})")
        if history_limit and n_batches * particles > history_limit:
            over.append(f"the limit of {history_limit:,} particle histories")
        return {"batches": n_batches, "histories": n_batches * particles, "wall_time_s": round(wall, 1),
                "core_hours": round(wall * threads / 3600, 4), "over_limits": over}

    # The most active histories the limits leave room for: the best reachable precision.
    room = [(timeout_s - fixed_s - inactive_s) * active_rate]
    if history_limit:
        room.append(history_limit - inactive * particles)
    best_active = max(min(room), 0)
    pilot_histories = pilot["active"] * pilot["particles"]

    def for_target(target: float, pilot_value: float) -> dict[str, Any]:
        per_history = pilot_value * math.sqrt(pilot_histories)  # constant: value x sqrt(N)
        needed = math.ceil((per_history / target) ** 2 / particles)
        reached = per_history / math.sqrt(best_active) if best_active else None
        return {"target": target, **run_of(max(batches, inactive + needed)), "best_within_limits": reached}

    targets = {}
    if "keff_uncertainty_pcm" in options:
        if req["run_mode"] != "eigenvalue":
            raise ValueError("A k-eff target applies to eigenvalue runs only; use tally_relative_error "
                             "for a fixed-source run.")
        if not pilot.get("keff_std"):
            raise ValueError("The pilot run gave no k-eff uncertainty to scale.")
        targets["keff_uncertainty_pcm"] = for_target(options["keff_uncertainty_pcm"], pilot["keff_std"] / PCM)
    if "tally_relative_error" in options:
        if pilot.get("max_relative_error") is None:
            raise ValueError("tally_relative_error needs tallies that score, and "
                             + ("none scored in the pilot run." if pilot.get("n_tallies") else "the model has none."))
        targets["tally_relative_error"] = {
            **for_target(options["tally_relative_error"], pilot["max_relative_error"]), "tally": pilot["tally"]}
    return {"run": run_of(batches), "targets": targets, "threads": threads}


def estimate_text(estimate: dict[str, Any], measured: dict[str, Any]) -> str:
    """The estimate in words, for the reply."""
    req, pilot, run = measured["requested"], measured["pilot"], estimate["run"]

    def cost(r: dict[str, Any]) -> str:
        return (f"{r['batches']:,} batches ({r['histories']:,} particle histories): about "
                f"{_duration(r['wall_time_s'])} on {estimate['threads']} threads "
                f"({_core_hours(r['core_hours'])} CPU core-hours)")

    def fits(r: dict[str, Any]) -> str:
        return "within the run limits" if not r["over_limits"] else "more than " + " and ".join(r["over_limits"])

    inactive = f", {req['inactive']} inactive," if req["inactive"] else ""
    parts = [f"Estimated run of {req['particles']:,} particles per batch{inactive} for "
             f"{cost(run)}; {fits(run)}."]
    keff = estimate["targets"].get("keff_uncertainty_pcm")
    if keff:
        text = f"For k-eff ±{keff['target']} pcm: {cost(keff)}; {fits(keff)}"
        if keff["over_limits"] and keff["best_within_limits"]:
            text += f"; the best within them is about ±{keff['best_within_limits']:.0f} pcm"
        parts.append(text + ".")
    tally = estimate["targets"].get("tally_relative_error")
    if tally:
        text = (f"For every tally to {_percent(tally['target'])} (the slowest is {tally['tally']}): "
                f"{cost(tally)}; {fits(tally)}")
        if tally["over_limits"] and tally["best_within_limits"]:
            text += f"; the best within them is about {_percent(tally['best_within_limits'])}"
        parts.append(text + ".")
    pilot_batches = pilot["inactive"] + pilot["active"]
    parts.append(f"Rough: scaled from a pilot of {pilot_batches} batches x {pilot['particles']:,} particles"
                 + ("; the batches a target needs can be off by about ±50%" if estimate["targets"] else "")
                 + ". Nothing was run at full size.")
    return " ".join(parts)


def target_text(targets: dict[str, Any]) -> str:
    """Whether each target was met, for the reply: '' if there were none."""
    if not targets:
        return ""
    run = f"after {targets['batches_run']:,} batches"
    if targets.get("max_batches") and targets["batches_run"] >= targets["max_batches"]:
        run += " (max_batches)"
    parts = []
    keff = targets.get("keff_uncertainty_pcm")
    if keff and keff["met"]:
        parts.append(f"Target ±{keff['target']} pcm met {run}.")
    elif keff:
        reached = "no uncertainty" if keff["reached"] is None else f"±{keff['reached']:g} pcm"
        parts.append(f"Target ±{keff['target']} pcm NOT met: {reached} {run}.")
    tally = targets.get("tally_relative_error")
    if tally and tally["met"]:
        parts.append(f"Tally target {_percent(tally['target'])} met: largest relative error "
                     f"{_percent(tally['reached'])} ({tally['tally']}) {run}.")
    elif tally:
        reached = ("no tally scored" if tally["reached"] is None
                   else f"largest relative error {_percent(tally['reached'])} in {tally['tally']}")
        parts.append(f"Tally target {_percent(tally['target'])} NOT met: {reached} {run}.")
    return " ".join(parts)


def _targets_table(targets: dict[str, Any]) -> list[str]:
    rows = []
    keff = targets.get("keff_uncertainty_pcm")
    if keff:
        rows.append((f"k-eff uncertainty ±{keff['target']} pcm",
                     "none" if keff["reached"] is None else f"±{keff['reached']:g} pcm",
                     "yes" if keff["met"] else "**no**"))
    tally = targets.get("tally_relative_error")
    if tally:
        rows.append((f"Tally relative error {_percent(tally['target'])}",
                     "no scores" if tally["reached"] is None
                     else f"{_percent(tally['reached'])} (largest, {tally['tally']})",
                     "yes" if tally["met"] else "**no**"))
    lines = ["", "## Targets", "", *_table(("Target", "Reached", "Met"), rows), ""]
    limit = f" (at most {targets['max_batches']:,})" if targets.get("max_batches") else ""
    return lines + [f"Batches run: {targets['batches_run']:,}{limit}."]


def _inputs_note(names: list[str]) -> str:
    if names == ["model.xml"]:
        return ("The OpenMC input this run used is attached as model.xml: running `openmc` "
                "in a folder with it reproduces this run.")
    return (f"The OpenMC inputs this run changed are attached ({', '.join(names)}): use them "
            "in place of the files model.py writes to reproduce this run.")


def _uncertainty(tally: dict[str, Any]) -> str:
    """A tally's relative uncertainty in words: the spread over a mesh tally's
    bins, the largest for other tallies."""
    u = tally.get("uncertainty") or {}
    if not u:
        largest = tally.get("max_relative_error")
        return "" if largest is None else f"largest {100 * largest:.2g}%"
    if u.get("median_relative") is None:
        return "no scores"
    text = f"median {100 * u['median_relative']:.1f}%, 95th percentile {100 * u['p95_relative']:.1f}%"
    if u.get("unscored_fraction"):
        text += f"; {100 * u['unscored_fraction']:.1f}% of bins unscored"
    return text


def run_report(summary: dict[str, Any]) -> str:
    """The run as a Markdown page for the user. The numbers also travel as the
    artifact's metadata, for tools."""
    lines = ["# OpenMC run", ""]
    if summary.get("keff") is not None:
        lines.append(f"**k-eff = {summary['keff']:.5f} ± {_fmt(summary.get('keff_std'))}**")
    else:
        lines.append(f"**{summary.get('run_mode', 'OpenMC')} run**")
    particles, batches = summary.get("particles"), summary.get("batches")
    histories = None
    if particles and batches:
        histories = f"{particles * batches:,}"
        if summary.get("inactive"):
            histories += f" ({particles * (batches - summary['inactive']):,} active)"
    rows = [
        ("Particles per batch", f"{particles:,}" if particles else None),
        ("Batches", f"{batches:,}" if batches else None),
        ("Inactive batches", summary.get("inactive")),
        ("Particle histories", histories),
        ("Nuclear data", summary.get("nuclear_data_library")),
        ("OpenMC", summary.get("openmc_version")),
        ("Seed", summary.get("seed")),
    ]
    if not summary.get("cost"):  # the Compute section has it
        rows.append(("Run time", f"{summary['runtime_s']:.0f} s" if summary.get("runtime_s") else None))
    leakage = summary.get("leakage_fraction") or {}
    if leakage.get("mean"):
        std = leakage.get("std_dev")
        rows.append(("Leakage", f"{100 * leakage['mean']:.3f} % ± {100 * std:.3f}" if std is not None
                     else f"{100 * leakage['mean']:.3f} %"))
    for name, est in (summary.get("keff_estimators") or {}).items():
        if est.get("mean") is not None:
            rows.append((name, f"{est['mean']:.5f} ± {_fmt(est.get('std_dev'))}"))
    overridden = _overrides(summary)
    if overridden:
        lines += ["", f"Run settings set by this request, not the script: {overridden}. Running "
                  "`model.py` alone uses the script's own settings."]
        if summary.get("run_inputs"):
            lines[-1] += " " + _inputs_note(summary["run_inputs"])
    lines += ["", "| | |", "|---|---|"]
    lines += [f"| {name} | {_cell(value)} |" for name, value in rows if value is not None]
    if summary.get("targets"):
        lines += _targets_table(summary["targets"])
    if summary.get("cost"):
        lines += _compute_table(summary["cost"])
    tallies = summary.get("tallies") or []
    if tallies:
        lines += ["", "## Tallies", "", "| Tally | Scores | Filters | Statistical uncertainty |",
                  "|---|---|---|---|"]
        for t in tallies:
            lines.append(
                f"| {_cell(t.get('name') or t.get('id'))} | {_cell(', '.join(t.get('scores') or []))}"
                f" | {_cell(', '.join(t.get('filters') or []) or 'none')} | {_cell(_uncertainty(t))} |"
            )
        lines += ["", "_Tally values are in the statepoint; ask for a plot to see them._"]
    return "\n".join(lines) + "\n"


def read_text(path: Path) -> str:
    return path.read_text() if path.is_file() else ""


class OpenMCRunWorker(PrometheusWorker):
    """Runs runner.py on a worker thread and reports progress while it runs."""

    def __init__(
        self, workdir: Path, logdir: Path, timeout_s: float, args: tuple[str, ...] = ()
    ) -> None:
        super().__init__()
        self.workdir = workdir
        self.logdir = logdir
        self.timeout_s = timeout_s
        self.args = args  # extra runner.py arguments, e.g. ("--plot",)

    def run(self) -> dict[str, Any]:
        stdout_path, stderr_path = self.logdir / "stdout.log", self.logdir / "stderr.log"
        user_kwargs: dict[str, Any] = {}
        if RUN_USER:
            user_kwargs = {"user": RUN_USER, "group": RUN_USER}
        start = time.monotonic()
        outcome = "finished"
        with stdout_path.open("w") as out, stderr_path.open("w") as err:
            proc = subprocess.Popen(
                [OPENMC_PYTHON, str(RUNNER), str(self.workdir), *self.args],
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
        skill = params.get("skill_id") or RUN_SKILL
        if skill == PLOT_SKILL:
            return await self._plot(params, context, event_queue)
        if skill == RESULTS_SKILL:
            return await self._plot_results(params, context, event_queue)
        if skill == BUILD_SKILL:
            return await self._build(params, context, event_queue)
        if skill == VALIDATE_SKILL:
            return await self._validate(params, context, event_queue)
        if skill == REPAIR_SKILL:
            return await self._repair(params, context, event_queue)
        if skill == ESTIMATE_SKILL:
            return await self._estimate(params, context, event_queue)
        if skill != RUN_SKILL:
            return {"status": "error", "error": f"Unknown skill: {skill}"}

        script, problem = await self._script_from(params, context)
        if problem:
            return {"status": "error", "error": problem}
        options, problem = run_options(params)
        if problem:
            return {"status": "error", "error": problem}
        # A model from an artifact keeps that artifact: no second copy of the script.
        script_artifact_id = str(params["script_artifact_id"]) if params.get("script_artifact_id") else None

        go_background = self._backgrounder(context, event_queue)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot: {ahead} run(s) ahead.")

        try:
            async with self.run_queue.slot(self._user(), on_wait):
                return await self._run(
                    script, context, event_queue, go_background, options, script_artifact_id
                )
        except RunRefused as exc:
            return {"status": "error", "error": str(exc), "retryable": True}

    def _user(self) -> str:
        # The verified identity, not params["user_id"]: the SDK fills that in only
        # when the request lacks it, so a model-supplied value would win.
        return self.current_user_id() or "local"

    def _backgrounder(
        self, context: RequestContext, event_queue: EventQueue
    ) -> Callable[[str], Awaitable[None]]:
        """A go_background(message): hands the request to the background the first
        time, and only updates its status after that."""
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

        return go_background

    async def _hand_off(
        self,
        work: Awaitable[dict[str, Any]],
        go_background: Callable[[str], Awaitable[None]],
        message: str,
    ) -> dict[str, Any]:
        """Await work (a build or a check), handing it to the background with message
        if it holds the chat longer than background_after_s()."""
        task = asyncio.ensure_future(work)
        try:
            done, _ = await asyncio.wait({task}, timeout=background_after_s())
            if not done:
                await go_background(message)
            return await task
        except RunRefused as exc:
            return {"status": "error", "error": str(exc), "retryable": True}
        except asyncio.CancelledError:
            task.cancel()
            with suppress(asyncio.CancelledError, RunRefused):
                await task
            raise

    async def _script_from(
        self, params: dict[str, Any], context: RequestContext
    ) -> tuple[str, str | None]:
        """The script from `script` or `script_artifact_id`, or an error message."""
        artifact_id = params.get("script_artifact_id")
        script = params.get("script")
        if artifact_id:
            try:
                path = await self.get_artifact_file_path(
                    str(artifact_id), context=context, artifacts=params.get("artifacts")
                )
                script = path.read_text()
            except (FileNotFoundError, ValueError, UnicodeDecodeError) as exc:
                return "", f"Could not read script artifact: {exc}"
        problem = script_problem(script)
        if problem:
            return "", f"{problem} (or a script_artifact_id)"
        return script, None

    async def _run(
        self,
        script: str,
        context: RequestContext,
        event_queue: EventQueue,
        go_background: Callable[[str], Awaitable[None]],
        options: dict[str, int] | None = None,
        script_artifact_id: str | None = None,
    ) -> dict[str, Any]:
        files = {"model.py": script}
        if options:
            files["run_options.json"] = json.dumps(options)
        root, workdir = make_workdir(files)
        try:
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
            return await self._report(
                run, workdir, script, context, event_queue, script_artifact_id, options
            )
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def _plot(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_plot_geometry: build the model from a script (or a previous run's
        script artifact) and plot a slice of it, without running transport."""
        script, problem = await self._script_from(params, context)
        if problem:
            return {"status": "error", "error": problem}
        options, problem = plot_options(params)
        if problem:
            return {"status": "error", "error": problem}

        root, workdir = make_workdir(
            {"model.py": script, "plot_options.json": json.dumps(options)}
        )
        try:
            result, error = await self._run_plotter(
                workdir, root, "--plot", "Plotting the geometry…", context, event_queue
            )
            if error:
                return error
            ref = await self._upload(
                context,
                event_queue,
                path=workdir / result["geometry_plot"],
                description=f"Geometry: {result['basis']} slice, coloured by {result['color_by']}",
                mime_type="image/png",
            )
            slice_info = {k: result[k] for k in ("basis", "origin", "width", "color_by")}
            return {
                "status": "success",
                "message": (
                    f"Geometry plot: {result['basis']} slice centred at "
                    f"{[round(v, 4) for v in result['origin']]} cm, "
                    f"{[round(v, 4) for v in result['width']]} cm wide."
                ),
                **slice_info,
                "plot_artifact_id": ref.artifact_id,
            }
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def _run_plotter(
        self,
        workdir: Path,
        root: Path,
        flag: str,
        status: str,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Run runner.py in a plot mode. Returns (result, None), or ({}, error reply)."""
        await self.send_status_update(context=context, event_queue=event_queue, message=status)
        worker = OpenMCRunWorker(workdir, root, PLOT_TIMEOUT_S, args=(flag,))
        run = await self.run_worker(worker, context, event_queue)
        output = {"stdout_tail": run["stdout_tail"], "stderr_tail": run["stderr_tail"]}
        result = run["result"]
        if run["outcome"] != "finished" or not result:
            outcome = run["outcome"].replace("_", " ")
            return {}, {"status": "error", "error": f"Plotting {outcome} without a result.", **output}
        if result.get("status") != "success":
            error = f"OpenMC {result.get('stage', 'plot')} failed: {result.get('error')}"
            return {}, {"status": "error", "error": error, **output}
        return result, None

    async def _plot_results(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_plot_results: plot one tally from a previous run's statepoint."""
        artifact_id = params.get("statepoint_artifact_id")
        if not artifact_id:
            return {"status": "error", "error": "statepoint_artifact_id is required"}
        try:
            statepoint = await self.get_artifact_file_path(
                str(artifact_id), context=context, artifacts=params.get("artifacts")
            )
        except (FileNotFoundError, ValueError) as exc:
            return {"status": "error", "error": f"Could not get the statepoint artifact: {exc}"}
        options = {
            key: params[key]
            for key in ("tally", "score", "nuclide", "log_x", "log_y", "per_lethargy")
            if params.get(key) not in (None, "")
        }
        files = {"plot_options.json": json.dumps(options)}
        if params.get("script_artifact_id") or params.get("script"):
            # The model, to outline the geometry on mesh maps and name the bars.
            script, problem = await self._script_from(params, context)
            if problem:
                return {"status": "error", "error": problem}
            files["model.py"] = script

        root, workdir = make_workdir(files, {"statepoint.h5": statepoint})
        try:
            result, error = await self._run_plotter(
                workdir, root, "--plot-results", "Plotting the tally…", context, event_queue
            )
            if error:
                return error
            name = f"tally {result['tally']}" + (
                f" ({result['tally_name']})" if result["tally_name"] else ""
            )
            ref = await self._upload(
                context,
                event_queue,
                path=workdir / result["results_plot"],
                description=f"OpenMC {name}: {result['plot_type']}",
                mime_type="image/png",
            )
            message = f"Plotted {name} as a {result['plot_type']} of {', '.join(result['series'])}."
            if result.get("geometry_outlined"):
                message += " The model's material boundaries are drawn on the map."
            if result.get("geometry_error"):
                message += f" The geometry could not be drawn: {result['geometry_error']}"
            return {
                "status": "success",
                "message": message,
                **{k: result[k] for k in ("tally", "tally_name", "plot_type", "series")},
                "plot_artifact_id": ref.artifact_id,
            }
        finally:
            shutil.rmtree(root, ignore_errors=True)

    async def _report(
        self,
        run: dict[str, Any],
        workdir: Path,
        script: str,
        context: RequestContext,
        event_queue: EventQueue,
        script_artifact_id: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Turn the runner's outcome into the skill result, uploading artifacts on success.
        A script that came from an artifact isn't uploaded again."""
        output = {"stdout_tail": run["stdout_tail"], "stderr_tail": run["stderr_tail"]}
        if run["outcome"] == "timed_out":
            # A target needs about the same number of histories however they are batched.
            advice = ("It stopped before reaching its target: use a looser target or a smaller "
                      "max_batches." if TARGETS & (options or {}).keys()
                      else "Use fewer particles or batches.")
            advice += " transport_estimate_run says what fits."
            return {
                "status": "error",
                "error": f"The OpenMC run exceeded {run_timeout_s():.0f} s and was stopped. {advice}",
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
        if result.get("stage") == "settings":
            return {"status": "error", "error": f"Invalid run settings: {result.get('error')}"}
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
        if not script_artifact_id:
            script_path = workdir / "model.py"
            script_path.write_text(script)  # the script may have been edited in place
            script_artifact_id = (await self._upload(
                context,
                event_queue,
                path=script_path,
                description="The OpenMC model script that was run",
                mime_type="text/x-python",
            )).artifact_id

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
                "cost",
                "keff_estimators",
                "leakage_fraction",
                "tallies",
                "tallies_omitted",
                "seed",
                "targets",
                "script_settings",
                "run_options",
                "run_inputs",
            )
            if key in result
        }
        # The exact inputs that ran, when the request changed the script's settings.
        inputs_refs = [
            await self._upload(
                context, event_queue, path=workdir / name, mime_type="application/xml",
                description="OpenMC input as run, with the run settings from this request",
            )
            for name in summary.get("run_inputs") or []
            if (workdir / name).is_file()
        ]
        summary["nuclear_data_library"] = library
        report_path = workdir / "run_report.md"
        report_path.write_text(run_report(summary))
        report_ref = await self._upload(
            context, event_queue, path=report_path, mime_type="text/markdown",
            description="OpenMC run report: k-eff, settings, tallies",
            metadata={"openmc_run": json.dumps({k: v for k, v in summary.items() if k != "tallies"})},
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
        if summary.get("targets"):
            message += " " + target_text(summary["targets"])
        overridden = _overrides(summary)
        if overridden:
            message += f" Run settings set by this request: {overridden}."
        leakage = result.get("leakage_fraction")
        if leakage and (leakage.get("mean") or 0) > 0:
            message += f" Leakage fraction {leakage['mean']:.5f} ± {_fmt(leakage.get('std_dev'))}."
        if result.get("tallies"):
            message += f" {len(result['tallies'])} tally result(s) included."
        if summary.get("cost"):
            message += " " + cost_text(summary["cost"])
        reply = {
            "status": "success",
            "message": message,
            **summary,
            "statepoint_artifact_id": statepoint_ref.artifact_id,
            "script_artifact_id": script_artifact_id,
            "report_artifact_id": report_ref.artifact_id,
        }
        if inputs_refs:
            reply["inputs_artifact_ids"] = [ref.artifact_id for ref in inputs_refs]
        return reply

    # --- transport_estimate_run -----------------------------------------------------

    async def _estimate(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_estimate_run: a short pilot run of the model, scaled to the run
        asked for: its time and CPU cost and, for a target, the batches it needs,
        against the run limits. No LLM, no artifacts."""
        script, problem = await self._script_from(params, context)
        if problem:
            return {"status": "error", "error": problem}
        options, problem = run_options(params)
        if problem:
            return {"status": "error", "error": problem}
        size = {key: options[key] for key in RUN_SIZE if key in options}
        go_background = self._backgrounder(context, event_queue)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot for the pilot run: {ahead} run(s) ahead.")

        async def estimate() -> dict[str, Any]:
            files = {"model.py": script}
            if size:
                files["run_options.json"] = json.dumps(size)
            root, workdir = make_workdir(files)
            try:
                async with self.run_queue.slot(self._user(), on_wait):
                    await self.send_status_update(
                        context=context, event_queue=event_queue,
                        message="Estimating the run: a short pilot run of the model…",
                    )
                    worker = OpenMCRunWorker(workdir, root, ESTIMATE_TIMEOUT_S, args=("--estimate",))
                    run = await self.run_worker(worker, context, event_queue)
            finally:
                shutil.rmtree(root, ignore_errors=True)
            return self._report_estimate(run, options)

        return await self._hand_off(estimate(), go_background, "Estimating the run; the result will follow.")

    def _report_estimate(self, run: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
        output = {"stdout_tail": run["stdout_tail"], "stderr_tail": run["stderr_tail"]}
        if run["outcome"] != "finished":
            return {"status": "error", "error": f"The pilot run {run['outcome'].replace('_', ' ')} "
                    f"after {run['elapsed_s']} s.", **output}
        measured = run["result"]
        if not measured:
            return {"status": "error",
                    "error": f"The estimator exited with status {run['returncode']} and no result.", **output}
        if measured.get("status") != "success":
            stage = measured.get("stage", "estimate")
            what = {"script": "The script failed", "settings": "Invalid run settings"}.get(
                stage, f"The estimate failed ({stage})")
            return {"status": "error", "error": f"{what}: {measured.get('error')}", **output}
        try:
            estimate = run_estimate(measured, options, run_timeout_s())
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
        return {
            "status": "success",
            "message": estimate_text(estimate, measured),
            "estimate": estimate,
            "requested": measured["requested"],
            "pilot": measured["pilot"],
            "limits": {"run_time_s": run_timeout_s(), "particle_histories": measured.get("history_limit") or None},
        }

    # --- transport_build_model ------------------------------------------------------

    async def _build(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_build_model: design intent -> spec -> script -> checked model."""
        intent = params.get("design_intent")
        if not isinstance(intent, str) or not intent.strip():
            return {"status": "error", "error": "design_intent is required: the user's description of the model"}
        if len(intent) > MAX_INTENT_CHARS:
            return {"status": "error", "error": f"design_intent is longer than {MAX_INTENT_CHARS} characters"}
        fixed = params.get("parameters") or {}
        if not isinstance(fixed, dict):
            return {"status": "error", "error": "parameters must be an object of name: value"}
        document = None
        if params.get("document_artifact_id"):
            document, problem = await self._design_document(params, context)
            if problem:
                return {"status": "error", "error": problem}

        go_background = self._backgrounder(context, event_queue)
        return await self._hand_off(
            self._build_model(intent.strip(), fixed, context, event_queue, go_background, document),
            go_background, "Building and checking the model; the result will follow.",
        )

    async def _design_document(
        self, params: dict[str, Any], context: RequestContext
    ) -> tuple[tuple[str, dict[str, Any] | str] | None, str | None]:
        """(file name, content) of the attached design document, or an error. JSON and
        YAML become structured parameters; Markdown or other text is passed as text."""
        try:
            path = await self.get_artifact_file_path(
                str(params["document_artifact_id"]), context=context, artifacts=params.get("artifacts")
            )
        except (FileNotFoundError, ValueError) as exc:
            return None, f"Could not get the design document: {exc}"
        if path.stat().st_size > MAX_DOCUMENT_BYTES:
            return None, f"The design document is larger than {MAX_DOCUMENT_BYTES // 1000} kB."
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            text = "\0"
        if "\0" in text:
            return None, ("The design document is not a text file. Attach Markdown, plain text, "
                          "JSON or YAML (PDFs are not supported yet).")
        kind = STRUCTURED_SUFFIXES.get(path.suffix.lower())
        try:
            data = yaml.safe_load(text) if kind == "YAML" else json.loads(text)
        except (json.JSONDecodeError, yaml.YAMLError) as exc:
            if kind:
                return None, f"The design document is not valid {kind}: {exc}"
            data = None
        if isinstance(data, dict):
            return (path.name, data), None
        if kind:
            return None, f"The design document must hold a {kind} mapping of design parameters."
        return (path.name, text), None

    async def _ask_llm(
        self, context: RequestContext, messages: list[dict[str, str]], flavor: str
    ) -> tuple[str, dict[str, Any]]:
        """One chat completion with the agent's own LLM: (text, token usage)."""
        async with self.llm_client(context) as llm:
            response = await llm.chat(messages, model=flavor)
        return response.text or "", dict(response.usage or {})

    async def _specify(
        self,
        context: RequestContext,
        intent: str,
        fixed: dict[str, Any],
        usage: Counter,
        document: tuple[str, dict[str, Any] | str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """The model specification from the design intent (and a parameter file), or an
        error message."""
        request = f"Design intent:\n{intent}"
        if document:
            name, content = document
            body = json.dumps(content, indent=2) if isinstance(content, dict) else content
            request += (
                f'\n\nDesign document "{name}". Use every value it states exactly, with '
                f'"source": "document" and "document": "{name}". Translate engineering '
                "descriptions (e.g. an enrichment, a boron concentration, natural zirconium) "
                "into compositions, and record each translation as a derived parameter.\n"
                f"--- {name} ---\n{body}\n--- end of {name} ---"
            )
        if fixed:
            request += (
                "\n\nParameters already fixed by the caller (use them exactly, source "
                f'"request"):\n{json.dumps(fixed, indent=2)}'
            )
        messages = [
            {
                "role": "system",
                "content": read_text(PROMPTS / "build_spec.md")
                + "\n\n# OpenMC conventions\n\n"
                + read_text(PROMPTS / "openmc_model_guide.md"),
            },
            {"role": "user", "content": request},
        ]
        problems: list[str] = []
        for _ in range(2):  # one retry with the problems
            text, used = await self._ask_llm(context, messages, SPEC_FLAVOR)
            usage.update({k: v for k, v in used.items() if isinstance(v, int)})
            spec = parse_json_object(text)
            problems = spec_problems(spec)
            if not problems:
                return spec, None
            messages += [
                {"role": "assistant", "content": text},
                {
                    "role": "user",
                    "content": "That specification has problems:\n- "
                    + "\n- ".join(problems)
                    + "\nReply with the corrected JSON object only.",
                },
            ]
        return None, "Could not write a usable model specification: " + "; ".join(problems)

    async def _write_script(
        self,
        context: RequestContext,
        spec: dict[str, Any],
        previous: str | None,
        failed: list[dict[str, Any]],
        usage: Counter,
    ) -> str:
        """The OpenMC script for the spec; with a previous script and its failed
        checks, a repaired version of it."""
        examples = "\n\n".join(
            f"## {path.name}\n\n```python\n{path.read_text()}```"
            for path in sorted(EXAMPLES.glob("*.py"))
        )
        system = (
            read_text(PROMPTS / "build_script.md")
            + "\n\n# OpenMC conventions\n\n"
            + read_text(PROMPTS / "openmc_model_guide.md")
            + "\n\n# Examples (reviewed, working scripts)\n\n"
            + examples
        )
        request = f"Specification:\n```json\n{json.dumps(spec, indent=2)}\n```"
        if previous:
            request += (
                f"\n\nPrevious script:\n```python\n{previous}```\n\nIt failed these checks:\n"
                + failure_lines(failed)
            )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        text, used = await self._ask_llm(context, messages, SCRIPT_FLAVOR)
        usage.update({k: v for k, v in used.items() if isinstance(v, int)})
        return extract_python(text)

    async def _validate_script(
        self, script: str, context: RequestContext, event_queue: EventQueue, review_plots: bool = False
    ) -> tuple[dict[str, Any], Path, Path]:
        """Run runner.py --validate on the script (with --plots, it always draws the x-y
        and x-z slices). Returns (validation, root, workdir); the caller deletes root."""
        root, workdir = make_workdir({"model.py": script})
        args = ("--validate", "--plots") if review_plots else ("--validate",)
        worker = OpenMCRunWorker(workdir, root, VALIDATE_TIMEOUT_S, args=args)
        run = await self.run_worker(worker, context, event_queue)
        result = run["result"] or {}
        output = (run["stderr_tail"] or run["stdout_tail"])[-1500:]
        validation = no_validation()
        if run["outcome"] != "finished":
            what = run["outcome"].replace("_", " ")
            validation["checks"] = [check("validation", False, f"Validation {what} after {run['elapsed_s']} s.")]
        elif result.get("status") == "success":
            validation.update({k: result.get(k) or validation[k] for k in validation})
            validation["checks"] = [check("script runs", True, "Model construction and XML export succeeded.")]
            validation["checks"] += result.get("checks") or []
        elif result.get("stage") == "script":
            validation["checks"] = [check("script runs", False, str(result.get("error")))]
        else:
            error = result.get("error") or f"The validator exited with status {run['returncode']}: {output}"
            validation["checks"] = [check("validation", False, str(error))]
        return validation, root, workdir

    async def _check_model(
        self,
        script: str,
        spec: dict[str, Any] | None,
        context: RequestContext,
        event_queue: EventQueue,
        on_wait: Callable[[int], Awaitable[None]],
        review_plots: bool = False,
    ) -> tuple[dict[str, Any], Path | None, Path | None]:
        """Every automated check on a script: the sandboxed validator in a run slot,
        then the materials against the spec, if one is given. Shared by
        transport_build_model (each attempt) and transport_validate_model. Returns
        (validation, root, workdir); the caller deletes root."""
        root = workdir = None
        problem = script_problem(script)
        if problem:
            validation = no_validation()
            validation["checks"] = [check("script runs", False, problem)]
        else:
            async with self.run_queue.slot(self._user(), on_wait):
                validation, root, workdir = await self._validate_script(
                    script, context, event_queue, review_plots
                )
        if spec and validation["materials"]:
            validation["checks"].append(compare_with_spec(spec, validation["materials"]))
        return validation, root, workdir

    async def _build_model(
        self,
        intent: str,
        fixed: dict[str, Any],
        context: RequestContext,
        event_queue: EventQueue,
        go_background: Callable[[str], Awaitable[None]],
        document: tuple[str, dict[str, Any] | str] | None = None,
    ) -> dict[str, Any]:
        usage: Counter = Counter()
        started = time.monotonic()

        async def status(message: str) -> None:
            await self.send_status_update(context=context, event_queue=event_queue, message=message)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot to check the model: {ahead} run(s) ahead.")

        await status("Writing the model specification…")
        spec, error = await self._specify(context, intent, fixed, usage, document)
        if spec is None:
            return {"status": "error", "error": error}

        script, failed = "", []
        validation: dict[str, Any] = {}
        attempts: list[dict[str, Any]] = []
        root = workdir = None
        try:
            for attempt in range(1, MAX_BUILD_ATTEMPTS + 1):
                await status(f"Writing the OpenMC script (attempt {attempt} of {MAX_BUILD_ATTEMPTS})…")
                script = await self._write_script(context, spec, script or None, failed, usage)
                if root:
                    shutil.rmtree(root, ignore_errors=True)
                    root = workdir = None
                await status("Checking the model: nuclear data, overlaps, lost particles…")
                validation, root, workdir = await self._check_model(
                    script, spec, context, event_queue, on_wait
                )
                failed = [c for c in validation["checks"] if not c["passed"]]
                attempts.append({"attempt": attempt, "failed": [c["name"] for c in failed]})
                if not failed:
                    break
            return await self._report_build(
                spec, script, validation, failed, attempts, usage, workdir, context, event_queue,
                time.monotonic() - started, input_label(document[0] if document else None, intent),
            )
        finally:
            if root:
                shutil.rmtree(root, ignore_errors=True)

    async def _report_build(
        self,
        spec: dict[str, Any],
        script: str,
        validation: dict[str, Any],
        failed: list[dict[str, Any]],
        attempts: list[dict[str, Any]],
        usage: Counter,
        workdir: Path | None,
        context: RequestContext,
        event_queue: EventQueue,
        seconds: float | None = None,
        source: str = "",
    ) -> dict[str, Any]:
        """Upload the model, its report and any overlap plots; write the reply."""
        valid = not failed
        out = Path(tempfile.mkdtemp(prefix="openmc-build-"))
        try:
            script_path = out / "model.py"
            script_path.write_text(script)
            script_ref = await self._upload(
                context, event_queue, path=script_path, mime_type="text/x-python",
                description=f"OpenMC model script: {spec['title']}"
                + ("" if valid else " (did NOT pass its checks)"),
            )
            report_path = out / "model_report.md"
            report_path.write_text(model_report(
                spec, validation, valid, len(attempts), dict(usage), seconds, source
            ))
            report_ref = await self._upload(
                context, event_queue, path=report_path, mime_type="text/markdown",
                description=f"Model report: {spec['title']}: assumptions, choices, checks",
                # The structured spec: every requirement and its provenance, for tools.
                metadata={"openmc_spec": json.dumps(spec)},
            )
            # The same spec as a file (YAML: the chat shows it like the script), so
            # transport_validate_model can check the model against it later.
            spec_path = out / "model_spec.yaml"
            spec_path.write_text(spec_yaml(spec))
            spec_ref = await self._upload(
                context, event_queue, path=spec_path, mime_type="application/yaml",
                description=f"Model specification: {spec['title']}: every parameter with its source",
            )
        finally:
            shutil.rmtree(out, ignore_errors=True)
        plot_ids = await self._upload_plots(validation, workdir, spec["title"], context, event_queue)

        assumptions = assumption_lines(spec)
        limitations = [c for c in (spec.get("limitations") or spec.get("concerns") or []) if c]
        warnings_ = [w for w in (spec.get("warnings") or []) if w] + list(validation.get("warnings") or [])
        ids = {
            "script_artifact_id": script_ref.artifact_id,
            "report_artifact_id": report_ref.artifact_id,
            "spec_artifact_id": spec_ref.artifact_id,
        }
        if plot_ids:  # only for a model with overlaps: the evidence, overlaps in red
            ids["geometry_plot_artifact_ids"] = plot_ids
        details = {
            "valid": valid,
            "title": spec["title"],
            "run_mode": spec["run_mode"],
            "assumptions": assumptions,
            "limitations": limitations,
            "warnings": warnings_,
            "checks": [{"name": c["name"], "passed": c["passed"]} for c in validation.get("checks") or []],
            "attempts": len(attempts),
            "llm_tokens": usage.get("total_tokens"),
            **ids,
        }
        if not valid:
            reasons = "; ".join(f"{c['name']}: {c['detail']}" for c in failed)
            return {
                "status": "error",
                "error": (
                    f'The model "{spec["title"]}" did not pass its automated checks after {len(attempts)} '
                    f"attempt(s), so it is NOT valid: {reasons} Don't run it as is: tell the user "
                    "what failed and ask how to proceed: e.g. transport_repair_model with "
                    "script_artifact_id and spec_artifact_id, or a clearer or simpler request."
                ),
                **details,
            }
        n = len(validation["checks"])
        built_from = re.sub(r"^\*\*(\w+):\*\* ", lambda m: f"{m.group(1).lower()} ", source) if source else ""
        parts = [f'Built "{spec["title"]}"' + (f" from the {built_from}" if built_from else "") + "."]
        parts.append(f"All {n} automated checks passed"
                     + (f" (after {len(attempts)} attempts)." if len(attempts) > 1 else "."))
        parts.append(spec["summary"])
        tallies = validation.get("tallies") or []
        if tallies:
            parts.append("Tallies: " + "; ".join(
                f"{t['name']} ({', '.join(t.get('filters') or [])})" for t in tallies) + ".")
        if assumptions:
            parts.append("Assumed (show these to the user): " + "; ".join(assumptions) + ".")
        if warnings_:
            parts.append("Warnings: " + " ".join(warnings_))
        if limitations:
            parts.append("Main limitations: " + " ".join(limitations[:2]))
        parts.append(
            "The model report has the material conversions, the agent's settings and the checks."
            " Keep the reply to the user short and don't list the artifacts: the chat shows them."
            " To show the model, call transport_plot_geometry with script_artifact_id."
            " Run it only when the user asks: then call transport_run_openmc with"
            " script_artifact_id (and particles/batches if the user gave them)."
            " If the user asks to check the model again, or has changed its script, call"
            " transport_validate_model with script_artifact_id and spec_artifact_id."
            " The build is complete: report it to the user. Do not run or plot it until"
            " the user asks."
        )
        message = " ".join(parts)
        return {"status": "success", "message": message, **details}

    # --- transport_validate_model ---------------------------------------------------

    async def _validate(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_validate_model: every automated check on a script, a report with a
        suggested fix for each failure, and x-y and x-z slices for review. No LLM."""
        script, problem = await self._script_from(params, context)
        if problem:
            return {"status": "error", "error": problem}
        spec = None
        if params.get("spec_artifact_id"):
            spec, problem = await self._spec_from(params, context)
            if problem:
                return {"status": "error", "error": problem}
        go_background = self._backgrounder(context, event_queue)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot to check the model: {ahead} run(s) ahead.")

        async def validate() -> dict[str, Any]:
            await self.send_status_update(
                context=context, event_queue=event_queue,
                message="Checking the model: nuclear data, overlaps, lost particles…",
            )
            validation, root, workdir = await self._check_model(
                script, spec, context, event_queue, on_wait, review_plots=True
            )
            try:
                return await self._report_validation(validation, spec, workdir, context, event_queue)
            finally:
                if root:
                    shutil.rmtree(root, ignore_errors=True)

        return await self._hand_off(validate(), go_background, "Checking the model; the result will follow.")

    async def _spec_from(
        self, params: dict[str, Any], context: RequestContext
    ) -> tuple[dict[str, Any] | None, str | None]:
        """The model specification (YAML or JSON) from spec_artifact_id, or an error."""
        try:
            path = await self.get_artifact_file_path(
                str(params["spec_artifact_id"]), context=context, artifacts=params.get("artifacts")
            )
            if path.stat().st_size > MAX_DOCUMENT_BYTES:
                return None, f"The specification is larger than {MAX_DOCUMENT_BYTES // 1000} kB."
            spec = yaml.safe_load(path.read_text())
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            return None, f"The specification is not valid YAML or JSON: {exc}"
        except (FileNotFoundError, ValueError) as exc:
            return None, f"Could not get the specification: {exc}"
        problems = spec_problems(spec)
        if problems:
            return None, ("spec_artifact_id is not a model specification from transport_build_model "
                          "(its model_spec.yaml): " + "; ".join(problems[:5]))
        return spec, None

    async def _report_validation(
        self,
        validation: dict[str, Any],
        spec: dict[str, Any] | None,
        workdir: Path | None,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> dict[str, Any]:
        """Upload the validation report and the slices; write the reply. A model with a
        failed check is never called valid."""
        title = spec["title"] if spec else "OpenMC model"
        checks = validation.get("checks") or []
        failed = [c for c in checks if not c["passed"]]
        out = Path(tempfile.mkdtemp(prefix="openmc-check-"))
        try:
            report_path = out / "validation_report.md"
            report_path.write_text(validation_report(validation, title, spec is not None))
            report_ref = await self._upload(
                context, event_queue, path=report_path, mime_type="text/markdown",
                description=f"Validation report: {title}: "
                + (f"{len(failed)} failed check(s), NOT valid" if failed else "all checks passed"),
            )
        finally:
            shutil.rmtree(out, ignore_errors=True)
        plot_ids = await self._upload_plots(validation, workdir, title, context, event_queue)

        if failed:
            reasons = " ".join(
                f"{c['name']}: {str(c['detail'])[:400]} Suggested fix: "
                f"{fix_hint(c) or 'see the validation report.'}"
                for c in failed
            )
            message = (
                f"{len(failed)} of {len(checks)} automated checks failed, so the model is NOT "
                f"valid. {reasons} Tell the user which checks failed and the suggested fixes, and "
                "offer to repair it with transport_repair_model (same script_artifact_id and "
                "spec_artifact_id; it uses the agent's LLM). Don't run the model unless the user "
                "decides to."
            )
        else:
            message = (
                f"All {len(checks)} automated checks passed: the model is well formed and runs"
                + (", and its materials match the specification." if spec else
                   ". No specification was given, so it wasn't compared with a design.")
                + " The checks don't validate physical accuracy."
            )
        message += " The report and any geometry slices are shown in the chat; don't list them."
        result = {
            "status": "success",
            "message": message,
            "valid": not failed,
            "checks": [{"name": c["name"], "passed": c["passed"], "detail": c["detail"]} for c in checks],
            "report_artifact_id": report_ref.artifact_id,
        }
        if plot_ids:
            result["geometry_plot_artifact_ids"] = plot_ids
        return result

    async def _upload_plots(
        self,
        validation: dict[str, Any],
        workdir: Path | None,
        title: str,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> list[str]:
        """Upload the validator's geometry slices; returns their artifact ids."""
        overlaps = any(c["name"] == "overlaps in plots" and not c["passed"]
                       for c in validation.get("checks") or [])
        ids = []
        for name in validation.get("plots") or []:
            path = workdir / name if workdir else None
            if path and path.is_file():
                basis = name.removeprefix("geometry_").removesuffix(".png")
                ref = await self._upload(
                    context, event_queue, path=path, mime_type="image/png",
                    description=f"Geometry of {title}: {basis[0]}-{basis[1]} slice, coloured by material"
                    + (", overlaps in red" if overlaps else ""),
                )
                ids.append(ref.artifact_id)
        return ids

    # --- transport_repair_model -----------------------------------------------------

    async def _repair(
        self, params: dict[str, Any], context: RequestContext, event_queue: EventQueue
    ) -> dict[str, Any]:
        """transport_repair_model: check a script, then have the agent's LLM fix what
        failed, checking each repair, up to MAX_REPAIR_ATTEMPTS. The result is a new
        script; the original is never changed."""
        script, problem = await self._script_from(params, context)
        if problem:
            return {"status": "error", "error": problem}
        instructions = params.get("instructions") or ""
        if not isinstance(instructions, str) or len(instructions) > MAX_INTENT_CHARS:
            return {"status": "error", "error": f"instructions must be text of at most {MAX_INTENT_CHARS} characters"}
        spec = None
        if params.get("spec_artifact_id"):
            spec, problem = await self._spec_from(params, context)
            if problem:
                return {"status": "error", "error": problem}
        go_background = self._backgrounder(context, event_queue)
        return await self._hand_off(
            self._repair_model(script, spec, instructions.strip(), context, event_queue, go_background),
            go_background, "Repairing the model; the result will follow.",
        )

    async def _repair_model(
        self,
        script: str,
        spec: dict[str, Any] | None,
        instructions: str,
        context: RequestContext,
        event_queue: EventQueue,
        go_background: Callable[[str], Awaitable[None]],
    ) -> dict[str, Any]:
        usage: Counter = Counter()

        async def status(message: str) -> None:
            await self.send_status_update(context=context, event_queue=event_queue, message=message)

        async def on_wait(ahead: int) -> None:
            await go_background(f"Waiting for a free OpenMC slot to check the model: {ahead} run(s) ahead.")

        await status("Checking the model before repairing it…")
        before, root, _ = await self._check_model(script, spec, context, event_queue, on_wait)
        if root:
            shutil.rmtree(root, ignore_errors=True)
        failed_before = [c for c in before["checks"] if not c["passed"]]
        if not failed_before:
            return {
                "status": "success",
                "message": f"All {len(before['checks'])} automated checks already pass, so there is "
                "nothing to repair and no new script. To see the checks, use transport_validate_model.",
                "valid": True,
                "attempts": 0,
                "checks_before": [{"name": c["name"], "passed": c["passed"]} for c in before["checks"]],
            }

        current, failed, kept = script, failed_before, []
        validation: dict[str, Any] = before
        attempts = 0
        rejected: list[list[dict[str, Any]]] = []  # each failed attempt's failures
        root = workdir = None
        try:
            for attempts in range(1, MAX_REPAIR_ATTEMPTS + 1):
                await status(f"Repairing the script (attempt {attempts} of {MAX_REPAIR_ATTEMPTS})…")
                current = await self._fix_script(context, current, failed, spec, instructions, usage)
                if root:
                    shutil.rmtree(root, ignore_errors=True)
                    root = workdir = None
                await status("Checking the repaired model: nuclear data, overlaps, lost particles…")
                validation, root, workdir = await self._check_model(
                    current, spec, context, event_queue, on_wait, review_plots=True
                )
                kept = kept_checks(before, validation, {c["name"] for c in failed_before})
                failed = [c for c in validation["checks"] + kept if not c["passed"]]
                if not failed:
                    break
                rejected.append(failed)
            if failed:
                rejected.pop()  # the last attempt's failures are the result's, not a rejection
            return await self._report_repair(
                script, current, failed_before, validation, kept, failed, attempts, usage, spec,
                workdir, context, event_queue, rejected,
            )
        finally:
            if root:
                shutil.rmtree(root, ignore_errors=True)

    async def _fix_script(
        self,
        context: RequestContext,
        script: str,
        failed: list[dict[str, Any]],
        spec: dict[str, Any] | None,
        instructions: str,
        usage: Counter,
    ) -> str:
        """The script with its failed checks fixed, by the agent's LLM."""
        system = (
            read_text(PROMPTS / "repair_script.md")
            + "\n\n# OpenMC conventions\n\n"
            + read_text(PROMPTS / "openmc_model_guide.md")
        )
        body = script if script.endswith("\n") else script + "\n"
        request = f"Script:\n```python\n{body}```\n\nIt failed these checks:\n{failure_lines(failed)}"
        if spec:
            request += f"\n\nThe model's specification:\n```yaml\n{spec_yaml(spec)}```"
        if instructions:
            request += f"\n\nThe user's instructions:\n{instructions}"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": request}]
        text, used = await self._ask_llm(context, messages, SCRIPT_FLAVOR)
        usage.update({k: v for k, v in used.items() if isinstance(v, int)})
        return extract_python(text)

    async def _report_repair(
        self,
        original: str,
        repaired: str,
        failed_before: list[dict[str, Any]],
        validation: dict[str, Any],
        kept: list[dict[str, Any]],
        failed: list[dict[str, Any]],
        attempts: int,
        usage: Counter,
        spec: dict[str, Any] | None,
        workdir: Path | None,
        context: RequestContext,
        event_queue: EventQueue,
        rejected: list[list[dict[str, Any]]] | None = None,
    ) -> dict[str, Any]:
        """Upload the repaired script (a new artifact), the repair report and the
        slices; write the reply. A repair that still fails is never called valid."""
        valid = not failed
        title = spec["title"] if spec else "OpenMC model"
        diff = "".join(difflib.unified_diff(
            original.splitlines(keepends=True), repaired.splitlines(keepends=True),
            "original model.py", "repaired model.py",
        ))
        out = Path(tempfile.mkdtemp(prefix="openmc-repair-"))
        try:
            script_path = out / "model.py"
            script_path.write_text(repaired)
            script_ref = await self._upload(
                context, event_queue, path=script_path, mime_type="text/x-python",
                description=f"Repaired OpenMC model script: {title}"
                + ("" if valid else " (did NOT pass its checks)"),
            )
            report_path = out / "repair_report.md"
            report_path.write_text(repair_report(
                title, failed_before, validation, kept, diff, attempts, dict(usage), spec is not None,
                rejected,
            ))
            report_ref = await self._upload(
                context, event_queue, path=report_path, mime_type="text/markdown",
                description=f"Repair report: {title}: what failed, the changes, the checks",
            )
        finally:
            shutil.rmtree(out, ignore_errors=True)
        plot_ids = await self._upload_plots(validation, workdir, title, context, event_queue)

        details: dict[str, Any] = {
            "valid": valid,
            "attempts": attempts,
            "llm_tokens": usage.get("total_tokens"),
            "checks_before": [{"name": c["name"], "passed": False} for c in failed_before],
            "checks": [{"name": c["name"], "passed": c["passed"]}
                       for c in (validation.get("checks") or []) + kept],
            "script_artifact_id": script_ref.artifact_id,
            "report_artifact_id": report_ref.artifact_id,
        }
        if plot_ids:
            details["geometry_plot_artifact_ids"] = plot_ids
        if not valid:
            reasons = " ".join(f"{c['name']}: {str(c['detail'])[:400]}" for c in failed)
            return {
                "status": "error",
                "error": (
                    f"The repair did not pass every check after {attempts} attempt(s), so the repaired "
                    f"model is NOT valid: {reasons} Don't run it. Tell the user what still fails: they "
                    "can fix it by hand, give instructions for another repair, or rebuild the model."
                ),
                **details,
            }
        notes = [n.strip() for n in re.findall(r"#\s*REPAIRED:\s*([^#\n]+)", repaired)]
        total = len(details["checks"])
        message = (
            f"Repaired the model: all {total} checks pass"
            + (f" (after {attempts} attempts)" if attempts > 1 else "")
            + f". Fixed: {', '.join(c['name'] for c in failed_before)}. "
            + (f"Changes: {'; '.join(notes)}. " if notes else "")
            + "The repaired script is a NEW artifact: use this script_artifact_id from now on (the "
            "original is unchanged). The repair report has the diff. Keep the reply short and don't "
            "list the artifacts. Run it only when the user asks."
        )
        return {"status": "success", "message": message, **details}

    async def _upload(
        self,
        context: RequestContext,
        event_queue: EventQueue,
        *,
        path: Path,
        description: str,
        mime_type: str,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        """Upload a file as an artifact. Metadata is stored with it (not shown in the
        chat); values must be flat, as DeepLynx allows little JSON nesting. If the
        metadata is refused, the file is uploaded without it rather than lost."""
        async def send(meta: dict[str, Any] | None) -> Any:
            return await self.send_deeplynx_artifact(
                context=context,
                event_queue=event_queue,
                file_path=path,
                name=path.name,
                description=description,
                storage_config=ConnectionConfig.from_env(),
                mime_type=mime_type,
                tags=["openmc"],
                metadata=meta,
            )

        if not metadata:
            return await send(None)
        try:
            return await send(metadata)
        except Exception as exc:  # e.g. DeepLynx refusing the metadata's structure
            logger.warning("Upload of %s with metadata failed (%s); retrying without it.", path.name, exc)
            return await send(None)


if __name__ == "__main__":
    agent = PrometheusTransportAgent(agent_name="Prometheus Transport Agent")
    agent.run()
