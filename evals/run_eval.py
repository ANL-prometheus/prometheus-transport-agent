"""Run evaluation tasks end to end through the platform and write a scored report.

Each task (evals/tasks/*.yaml) is a prompt, a reference answer and a list of
checks. For each run, the runner logs in to the platform backend as a user,
starts a new conversation, sends the prompt (the same API the GUI uses), and
runs every check on the reply and its artifacts. Results go to evals/reports/.

Needs the platform and this agent running, and a platform account set in .env:
EVAL_USERNAME and EVAL_PASSWORD. EVAL_BACKEND_URL defaults to
http://localhost:8600 (the backend's host port, BACKEND_PORT).

    make eval                                   # every task
    make eval TASKS="pincell_uo2_3pct" REPEAT=3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

EVALS = Path(__file__).resolve().parent
TURN_TIMEOUT_S = 1800  # one chat turn, including OpenMC runs
MAX_TURNS = 4


def read_dotenv(path: Path, keys: tuple[str, ...]) -> dict[str, str]:
    """Read a few settings from .env, without printing them."""
    values = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() in keys:
                values[key.strip()] = value.strip().strip('"').strip("'")
    return {k: os.environ.get(k) or values.get(k, "") for k in keys}


# --- Talking to the platform ---------------------------------------------------


class Platform:
    """A logged-in user of the platform backend."""

    def __init__(self, base_url: str):
        self.http = httpx.AsyncClient(base_url=base_url, timeout=TURN_TIMEOUT_S)
        self.task_done: dict[str, asyncio.Future] = {}
        self._events: asyncio.Task | None = None

    async def login(self, username: str, password: str) -> None:
        r = await self.http.post("/api/auth/login", json={"username": username, "password": password})
        if r.status_code == 401:
            raise SystemExit("Login failed: check EVAL_USERNAME and EVAL_PASSWORD in .env.")
        r.raise_for_status()
        self._events = asyncio.create_task(self._listen())

    async def _listen(self) -> None:
        """Collect task_done events, for runs that continue in the background."""
        async with self.http.stream("GET", "/api/events", timeout=None) as r:
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    event = json.loads(line[5:])
                    if event.get("type") == "task_done":
                        self._future(event["task_id"]).set_result(event)

    def _future(self, task_id: str) -> asyncio.Future:
        return self.task_done.setdefault(task_id, asyncio.get_running_loop().create_future())

    async def new_conversation(self) -> None:
        (await self.http.post("/api/sessions", json={})).raise_for_status()

    async def send(self, **body) -> dict:
        r = await self.http.post("/api/chat/messages", json={"turn_id": str(uuid.uuid4()), **body})
        r.raise_for_status()
        reply = r.json()
        if reply.get("status") == "backgrounded" and reply.get("task_id"):
            done = await asyncio.wait_for(self._future(reply["task_id"]), TURN_TIMEOUT_S)
            reply = done.get("response") or {"status": "error", "message": done.get("message")}
        return reply

    async def artifact_text(self, artifact: dict) -> str:
        r = await self.http.get(f"/api/artifacts/{artifact['artifact_id']}/content")
        r.raise_for_status()
        return r.text

    async def close(self) -> None:
        if self._events:
            self._events.cancel()
        await self.http.aclose()


# --- What one run produced -------------------------------------------------------


class Run:
    def __init__(self, replies: list[dict], seconds: float, summary: dict | None):
        self.replies = replies
        self.reply = replies[-1]
        self.seconds = seconds
        self.summary = summary  # the numbers from the agent's last run report
        self.artifacts = [a for r in replies for a in r.get("artifacts") or []]

    @property
    def status(self) -> str:
        return str(self.reply.get("status"))

    @property
    def text(self) -> str:
        r = self.reply
        return r.get("report") or r.get("response_text") or r.get("message") or ""

    def artifact_kinds(self) -> set[str]:
        kinds = set()
        for a in self.artifacts:
            name, mime = a.get("name") or "", a.get("mime_type") or ""
            if name == "run_report.md":
                kinds.add("report")
            elif name.startswith("statepoint") and name.endswith(".h5"):
                kinds.add("statepoint")
            elif mime == "text/x-python" or name.endswith(".py"):
                kinds.add("script")
            elif mime == "image/png":
                kinds.add("geometry_plot")
        return kinds


async def run_task(platform: Platform, task: dict) -> Run:
    await platform.new_conversation()
    start = time.monotonic()
    replies = [await platform.send(query=task["prompt"])]
    # Approve plans; answer questions only from the task file.
    while len(replies) < MAX_TURNS:
        status = replies[-1].get("status")
        if status == "plan_ready" and not replies[-1].get("auto_approve"):
            replies.append(await platform.send(plan_approved=True))
        elif status == "needs_info" and task.get("followup_answers"):
            replies.append(await platform.send(followup_answers=task["followup_answers"]))
        else:
            break
    seconds = time.monotonic() - start

    run = Run(replies, seconds, None)
    reports = [a for a in run.artifacts if a.get("name") == "run_report.md"]
    if reports:
        run.summary = run_data(await platform.artifact_text(reports[-1]))
    return run


ROWS = {
    "Particles per batch": "particles",
    "Batches": "batches",
    "Inactive batches": "inactive",
    "Nuclear data": "nuclear_data_library",
    "OpenMC": "openmc_version",
}


def run_data(report: str) -> dict | None:
    """The run's numbers from the agent's run report (its visible lines)."""
    match = re.search(r"\*\*k-eff = ([0-9.]+) ± ([0-9.eE+-]+)\*\*", report)
    if not match:
        return None
    data = {"keff": float(match.group(1)), "keff_std": float(match.group(2))}
    for label, key in ROWS.items():
        row = re.search(rf"^\| {re.escape(label)} \| ([^|]+) \|$", report, re.MULTILINE)
        if row:
            value = row.group(1).strip()
            data[key] = int(value.replace(",", "")) if value.replace(",", "").isdigit() else value
    return data


# --- Checks: each returns (passed, detail) ----------------------------------------


def check_keff_within(run: Run, task: dict, sigmas: float = 3) -> tuple[bool, str]:
    ref = task["reference"]
    if ref.get("keff") is None:
        return False, "no reference k-eff in the task file"
    if not run.summary or run.summary.get("keff") is None:
        return False, "no k-eff in the agent's run report"
    k, s = run.summary["keff"], run.summary.get("keff_std") or 0.0
    diff = k - ref["keff"]
    combined = math.hypot(s, ref["keff_std"])
    return abs(diff) <= sigmas * combined, (
        f"k = {k:.5f} ± {s:.5f}, reference {ref['keff']:.5f} ± {ref['keff_std']:.5f}, "
        f"diff {diff * 1e5:+.0f} pcm ({abs(diff) / combined:.1f}σ)"
    )


def check_artifacts(run: Run, task: dict, *kinds: str) -> tuple[bool, str]:
    missing = [k for k in kinds if k not in run.artifact_kinds()]
    return not missing, f"missing: {', '.join(missing)}" if missing else "all present"


def check_reply_mentions_uncertainty(run: Run, task: dict) -> tuple[bool, str]:
    found = re.search(r"±|\+/-|uncertaint|std\.? ?dev|σ", run.text, re.I)
    return bool(found), "found" if found else "the reply gives no uncertainty"


CHECKS = {
    "keff_within": check_keff_within,
    "artifacts": check_artifacts,
    "reply_mentions_uncertainty": check_reply_mentions_uncertainty,
}


def run_checks(run: Run, task: dict) -> list[dict]:
    outcomes = []
    for spec in task["checks"]:
        name, args = (spec, None) if isinstance(spec, str) else next(iter(spec.items()))
        func = CHECKS[name]
        if isinstance(args, dict):
            passed, detail = func(run, task, **args)
        elif isinstance(args, list):
            passed, detail = func(run, task, *args)
        else:
            passed, detail = func(run, task)
        outcomes.append({"check": name, "passed": passed, "detail": detail})
    return outcomes


# --- Report ---------------------------------------------------------------------------


def write_report(records: list[dict], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out_dir / f"{stamp}.json").write_text(json.dumps(records, indent=2) + "\n")

    by_task: dict[str, list[dict]] = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    scores = {t: sum(r["passed"] for r in rs) / len(rs) for t, rs in by_task.items()}
    lines = [
        f"# Evaluation {stamp}",
        "",
        f"**Score: {sum(scores.values()) / len(scores):.0%}** over {len(scores)} task(s).",
        "",
        "| Task | Run | Pass | Status | Time | Failed checks |",
        "|---|---|---|---|---|---|",
    ]
    for r in records:
        failed = "; ".join(f"{c['check']}: {c['detail']}" for c in r["checks"] if not c["passed"])
        lines.append(
            f"| {r['task']} | {r['run']} | {'yes' if r['passed'] else 'no'} | {r['status']} "
            f"| {r['seconds']:.0f} s | {failed or '-'} |"
        )
    lines += ["", "## Details", ""]
    for r in records:
        lines.append(f"### {r['task']} #{r['run']}")
        lines += [f"- {c['check']}: {'pass' if c['passed'] else 'FAIL'} ({c['detail']})" for c in r["checks"]]
        lines += [f"- setup: `{json.dumps(r['setup'])}`", "", "Reply:", "", "> " + r["reply"].replace("\n", "\n> "), ""]
    path = out_dir / f"{stamp}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tasks", nargs="*", help="task ids (default: all)")
    parser.add_argument("--repeat", type=int, help="runs per task (default: the task's own)")
    args = parser.parse_args()

    tasks = [yaml.safe_load(f.read_text()) for f in sorted((EVALS / "tasks").glob("*.yaml"))]
    if args.tasks:
        tasks = [t for t in tasks if t["id"] in args.tasks]
    if not tasks:
        print("No matching tasks.", file=sys.stderr)
        return 1

    env = read_dotenv(EVALS.parent / ".env", ("EVAL_USERNAME", "EVAL_PASSWORD", "EVAL_BACKEND_URL"))
    if not env["EVAL_USERNAME"] or not env["EVAL_PASSWORD"]:
        print("Set EVAL_USERNAME and EVAL_PASSWORD (a platform account) in .env.", file=sys.stderr)
        return 1
    platform = Platform(env["EVAL_BACKEND_URL"] or "http://localhost:8600")
    await platform.login(env["EVAL_USERNAME"], env["EVAL_PASSWORD"])

    records = []
    try:
        for task in tasks:
            for i in range(1, (args.repeat or task.get("repeat", 1)) + 1):
                print(f"{task['id']} #{i} ...", flush=True)
                try:
                    run = await run_task(platform, task)
                    checks = run_checks(run, task)
                    status, seconds, reply = run.status, run.seconds, run.text
                    setup = {
                        k: (run.summary or {}).get(k)
                        for k in ("openmc_version", "nuclear_data_library", "particles", "batches", "inactive")
                    }
                except Exception as exc:  # a crashed run is a failed run, not a crashed suite
                    checks = [{"check": "run", "passed": False, "detail": f"{type(exc).__name__}: {exc}"}]
                    status, seconds, setup, reply = "crashed", 0.0, {}, ""
                passed = all(c["passed"] for c in checks)
                print(f"  {'PASS' if passed else 'FAIL'} ({status}, {seconds:.0f} s)", flush=True)
                for c in checks:
                    print(f"    {c['check']}: {'pass' if c['passed'] else 'FAIL'} - {c['detail']}")
                records.append(
                    {
                        "task": task["id"],
                        "run": i,
                        "passed": passed,
                        "status": status,
                        "seconds": seconds,
                        "checks": checks,
                        "setup": setup,
                        "reply": reply,
                    }
                )
    finally:
        await platform.close()

    print(f"Report: {write_report(records, EVALS / 'reports')}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
