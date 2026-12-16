# Prometheus Transport Agent

The CELS Prometheus transport agent: it brings the [OpenMC](https://docs.openmc.org)
Monte Carlo particle transport code to the Genesis Prometheus platform.

**Status:** minimal agent (task 14.2.1), plus a first model-building skill. It runs
an OpenMC model given as a Python script and returns k-eff with its uncertainty.
It can also build the model from a description of the design
(`transport_build_model`, below).

## How it works

```
User in the Prometheus chat: "Compute k-eff of a PWR pin cell"
  │
  ▼
Orchestrator (LLM) ── writes an OpenMC Python script ──► skill transport_run_openmc(script)
                                                              │
  This agent's container ◄────────────────────────────────────┘
    agent.py   validates the request, waits for a free run slot, runs runner.py
    runner.py  (OpenMC's own Python) runs the script, checks the run's size,
               runs OpenMC, and summarizes the statepoint
  │
  ▼
Reply: "k-eff = 1.16054 ± 0.00056 (...)", plus artifacts stored in DeepLynx:
the statepoint (download), the script that ran, and a run report (Markdown)
```

- **`transport_run_openmc`** runs a `script` (or a `script_artifact_id`): a
  complete OpenMC Python script that builds the model and ends with
  `model.export_to_model_xml()`. Optional `particles`, `batches` and `inactive`
  override the script's settings; `keff_uncertainty_pcm` or `tally_relative_error`
  (with an optional `max_batches`) run until a target uncertainty is met (OpenMC
  triggers), and `seed` sets the seed. These edit the exported XML, never the script;
  the run then also returns that `model.xml`, to reproduce it. The card's
  `usage_notes` tell the orchestrator how to write it.
- **`transport_build_model`** turns a description of the design into a checked
  model (see "Building models" below). The orchestrator then runs it with
  `transport_run_openmc` and the model's `script_artifact_id`.
- **`transport_validate_model`** runs the same automated checks on any script (or
  `script_artifact_id`), without an LLM: for a script the user wrote or changed, or
  to check a built model again. Given a build's `spec_artifact_id`, it also compares
  the materials with the spec. It returns `validation_report.md`, with a suggested fix
  for each failed check, and x-y and x-z slices (overlaps in red).
- **`transport_repair_model`** fixes a script that fails those checks: the agent's LLM
  (`prompts/repair_script.md`) makes the smallest change for each failure, marked
  `# REPAIRED:`, and the result is checked again, up to 3 attempts. The materials, run
  settings and tallies must stay as they were unless a failed check was about them.
  It returns a new script (the original is untouched) and `repair_report.md` with the
  diff.
- **`transport_estimate_run`** estimates a run before it starts, without an LLM: a
  pilot of 42 batches of up to 1,000 particles (`runner.py --estimate`) measures the
  model's speed and how fast k-eff's and the tallies' uncertainties fall. The agent
  scales these to the run asked for: wall time, CPU core-hours, the batches a
  `keff_uncertainty_pcm` or `tally_relative_error` target needs, and whether that fits
  the run limits (if not, the best uncertainty within them). On a pin cell and an
  assembly, times came within 10% and a target's batches within 0.8–1.5×.
- **A second skill, `transport_plot_geometry`**, plots an x-y, x-z or y-z slice of a
  model (optionally zoomed or moved) from a script or a previous run's script
  artifact. It builds the model without running transport.
- **A third skill, `transport_plot_results`**, plots one tally from a previous run's
  statepoint: an energy spectrum, a mesh map (cmocean's balance colormap), or a bar
  chart over cells. Given the run's script too, mesh maps show the model's material
  boundaries.
- **The agent runs OpenMC itself.** If the script calls `model.run()` or
  `openmc.run()`, the model is exported and the script stops there; code after the
  call does not run.
- **What comes back:** k-eff ± σ, the three k-eff estimators (collision,
  absorption, track-length), the leakage fraction, and every tally in the model.
  Tallies of up to 50 rows include their values; larger ones (e.g. mesh tallies)
  are listed by size and stay in the statepoint. Geometry plots are drawn only
  when asked for (`transport_plot_geometry`). The cost too: wall time, threads,
  CPU core-hours, and particles per second (`run_report.md`'s Compute table).
- **Fixed-source runs** (neutron or photon) work the same way; their results are
  the tallies and the leakage fraction, with no k-eff.
- **Errors go back to the orchestrator** with the traceback and the end of OpenMC's
  output, so it can fix the script and try again.

### Building models

`transport_build_model` takes the user's `design_intent` (and optional fixed
`parameters`) and uses the agent's own LLM (`LLM_CONFIG_PROFILE`) in four steps:

1. **Specify:** a JSON spec of the model in which every parameter is marked as
   taken from the request or assumed, with a reason (`prompts/build_spec.md`).
2. **Write:** the OpenMC script from the spec alone, following
   `prompts/openmc_model_guide.md` and the reviewed scripts in `examples/`.
3. **Validate** (`runner.py --validate`, no LLM): the nuclear data has every
   nuclide, every material has a density, the run settings are sane, no overlaps
   in the central x-y and x-z slices, and a short geometry-debug run finds no overlaps or
   lost particles. The model's materials must also match the spec.
4. **Repair:** failed checks go back to step 2, up to 3 scripts in all. A model
   that still fails is returned as an error saying it is not valid, never as a
   valid model.

Artifacts: the script, the spec (`model_spec.yaml`, which `transport_validate_model`
takes as `spec_artifact_id`) and a model report (`model_report.md`: assumptions with
reasons, the agent's choices, tallies, limitations, checks, token use), plus, only for
a model with overlaps, x-y and x-z plots with the overlaps in red. A build costs 2–5 LLM calls.
The model isn't run until the user asks; `transport_run_openmc` takes its
`script_artifact_id`, optionally with `particles`, `batches` and `inactive` to
change the run size without rebuilding.

### Isolation

The script is code written by an LLM, so each run is kept away from the agent:

- It runs in a separate process, as the unprivileged `openmc` user, in a fresh
  temporary folder that is deleted afterwards.
- Its environment holds only `PATH`, `HOME`, `MPLBACKEND`, `OMP_NUM_THREADS`,
  `OPENMC_CROSS_SECTIONS` and `OPENMC_MAX_PARTICLE_HISTORIES`: no platform, DeepLynx
  or LLM secrets.
- It is stopped after `OPENMC_RUN_TIMEOUT_S` (600 s by default).

**Not yet isolated:** the script can still reach the network, and it shares the
container's CPU and memory. Fix both before deploying on a shared server.

### Sharing the CPUs

Every run happens inside this one container, so runs take turns:

- **Runs at once:** at most `OPENMC_MAX_CONCURRENT_RUNS` (default 1, which suits
  4 CPUs with 4 threads per run). Later runs wait in line, first come first
  served, and the user sees how many runs are ahead.
- **Queue length:** at most `OPENMC_MAX_QUEUED_RUNS` (default 4) runs wait. Beyond
  that, requests are refused with "queue is full".
- **Per user:** at most `OPENMC_MAX_RUNS_PER_USER` (default 2) running or waiting.
- **Run size:** runs larger than `OPENMC_MAX_PARTICLE_HISTORIES` (particles ×
  batches, default 10,000,000) are refused before OpenMC starts. This guards
  against oversized requests; it is not a security boundary.
- **Long runs go to the background:** a run that has to wait, or runs longer than
  `OPENMC_BACKGROUND_AFTER_S` (default 60 s), is declared long-running. The
  orchestrator can then give the chat back to the user and deliver the result
  when it's ready.

## Requirements

- **The Prometheus platform** ([prometheus_core](https://github.com/idaholab/prometheus_core),
  `devel` branch), running locally with `LOCAL_SDK=true` so its `prometheus_api:local`
  base image exists.
- **DeepLynx**, which stores the artifacts.
- **An OpenMC nuclear data library** in HDF5 format. `make up` downloads
  ENDF/B-VII.1 the first time (see below), so you only need one if you want to use
  your own.

OpenMC itself does not need to be installed: the image includes it (see below).

## Setup

```bash
cp .env.example .env
```

Fill in `.env`:

| Setting | Value |
|---|---|
| `AGENT_SECRET`, `REDIS_PASSWORD` | Same as in `prometheus_core/platform/.env`. |
| `LLM_CONFIG_PROFILE`, `LLM_API_KEY` | Same as the platform (AskSage: `anl_asksage`). |
| `DEEPLYNX_*` | Your DeepLynx key and secret, and its organization, project and data source IDs. Set `DEEPLYNX_DATA_SOURCE_ID`: left empty, the agent crashes. For local DeepLynx, `DEEPLYNX_BASE_URL=http://prometheus.host.internal:5000/api/v1/`. |
| `NUCLEAR_DATA_DIR` | Leave empty to use the downloaded library, or set a nuclear data folder on this machine (`cross_sections.xml` at its top, `chmod -R o+rX`). |
| `NUCLEAR_DATA_LIBRARY` | The library's name, reported with every result (e.g. `ENDF/B-VII.1`). |

The optional limits above (concurrency, queue, size, timeout, threads) are listed
at the end of `.env.example`.

## Run

Start the platform first (`make up` in `prometheus_core/platform/`), then here:

```bash
make up          # build and start (detached); the first build takes a few minutes
make logs        # follow the agent's log
make down        # stop it
```

Rebuild with `make up` after changing `agent.py`, `runner.py` or
`agent_card.json`; only the last image layer is rebuilt. Start a new chat
afterwards, so the orchestrator sees the updated card.

### Try it

In a new conversation at <http://localhost:5150>:

- *"Use OpenMC to compute k-eff of the OpenMC example PWR pin cell
  (openmc.examples.pwr_pin_cell)."* With ENDF/B-VII.1, expect about **1.1605**: the
  reference is 1.16054 ± 0.00056 (150 batches, 20 inactive, 20,000 particles).
- *"What's k-eff of a UO2 PWR pincell at 3% enrichment?"* Here the orchestrator
  writes the whole model; check the script artifact to see what it built.

## Tests

```bash
uv sync
uv pip install -e ../prometheus_core/sdk   # prometheus_api, matching your platform
uv run pytest                              # unit tests; no OpenMC needed
uv run ruff check .
```

The unit tests replace `runner.py` with small fakes. The `integration` tests run
real OpenMC, so they run inside the agent image. After `make up` (or a build):

```bash
docker run --rm -v "$PWD":/src -w /src \
    -v "${NUCLEAR_DATA_DIR:-openmc_endfb-vii.1}":/nuclear_data:ro \
    -e OPENMC_CROSS_SECTIONS=/nuclear_data/cross_sections.xml \
    -e PATH=/opt/openmc/bin:/usr/bin:/bin -e PYTHONPATH=/src \
    --entrypoint sh prometheus_transport_agent-prometheus-transport-agent -c \
    '/opt/openmc/bin/python -m pip install -q pytest &&
     /opt/openmc/bin/python -m pytest -p no:cacheprovider --noconftest tests/test_runner.py'
```

GitHub Actions runs the unit tests and lint on every push to `main` and every pull
request (`.github/workflows/unit-tests.yml`), installing `prometheus_api` from
`prometheus_core` at `PROMETHEUS_CORE_REF` (`devel`).

## How OpenMC and the nuclear data get into the container

- **OpenMC:** the `Dockerfile` installs OpenMC 0.16.0 from conda-forge (the build
  without DAGMC or MPI) into its own environment at `/opt/openmc`. The agent runs on
  the base image's Python; only `runner.py` uses `/opt/openmc/bin/python`, which
  keeps conda's libraries away from `prometheus_api`. Don't put `/opt/openmc/bin` on
  the global `PATH`.
- **Nuclear data:** the agent mounts a library read-only at `/nuclear_data` and
  sets `OPENMC_CROSS_SECTIONS=/nuclear_data/cross_sections.xml`. The image itself
  contains no data. By default the library is the Docker volume
  `openmc_endfb-vii.1`, shared by every checkout on the machine. Before the
  agent starts, the one-shot `nuclear-data` service (`fetch_nuclear_data.py`, also
  `make nuclear-data`) fills it if `cross_sections.xml` is missing: it downloads
  `NUCLEAR_DATA_URL` (ENDF/B-VII.1 by default, about 1.7 GB), checks
  `NUCLEAR_DATA_SHA256`, and unpacks it (5.9 GB). If `NUCLEAR_DATA_DIR` is set, that
  host folder is used instead. To switch libraries, set `NUCLEAR_DATA_URL`,
  `NUCLEAR_DATA_SHA256` and `NUCLEAR_DATA_LIBRARY`, and give it its own volume with
  `NUCLEAR_DATA_VOLUME` (e.g. `openmc_endfb-viii.0`) or an empty `NUCLEAR_DATA_DIR`
  folder; the fetch refuses to mix libraries.

Both are under discussion: building OpenMC from source (any version or branch,
DAGMC, MPI), a shared prebuilt image, and how a shared deployment provides the data
(e.g. a read-only shared volume at the same `/nuclear_data` path).

## Files

| File | Purpose |
|---|---|
| `agent.py` | The agent: validation, the run queue, running `runner.py`, uploading artifacts, the reply. |
| `runner.py` | Runs inside OpenMC's Python: runs the script, checks the run's size, runs OpenMC, summarizes the statepoint and tallies, plots the geometry, validates built models, runs the estimate's pilot, writes `result.json`. Never imports `prometheus_api`. |
| `agent_card.json` | The skills and their instructions for the orchestrator. |
| `prompts/` | The model-building prompts and the OpenMC conventions guide. |
| `examples/` | Reviewed example models the build step follows; the tests validate them. |
| `Dockerfile` | The platform base image plus OpenMC and the `openmc` user. |
| `docker-compose.yml` | The container: settings, nuclear data mount, healthcheck; the one-shot `nuclear-data` service. |
| `fetch_nuclear_data.py` | Downloads and unpacks the nuclear data library into its volume, if missing. |
| `docker-compose.net_internal.yml` / `net_external.yml` | Which network the agent joins; `make` picks internal by default. |
| `Makefile` | `make up`, `up-fg`, `down`, `logs`, `nuclear-data`. |
| `.env.example` | Settings to copy into `.env` (git-ignored; never commit it). |
| `tests/` | Unit tests (`test_agent.py`, `test_runner.py`, `test_fetch_nuclear_data.py`) and the integration tests. |
| `workflows/` | From the agent template; not used yet. |

## Platform notes

This agent targets the current `prometheus_core` `devel` platform. If you start a
new agent from an older template, these differ:

- It registers with the platform backend: `REGISTRY_URL=http://backend:8000`, with
  `AGENT_SECRET` as the token (not LiteLLM).
- The LLM key is `LLM_API_KEY` (not `ASKSAGE_API_KEY`).
- The card has `"streaming": true`; without it, the platform repeats
  input-required forms.
