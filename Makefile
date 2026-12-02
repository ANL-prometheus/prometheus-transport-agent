COMPOSE := docker compose

COMPOSE_BASE := docker-compose.yml
COMPOSE_NET_INTERNAL := docker-compose.net_internal.yml
COMPOSE_NET_EXTERNAL := docker-compose.net_external.yml

# Read only the external-mode selectors from .env. Docker Compose still reads
# .env itself for service configuration interpolation.
define read_dotenv
$(strip $(shell if [ -f .env ]; then sed -n 's/^[[:space:]]*$(1)[[:space:]]*=[[:space:]]*//p' .env | tail -n 1; fi))
endef

EXTERNAL_AGENT_HOST ?= $(call read_dotenv,EXTERNAL_AGENT_HOST)
EXTERNAL_AGENT_PORT ?= $(call read_dotenv,EXTERNAL_AGENT_PORT)
export EXTERNAL_AGENT_HOST EXTERNAL_AGENT_PORT

# Set LOCAL_SDK=true (in .env or on the command line) to build FROM the
# prometheus_api base image the platform built locally (`make base-image` in
# platform/) instead of pulling from the registry. Must match platform/Makefile.
LOCAL_SDK ?= $(call read_dotenv,LOCAL_SDK)
LOCAL_SDK_IMAGE := prometheus_api:local

ifeq ($(LOCAL_SDK),true)
export PROMETHEUS_API_BASE_IMAGE_REPO := prometheus_api
export PROMETHEUS_API_BASE_IMAGE_HASH := local
endif

HAS_EXTERNAL_AGENT_HOST := $(if $(strip $(EXTERNAL_AGENT_HOST)),yes,no)
HAS_EXTERNAL_AGENT_PORT := $(if $(strip $(EXTERNAL_AGENT_PORT)),yes,no)

ifeq ($(HAS_EXTERNAL_AGENT_HOST)-$(HAS_EXTERNAL_AGENT_PORT),no-no)
NETWORK_MODE := internal
COMPOSE_NET := -f $(COMPOSE_NET_INTERNAL)
else ifeq ($(HAS_EXTERNAL_AGENT_HOST)-$(HAS_EXTERNAL_AGENT_PORT),yes-yes)
NETWORK_MODE := external
COMPOSE_NET := -f $(COMPOSE_NET_EXTERNAL)
else
NETWORK_MODE := invalid
COMPOSE_NET :=
endif

COMPOSE_FILES := $(strip -f $(COMPOSE_BASE) $(COMPOSE_NET))

.PHONY: help validate-network check-base-image nuclear-data up up-fg down logs

help: ##@ (Default) Print listing of key targets with their descriptions
	@printf "\nUsage: make <command>\n"
	@grep -F -h "##@" $(MAKEFILE_LIST) | grep -Fv grep | grep -Fv 'FS =' | sed 's/\\$$//' | \
	awk 'BEGIN {FS = ":*[[:space:]]*##@[[:space:]]*"}; \
	{ \
		if ($$2 == "") next; \
		else if ($$0 ~ /^#/) printf "\n\n%s\n", $$2; \
		else if ($$1 == "") printf "     %-20s%s\n", "", $$2; \
		else printf "\n    \033[34m%-20s\033[0m %s", $$1, $$2; \
	}'
	@printf "\n\n"

##@
##@ Compose
##@

validate-network:
ifeq ($(NETWORK_MODE),invalid)
	$(error EXTERNAL_AGENT_HOST and EXTERNAL_AGENT_PORT must be set together, or neither set)
else ifeq ($(NETWORK_MODE),internal)
	@if [ -z "$$(docker network ls -q -f name=^prometheus_platform_agent-network$$)" ]; then \
		echo "\nThe Prometheus Platform must be launched first when internal network mode is selected."; \
		echo "For standalone agent testing/debugging launch with:"; \
		echo "EXTERNAL_AGENT_HOST=localhost EXTERNAL_AGENT_PORT=8000 make $(MAKECMDGOALS)\n"; \
		exit 1; \
	fi
endif

check-base-image:
ifeq ($(LOCAL_SDK),true)
	@if ! docker image inspect $(LOCAL_SDK_IMAGE) >/dev/null 2>&1; then \
		echo "\nLOCAL_SDK=true but the $(LOCAL_SDK_IMAGE) base image does not exist."; \
		echo "Build it from the monorepo first:"; \
		echo "  make -C <monorepo>/platform base-image\n"; \
		exit 1; \
	fi
endif

nuclear-data: ##@ Download the nuclear data library into its volume, if missing (run by up)
nuclear-data: validate-network
	$(COMPOSE) $(COMPOSE_FILES) run --rm nuclear-data

up: ##@ Build and start the agent (detached)
up: validate-network check-base-image nuclear-data
	$(COMPOSE) $(COMPOSE_FILES) up --build -d

up-fg: ##@ Build and start the agent (foreground)
up-fg: validate-network check-base-image nuclear-data
	$(COMPOSE) $(COMPOSE_FILES) up --build

down: ##@ Stop and remove the agent
down: validate-network
	$(COMPOSE) $(COMPOSE_FILES) down

logs: ##@ Tail agent logs (SERVICE=name for one service)
logs: validate-network
	$(COMPOSE) $(COMPOSE_FILES) logs -f $(SERVICE)

##@
##@ Evaluation
##@

AGENT_IMAGE := prometheus_transport_agent-prometheus-transport-agent
NUCLEAR_DATA ?= $(or $(call read_dotenv,NUCLEAR_DATA_DIR),$(call read_dotenv,NUCLEAR_DATA_VOLUME),openmc_endfb-vii.1)

.PHONY: eval eval-reference check-spec

eval: ##@ Run evaluation tasks through the platform (TASKS="id ..." REPEAT=n)
	uv run python evals/run_eval.py $(TASKS) $(if $(REPEAT),--repeat $(REPEAT),)

eval-reference: ##@ Run a task's reference model in the agent image and print k-eff (TASK=id)
	@test -n "$(TASK)" || { echo "Set TASK=<task id>"; exit 1; }
	docker run --rm --user openmc -w /tmp \
		-v "$(CURDIR)/evals/references":/ref:ro -v "$(NUCLEAR_DATA)":/nuclear_data:ro \
		-e OPENMC_CROSS_SECTIONS=/nuclear_data/cross_sections.xml -e OMP_NUM_THREADS=4 \
		--entrypoint sh $(AGENT_IMAGE) -c \
		'/opt/openmc/bin/python /ref/$(TASK).py && /opt/openmc/bin/openmc -s 4 > openmc.log && \
		 /opt/openmc/bin/python -c "import glob, openmc; \
		 sp = openmc.StatePoint(sorted(glob.glob(\"statepoint.*.h5\"))[-1]); \
		 print(f\"keff: {sp.keff.n:.6f}\nkeff_std: {sp.keff.s:.6f}\")"'

check-spec: ##@ Check a generated model against the PWR assembly specification (SCRIPT=path/to/model.py)
	@test -n "$(SCRIPT)" || { echo "Set SCRIPT=<path to model.py>"; exit 1; }
	docker run --rm --user openmc -w /tmp \
		-v "$(CURDIR)/evals/references":/ref:ro -v "$(abspath $(dir $(SCRIPT)))":/model:ro \
		-v "$(NUCLEAR_DATA)":/nuclear_data:ro -e OPENMC_CROSS_SECTIONS=/nuclear_data/cross_sections.xml \
		--entrypoint /opt/openmc/bin/python $(AGENT_IMAGE) \
		/ref/pwr_assembly_spec_check.py /model/$(notdir $(SCRIPT))
