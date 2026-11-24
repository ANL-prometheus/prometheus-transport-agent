# syntax=docker/dockerfile:1
# The base image bundles Python 3.12, prometheus_api, and all agent
# infrastructure (a2a, starlette, uvicorn).  Its hash is pinned in the
# platform's Makefile / your .env and passed in as a build argument — you never
# edit the FROM line directly; you change PROMETHEUS_API_BASE_IMAGE_HASH.
ARG PROMETHEUS_API_BASE_IMAGE_REPO=containers.github.inl.gov/genesis/prometheus_api
ARG PROMETHEUS_API_BASE_IMAGE_HASH

# micromamba, to install OpenMC from conda-forge (it is not on PyPI). The image
# is multi-arch, so this works on Apple Silicon and x86_64 hosts alike.
FROM mambaorg/micromamba:2.10.0-ubuntu24.04 AS micromamba

FROM ${PROMETHEUS_API_BASE_IMAGE_REPO}:${PROMETHEUS_API_BASE_IMAGE_HASH}

# Corporate proxy settings for the build only (optional). Docker passes these
# predefined build args to RUN steps; they are deliberately not baked into the
# image, so at runtime the agent reaches backend, Redis and DeepLynx directly.
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY

WORKDIR /app

# OpenMC lives in its own conda env at /opt/openmc. The agent itself keeps
# running on the base image's Python; only runner.py uses /opt/openmc/bin/python,
# so conda's libraries never mix with prometheus_api's. This layer comes before
# the agent code so code changes don't reinstall OpenMC.
COPY --from=micromamba /bin/micromamba /usr/local/bin/micromamba
ENV MAMBA_ROOT_PREFIX=/opt/mamba
RUN micromamba create -y -p /opt/openmc -c conda-forge \
        python=3.12 "openmc=0.16.0=nodagmc_nompi_*" \
    && micromamba clean -a -y \
    && /opt/openmc/bin/python -c "import openmc; print('OpenMC', openmc.__version__)"

# Model scripts run as this unprivileged user (see agent.py).
RUN useradd --system --create-home --shell /usr/sbin/nologin openmc

# Tell uv (the package manager) to install into the system Python — where
# prometheus_api already lives — rather than creating a separate virtualenv.
ENV UV_PROJECT_ENVIRONMENT="/usr/local" \
    UV_LINK_MODE=copy

# Copy the dependency manifest first so Docker can cache this layer.
# If pyproject.toml hasn't changed, the next RUN is skipped on rebuild.
COPY pyproject.toml /app/

# Install your agent's extra dependencies (not prometheus_api itself — it's in
# the base image).  The cache mount speeds up repeated builds on the same host.
RUN --mount=type=cache,id=prometheus-uv-cache,target=/root/.cache/uv,sharing=locked \
    uv sync --no-dev --no-install-project --inexact

# Copy agent source last so code changes don't invalidate the dependency cache.
COPY agent.py /app/agent.py
COPY runner.py /app/runner.py
COPY agent_card.json /app/agent_card.json
COPY prompts /app/prompts
COPY examples /app/examples
COPY workflows /app/workflows

# Port is configured via the AGENT_PORT environment variable (default 8000).
EXPOSE ${AGENT_PORT}

CMD ["python", "agent.py"]
