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

# cmocean's colormaps for the flux plots. A layer of its own, so adding plotting
# packages doesn't reinstall OpenMC.
RUN micromamba install -y -p /opt/openmc -c conda-forge cmocean \
    && micromamba clean -a -y

# Fira Sans for the plots (SIL Open Font License), from Google's fonts repository
# at a pinned commit; ADD checks each file's SHA-256.
ARG FONTS_URL=https://raw.githubusercontent.com/google/fonts/3f24ccf123f3c50f72b96d3e15704fe629d2df5d/ofl/firasans
ADD --checksum=sha256:c29556a2719bf613ef3d5e070e40d903a8965d9c081beca1375dc1e6e0f93c23 \
    ${FONTS_URL}/FiraSans-Regular.ttf /opt/fonts/
ADD --checksum=sha256:a4d8e149ecdd4874a0726eb0af894488b3b31c423d6b0017c8f415ed1b795b45 \
    ${FONTS_URL}/FiraSans-Bold.ttf /opt/fonts/
ADD --checksum=sha256:a4204f9a8029c1c55daa5385ac95936f74abea3e232770f1fb2862a19d1dfa13 \
    ${FONTS_URL}/FiraSans-Italic.ttf /opt/fonts/
ADD --checksum=sha256:8f24842e9174beda18a556c2ae7d54f5dc444340c19a3a9ef77e23bca366adbd \
    ${FONTS_URL}/OFL.txt /opt/fonts/
RUN chmod a+r /opt/fonts/*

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
