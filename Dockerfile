# reallms-gateway runtime image.
#
# Build inputs are ONLY pyproject.toml + README.md + src/ - hatchling
# reads README.md for the package metadata, so the build fails without
# it. Tests, config and key files never enter the image (narrow COPYs
# below, plus .dockerignore as defense in depth). Dependencies resolve
# from the pyproject ranges at build time; there is no lockfile in
# this repo.
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml ./
COPY README.md ./
COPY src/ src/
RUN pip install --no-cache-dir .

# Non-root runtime user. Serve mode writes NOTHING (the SIGHUP reload
# only READS the config), so config mounts can stay read-only. uid 1000
# matches the usual first host user; mounted config/key files must be
# readable by this uid (or world-readable) - see docker-compose.yml.
RUN useradd --create-home --uid 1000 gateway
USER gateway

EXPOSE 8090

# Liveness = the gateway face answering GET /v1/models. 200 even when
# every backend is down - the GATEWAY is the thing health-checked (the
# body's presented-model list is policy-dependent, the status is not).
# Assumes NO-AUTH mode: with an upstream key configured the
# unauthenticated probe gets 401 and the container goes unhealthy -
# keyed deployments override the healthcheck in compose.
# Assumes the mounted config's port is 8090 (the port compose publishes;
# config.example.toml's default is 8083). If the config's port changes,
# update EXPOSE, the healthcheck URL, and the compose mapping together.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/v1/models', timeout=4)"

ENTRYPOINT ["reallms-gateway"]
CMD ["--config", "/etc/reallms-gateway/config.toml"]
