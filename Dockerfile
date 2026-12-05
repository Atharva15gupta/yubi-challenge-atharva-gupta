# syntax=docker/dockerfile:1
# Reproducible build: base image pinned by digest, every wheel pinned by sha256.
FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1
WORKDIR /app

# ----------------------------------------------------------------------------- verify
# Full toolchain (pytest, hypothesis, QuantLib, ruff, mypy). The image cannot be
# built unless lint, formatting, type checks and the whole test suite pass.
FROM base AS test
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock
COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data
RUN ruff check . \
 && ruff format --check . \
 && mypy \
 && python -m pytest -p no:cacheprovider \
 && touch /tmp/verified

# ---------------------------------------------------------------------------- runtime
# Production image: numpy only - no test or dev tooling.
FROM base AS runtime
COPY requirements-runtime.lock .
RUN pip install --require-hashes --no-deps -r requirements-runtime.lock
# Depending on an artefact of the test stage forces BuildKit to run it.
COPY --from=test /tmp/verified /tmp/verified
COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src
COPY data ./data

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown -R engine /app/out
USER engine

# Default: price the shipped sample, run an out-of-sample stress universe, benchmark.
CMD ["python", "-m", "bondengine", "pipeline"]
