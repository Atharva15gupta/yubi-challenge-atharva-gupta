# syntax=docker/dockerfile:1
# Reproducible image: base pinned by digest, every wheel pinned by sha256.
FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

# Dependencies first (layer cache): --require-hashes fails the build on any drift.
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock

COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# Invariant gate: the image cannot be built unless the full suite passes
# (unit, property-based invariants, QuantLib parity, batch/scalar parity, engine).
RUN python -m pytest -p no:cacheprovider

RUN useradd --create-home --uid 10001 engine && mkdir -p /app/out && chown -R engine /app/out
USER engine

# Default: price the shipped sample, run an out-of-sample stress universe, benchmark.
CMD ["python", "-m", "bondengine", "pipeline"]
