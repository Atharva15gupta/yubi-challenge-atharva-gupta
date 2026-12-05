IMAGE ?= yubi-bond-engine:1.0.0
PY    ?= python

.PHONY: run build test export local-install local-test local-lint local-run bench clean

## One command: build (lint + types + full test suite are a build gate) + run end-to-end.
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Build only the verification stage and re-run the suite verbosely.
test:
	docker build --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test python -m pytest -p no:cacheprovider -v

## Same as `run`, but writes results/benchmark to ./out on the host.
export: build
	mkdir -p out
	docker run --rm --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/out:/app/out" $(IMAGE)

# ---------------------------------------------------------------- without Docker
local-install:
	$(PY) -m pip install --require-hashes --no-deps -r requirements.lock
	$(PY) -m pip install --no-deps -e .

local-test:
	$(PY) -m pytest -p no:cacheprovider

local-lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .
	$(PY) -m mypy

local-run:
	$(PY) -m bondengine pipeline

bench:
	$(PY) -m bondengine bench

clean:
	rm -rf out .pytest_cache .hypothesis
