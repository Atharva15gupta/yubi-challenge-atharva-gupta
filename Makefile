IMAGE ?= yubi-bond-engine:1.0.0
PY    ?= python

.PHONY: run build test export local-install local-test local-run bench clean

## One command: build (runs the full test suite as a build gate) + run end-to-end.
run: build
	docker run --rm $(IMAGE)

build:
	docker build -t $(IMAGE) .

## Run tests inside the image (they already ran at build time; this re-runs them verbosely).
test: build
	docker run --rm $(IMAGE) python -m pytest -p no:cacheprovider -v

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

local-run:
	$(PY) -m bondengine pipeline

bench:
	$(PY) -m bondengine bench

clean:
	rm -rf out .pytest_cache .hypothesis
