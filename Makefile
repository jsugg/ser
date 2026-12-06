.PHONY: help setup setup-runtime fmt lint type type-completeness test test-contract test-release-gate test-cov check ci train predict optin-all-restricted quality-gate-full prepush prepush-check prepush-hook import-lint lock-check workflow-lint ci-contracts clean

.DEFAULT_GOAL := help

FILE ?= $(if $(wildcard sample.wav),sample.wav,$(error sample.wav not found; run `make predict FILE=path/to.wav`))

help:
	@echo "Targets:"
	@echo "  setup    - platform-aware setup (full runtime + dev tools)"
	@echo "  setup-runtime - platform-aware setup (runtime deps only)"
	@echo "  fmt      - format code"
	@echo "  lint     - run linters"
	@echo "  type     - run type checks"
	@echo "  type-completeness - enforce pyright verifytypes public API completeness"
	@echo "  test     - run tests"
	@echo "  test-contract - run the utterance analysis contract suite with its timing"
	@echo "  test-release-gate - run the whole contract suite and every release check; anything short of all passing fails it (set RELEASE_RECORD=path/to/record.json)"
	@echo "  test-cov - run tests with branch coverage gating"
	@echo "  check    - lint + type + test"
	@echo "  prepush  - run local pre-push quality gates (autofix + verify)"
	@echo "  prepush-check - run canonical pre-push hook command (check-only)"
	@echo "  prepush-hook - run the git pre-push hook workflow (autofix + abort if files change)"
	@echo "  import-lint - run public API boundary import-lint lane"
	@echo "  lock-check - verify uv.lock is fresh without mutating it"
	@echo "  workflow-lint - run actionlint over GitHub Actions workflows"
	@echo "  ci-contracts - run CI/CD policy contract tests"
	@echo "  train    - train model"
	@echo "  predict  - run prediction (set FILE=sample.wav)"
	@echo "  optin-all-restricted - persist consent for all known restricted backends"
	@echo "  quality-gate-full - run full-dataset quality gate suite"
	@echo "  clean    - remove caches"

setup:
	./scripts/setup_compatible_env.sh

setup-runtime:
	SER_SETUP_INCLUDE_DEV=false ./scripts/setup_compatible_env.sh

fmt:
	uv run --frozen --extra dev pyupgrade --py312-plus --exit-zero-even-if-changed $$(rg --files ser tests perf scripts -g '*.py')
	uv run --frozen --extra dev ruff check --fix --ignore TID251 ser tests perf scripts
	uv run --frozen --extra dev isort ser tests perf scripts
	uv run --frozen --extra dev black ser tests perf scripts

lint:
	uv run --frozen --extra dev ruff check --ignore TID251 ser tests perf scripts
	bash ./scripts/run_import_lint.sh
	uv run --frozen --extra dev black --check ser tests perf scripts
	uv run --frozen --extra dev isort --check-only ser tests perf scripts

type:
	uv run --frozen --extra dev mypy ser tests perf scripts
	uv run --frozen --extra dev pyright --pythonversion 3.12 ser tests perf scripts

type-completeness:
	uv run --frozen --extra dev python scripts/check_type_completeness.py

test:
	uv run --frozen --extra dev pytest -q

test-contract:
	uv run --frozen --extra dev pytest -q -s -m contract --durations=5 tests/suites/contract

# The release target owns its pytest run: inherited PYTEST_*, PYTHON*, COVERAGE_*, GIT_*,
# UV_NO_SYNC, BASH_ENV and ENV variables are dropped, the options are fixed here, and it passes
# only if a separate process reads this run's result file and finds every release check and every
# test passed (tests/suites/contract/_release_gate.py). Make's -n, -t, -q and -i cannot pass it.
ifneq ($(filter test-release-gate,$(MAKECMDGOALS)),)
ifneq ($(findstring n,$(firstword -$(MAKEFLAGS)))$(findstring t,$(firstword -$(MAKEFLAGS)))$(findstring q,$(firstword -$(MAKEFLAGS)))$(findstring i,$(firstword -$(MAKEFLAGS))),)
$(error test-release-gate does not run under make -n, -t, -q or -i)
endif
endif
override RELEASE_GATE_ROOT := $(abspath .)
override RELEASE_GATE_ARTEFACTS := $(RELEASE_GATE_ROOT)/reports/release-gate
# The record's path reaches the recipe through the environment, untouched by make's word
# functions. One modifier per line: make 3.81 does not accept "override export" together.
override SER_RELEASE_RECORD := $(RELEASE_RECORD)
export SER_RELEASE_RECORD
test-release-gate: override SHELL := /bin/sh
test-release-gate: override .SHELLFLAGS := -c
test-release-gate:
	@root='$(RELEASE_GATE_ROOT)'; suite="$$root/tests/suites/contract"; \
	artefacts='$(RELEASE_GATE_ARTEFACTS)'; invocation_dir=$$(pwd); \
	clean=$$(env | sed -n \
		-e 's/^\(PYTEST_[A-Za-z0-9_]*\)=.*/-u \1/p' \
		-e 's/^\(PYTHON[A-Za-z0-9_]*\)=.*/-u \1/p' \
		-e 's/^\(COVERAGE_[A-Za-z0-9_]*\)=.*/-u \1/p' \
		-e 's/^\(GIT_[A-Za-z0-9_]*\)=.*/-u \1/p' \
		-e 's/^\(UV_NO_SYNC\)=.*/-u \1/p' \
		-e 's/^\(BASH_ENV\)=.*/-u \1/p' \
		-e 's/^\(ENV\)=.*/-u \1/p'); \
	cd "$$root" || exit 1; \
	env $$clean uv sync --frozen --extra dev --compile-bytecode || exit 1; \
	dir=$$(mktemp -d) || exit 1; result="$$dir/result.json"; rm -f "$$result"; \
	rm -rf "$$artefacts" && mkdir -p "$$artefacts" || exit 1; \
	nonce=$$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n'); \
	env $$clean SER_RELEASE_GATE_RESULT="$$result" SER_RELEASE_GATE_NONCE="$$nonce" \
		SER_RELEASE_RECORD="$$SER_RELEASE_RECORD" SER_RELEASE_RECORD_DIR="$$invocation_dir" \
		SER_RELEASE_ARTEFACTS="$$artefacts" \
		uv run --frozen --extra dev --compile-bytecode python -m pytest -c "$$root/pyproject.toml" \
		--rootdir="$$root" -p no:cacheprovider -p tests.suites.contract._release_gate \
		-q -s "$$suite"; \
	status=$$?; \
	env $$clean uv run --frozen --extra dev --compile-bytecode python "$$suite/_release_gate.py" \
		"$$result" "$$nonce" "$$status" "$$suite"; \
	verdict=$$?; rm -rf "$$dir"; echo "release gate: verdicts and logs in $$artefacts"; \
	exit $$verdict

# Measured workers may change to a read-only working directory.
test-cov: export COVERAGE_FILE := $(CURDIR)/.coverage
test-cov: export SER_COVERAGE_SOURCE := $(CURDIR)/ser
test-cov:
	uv run --frozen --extra dev coverage erase
	uv run --frozen --extra dev coverage run -m pytest -q
	uv run --frozen --extra dev coverage combine
	uv run --frozen --extra dev coverage report
	uv run --frozen --extra dev coverage xml
	uv run --frozen --extra dev coverage html

check: lint type test

prepush-check:
	uv run --frozen --extra dev pre-commit run --all-files --hook-stage pre-push

prepush: fmt prepush-check

prepush-hook:
	bash ./scripts/run_prepush_gate.sh

import-lint:
	bash ./scripts/run_import_lint.sh

lock-check:
	uv lock --check

workflow-lint:
	uvx --from actionlint-py==1.7.12.24 actionlint

ci-contracts:
	uv run --frozen --extra dev pytest -q \
		tests/suites/integration/architecture/test_ci_workflow_contracts.py \
		tests/suites/integration/architecture/test_ci_change_classifier.py

train:
	uv run ser --train

predict:
	uv run ser --file $(FILE)

optin-all-restricted:
	uv run ser --accept-all-restricted-backends

quality-gate-full:
	./scripts/run_full_dataset_quality_gate.sh

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache .mypy_cache .ruff_cache dist build .pkg-smoke htmlcov reports release-evidence
	find . -maxdepth 1 -type f \( -name ".coverage" -o -name ".coverage.*" -o -name "coverage.xml" \) -delete
