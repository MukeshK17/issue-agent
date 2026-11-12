.PHONY: help lint test validate clean fmt

PYTHON ?= python3
RUFF ?= ruff
PYTEST ?= pytest

help:
	@echo "Available commands:"
	@echo "  make lint      Run ruff linting checks"
	@echo "  make fmt       Format and fix auto-fixable ruff issues"
	@echo "  make test      Run offline pytest unit test suite"
	@echo "  make validate  Validate frozen benchmark task splits"
	@echo "  make clean     Remove cache and temporary build files"

lint:
	$(RUFF) check .

fmt:
	$(RUFF) check --fix .

test:
	$(PYTEST)

validate:
	$(PYTHON) dataset/validate_tasks.py

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ */__pycache__ tests/__pycache__ dataset/__pycache__
