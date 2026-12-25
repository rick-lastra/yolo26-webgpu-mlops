.PHONY: install format lint test clean

install:
	python -m pip install --upgrade pip
	pip install -e ".[dev]"

format:
	ruff check --fix src tests
	ruff format src tests

lint:
	ruff check src tests
	ruff format --check src tests

test:
	pytest -v

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache