.PHONY: test lint typecheck unittest

PYTHON ?= .venv/bin/python

test: lint typecheck unittest

lint:
	ruff check main.py src && ruff format main.py src
	flake8 src/ main.py

typecheck:
	mypy src/ main.py

unittest:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py"
