.PHONY: test lint typecheck

test: lint typecheck

lint:
	flake8 src/ main.py

typecheck:
	mypy src/ main.py
