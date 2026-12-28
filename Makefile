.PHONY: test lint format type jscpd coverage

test:
	.venv/bin/python -m pytest -q

lint:
	.venv/bin/ruff check .

format:
	.venv/bin/ruff format --check .

type:
	.venv/bin/mypy

jscpd:
	jscpd src tests --min-tokens 50

coverage:
	.venv/bin/python -m pytest --cov=src/reallms_gateway --cov-report=term-missing
