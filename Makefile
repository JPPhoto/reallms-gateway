.PHONY: test coverage lint format-check typecheck jscpd check

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=reallms_gateway --cov-report=term-missing

lint:
	ruff check .

format-check:
	ruff format --check .

typecheck:
	mypy

jscpd:
	npx --yes jscpd@5.4.3 src tests --min-tokens 50 --exit-code

check: test lint format-check typecheck jscpd
