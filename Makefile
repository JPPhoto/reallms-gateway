.PHONY: test coverage jscpd

test:
	python -m pytest

coverage:
	python -m pytest --cov=reallms_gateway --cov-report=term-missing

jscpd:
	npx --yes jscpd src tests
