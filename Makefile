.PHONY: test coverage jscpd

test:
	python -m pytest -q

coverage:
	python -m pytest --cov=reallms_gateway --cov-report=term-missing

jscpd:
	npx --yes jscpd@5.4.3 src tests --min-tokens 50 --exit-code
