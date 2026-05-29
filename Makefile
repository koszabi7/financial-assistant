.PHONY: fetch test

fetch:
	python -m market_digest.fetch

test:
	python -m pytest -q
