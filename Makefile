.PHONY: format lint check hooks

format:
	uvx black .

lint:
	uvx ruff check --fix .

check:
	uvx ruff check .
	uvx black --check .

hooks:
	uvx pre-commit install
