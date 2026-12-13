.PHONY: install test test-integration lint fmt up down migrate seed eval eval-check run

install:
	python -m pip install -e ".[dev]"

test:
	pytest -q -m "not integration"

test-integration:
	pytest -q -m integration

lint:
	ruff check .
	ruff format --check .

fmt:
	ruff format .

up:
	docker compose up -d

down:
	docker compose down -v

migrate:
	alembic upgrade head

seed:
	python -m hybrid_search.seed --corpus data/corpus.jsonl --replace

eval:
	python -m hybrid_search.evaluate --golden data/golden.jsonl --k 10 --out reports/eval.md

eval-check:
	python -m hybrid_search.evaluate --golden data/golden.jsonl --k 10 --out reports/eval.md \
		--min-hybrid-recall 0.80 --min-hybrid-mrr 0.50

run:
	uvicorn hybrid_search.api:app --reload --port 8000
