.PHONY: install test run compose-up compose-down compose-reset-db ollama-pull reindex

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest
COMPOSE ?= docker compose -f docker/docker-compose.yml
APP_PORT ?= 8011

install:
	python3 -m venv .venv
	$(PIP) install -r requirements.txt

test:
	USE_IN_MEMORY_VECTORSTORE=true LLM_API_KEY= $(PYTEST) -q

run:
	USE_IN_MEMORY_VECTORSTORE=true $(PYTHON) -m uvicorn app.main:app --host 0.0.0.0 --port $(APP_PORT) --reload

compose-up:
	$(COMPOSE) up --build -d

compose-down:
	$(COMPOSE) down

# Wipe pgvector data (needed after changing EMBEDDING_DIMENSIONS, e.g. 1536 → 768)
compose-reset-db:
	$(COMPOSE) down
	docker volume rm rag-scaffold_rag_pgdata
	$(COMPOSE) up --build -d

ollama-pull:
	$(COMPOSE) exec ollama ollama pull nomic-embed-text
	$(COMPOSE) exec ollama ollama pull llama3.2

reindex:
	curl -s -X POST http://localhost:$(APP_PORT)/documents/reindex | $(PYTHON) -m json.tool
