# RAG Refusonline (híbrid)

Assistent grounded en **PDFs + help.json** amb dades en viu (disponibilitat / products) i reconciliació de preus (PDF = font de veritat).

## Stack

- FastAPI (`POST /rag/ask`, `POST /v1/chat/completions`, `/documents/*`, `/health`) — host port **8010** by default
- **Open WebUI** in Compose (host **8088** by default) — chat UI wired to the RAG API, not raw Ollama
- Postgres + **pgvector** (host **5433**)
- **Ollama** in Compose — chat (`llama3.2`) + embeddings (`nomic-embed-text`, **768** dims)
- Client HTTP a `REFUSONLINE_API_BASE_URL` (`/sites/{slug}/products`, availability)

## Installation

1. For a new checkout without `.env`, copy the template. Keep credentials in `.env.local` only:

```bash
test -f .env || cp .env.example .env
```

2. Install Python deps and run tests:

```bash
make install && make test
```

3. Start the stack, pull models, and index the corpus:

```bash
# full stack: Postgres + Ollama + API
make compose-up
make ollama-pull          # first time: download embedding + chat models
make compose-reset-db     # if you previously indexed with 1536-d vectors
make reindex
curl http://localhost:8010/health
# UI: http://localhost:8088 — pick model rag-customer-ca or rag-crm-ca
```

Place tariff/terms/privacy PDFs under `data/corpus/`, keep help locales in `data/help/`, then `make reindex`.

### Refusonline live API

See [FRD: catàleg i disponibilitat de Refusonline](docs/FRD-refusonline.md) for the API contract, examples and acceptance criteria.

- Optional: without a key the RAG only uses documents. The dedicated RAG key enables **GET only** for published sites on active channels.
- `.env`: API origin on the host (`http://127.0.0.1:18061`) and from Compose (`http://host.docker.internal:18061`). This is the local Refusonline database, not production.
- `.env.local`: `REFUSONLINE_API_KEY` (private, ignored by Git). The API stores only `RAG_READ_KEY_SHA256`. Never put the key in a prompt or corpus. Compose ≥ 2.24 reads this file for `api` only.
- After updating an existing stack: `docker compose -f docker/docker-compose.yml up -d --build --no-deps api`, then `make reindex` to separate tariff tables by refuge and remove sample prices. Reindex replaces the document index; keep source documents in `data/`.

Open WebUI example: `Preu MP adult normal i places per 2 persones a Ventosa, Carros de Foc, del 2026-07-01 al 2026-07-03?` Dates in this example are for testing the 2026 corpus. Use current dates for actual stays.

## Open WebUI (front del RAG)

Compose starts **open-webui** with `OPENAI_API_BASE_URL=http://api:8000/v1`. In the UI, choose a model such as **`rag-customer-ca`** or **`rag-crm-es`** (full list: `GET /v1/models`). Each message runs the same pipeline as `POST /rag/ask` (Ollama is used only inside the API).

Optional **system** message with JSON context (dates, refuge, guests):

```json
{"agency":"refusonline","refuge_slug":"gerdar","from":"2026-07-01","to":"2026-07-03","guests":2}
```

Responses append **Fonts** and price warnings when applicable. **Streaming** (`stream=true`, default in Open WebUI) is supported via SSE.

### Conversation memory

After updating this checkout, run `docker compose -f docker/docker-compose.yml up -d --build --no-deps api open-webui`. API startup creates `conversation_sessions` in the existing RAG PostgreSQL database. No reindex or volume reset is needed.

`POST /rag/ask` returns a UUID in `conversation_id` and `X-Conversation-Id`. Send that UUID in the next request body or header. Omit it to start a new conversation. `/v1/chat/completions` also accepts Open WebUI's chat ID header or `metadata.chat_id`; the response header works for streaming too. Clients without stable IDs should send the user message history.

Try these turns in one chat:

1. `Preu MP adult normal i disponibilitat a Amitges, Carros de Foc, del 2027-07-01 al 2027-07-03 per 2 persones?`
2. `Canvia'm a pensió completa.`
3. `Afegeix dos nens de 8 anys.`
4. `Busca'm alternatives pel cap de setmana següent.`

See [session behaviour, privacy and date rules](docs/FRD-refusonline.md#fr-05-memòria-de-conversa).

## `POST /rag/ask`

```json
{
  "question": "Preu mitja pensió Gerdar",
  "locale": "ca",
  "channel": "customer",
  "context": {
    "refuge_slug": "gerdar",
    "agency": "refusonline",
    "from": "2026-07-01",
    "to": "2026-07-03",
    "guests": 2
  }
}
```

Response includes `answer`, `intent`, `sources[]`, optional `live`, and `price_check` (`match|mismatch|uncertain|api_unavailable|doc_only`).

- **customer**: to curt, cites `/ajuda/...`, sense dades internes
- **crm**: excerpts + checklist operacional; `price_check.detail` quan cal

## Environment

Template: [`.env.example`](.env.example). `.env` is already tracked in this checkout; use `.env.local` for the private key. Important keys:

| Variable | Role |
|----------|------|
| `DATABASE_URL` | Postgres URL (host **5433** → container 5432) |
| `APP_PORT` | Host port for the API (default **8010**) |
| `USE_IN_MEMORY_VECTORSTORE` | `true` for tests / no Docker |
| `LLM_API_KEY` | Any non-empty value for Ollama (e.g. `ollama`); empty → offline fallback |
| `LLM_BASE_URL` | Compose: `http://ollama:11434/v1`; host tools: `http://localhost:11434/v1` |
| `LLM_MODEL` | Chat model (`llama3.2`) |
| `EMBEDDING_MODEL` / `EMBEDDING_DIMENSIONS` | `nomic-embed-text` / **768** (must match pgvector column) |
| `REFUSONLINE_API_BASE_URL` | Live catalog / availability base URL |
| `REFUSONLINE_DOCKER_API_BASE_URL` | API origin as seen by the RAG container |
| `REFUSONLINE_API_KEY` | Dedicated read key in `.env.local` (empty = no live calls) |
| `HELP_JSON_DIR` / `CORPUS_DIR` | Ingestion paths |
| `OPEN_WEBUI_PORT` | Host port for Open WebUI (default **8088**; set in `.env` if busy) |
| `WEBUI_AUTH` | Open WebUI login (`false` for local dev) |

Changing `EMBEDDING_DIMENSIONS` after a previous index: `make compose-reset-db`, then `make ollama-pull` + `make reindex`.

## Truth rules

| Data | Authority |
|------|-----------|
| Concrete prices | Tariff **PDF**; API products only validates |
| Places | **API** availability |
| Policies / how-to | Indexed corpus (terms + help) |

On PDF↔API mismatch or ambiguous mapping, responses include an explicit warning and still prefer the document price.
