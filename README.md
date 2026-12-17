# RAG scaffold

Plantilla per consultar documents amb FastAPI, pgvector, Ollama i Open WebUI.
El corpus d’exemple conté resums en català sobre **Magic: The Gathering**,
amb enllaços a les regles i als formats de Wizards of the Coast. S’indexen
els resums locals, no les pàgines enllaçades.

## Execució

```bash
make install
make test
make compose-up
make ollama-pull
make reindex
```

Obre `http://localhost:8089` i tria `rag-customer-ca`, o consulta l’API:

```bash
curl -X POST http://localhost:8011/rag/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"Quantes cartes té una baralla de Commander?","locale":"ca"}'
```

La resposta inclou `answer`, `sources` i `conversation_id`. Torna a enviar
l’identificador per conservar el tema de l’última resposta durant 24 hores.
També hi ha `/v1/models` i `/v1/chat/completions` amb streaming.

## Canviar de temàtica

1. Substitueix `data/help/magic.ca.json` per articles amb `title`, `body`
   i, opcionalment, `route` (font), `section` i `locale`. També pots afegir
   documents PDF o TXT a `data/corpus/`.
2. Executa `make reindex` per substituir l’índex amb les fonts noves.

El codi no necessita cap API temàtica. Sense clau de model, les proves
fan servir vectors locals i retornen l’extracte més rellevant.

El projecte Compose `rag-scaffold` té volums propis per a PostgreSQL
(`5434`), Ollama (`11435`) i Open WebUI. Els ports són de desenvolupament
local. Consulta `.env.example` per ajustar la configuració.
