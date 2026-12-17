# FRD — Preus i places de Refusonline al RAG

## Objectiu i límits

El client o l'agent CRM pot consultar productes d'un refugi i places d'un refugi o una ruta. El RAG no crea, modifica ni cancel·la reserves. La disponibilitat és una fotografia del moment de la consulta, no un bloqueig de places. Una ruta és un canal comercial: consultar-la sencera **no** calcula un itinerari nit a nit.

El servidor selecciona el codi de reserva a partir de la relació central–ruta activa. No s'envien codis de reserva, dades de clients ni claus d'altres aplicacions. Les altes de noves rutes actives amb refugis públics no exigeixen una clau nova.

## FR-01. Configuració i descoberta

La clau de servei viatja a la capçalera `REFUSONLINE-API-KEY`, mai a la URL, a Open WebUI ni a Ollama. El client HTTP està a `app/tools/refusonline_api.py`. No indexis aquest document ni respostes HTTP com a tarifes.

- Instal·lació local actual: `.env` del RAG defineix els orígens de l'API per al host i Compose; `.env.local` conté la clau. L'API PHP té només el resum hexadecimal SHA-256 a `RAG_READ_KEY_SHA256` al seu `.env`. La clau no és un usuari de reserves.
- Només en una **instal·lació nova**, amb els dos projectes locals i l'API actualitzada: `.venv/bin/python scripts/provision_refusonline.py /ruta/api-refusonline`. No sobreescriu una clau existent. Per revocar-la, deixa buit el resum al servidor. Per renovar-la, retira també la clau antiga del fitxer privat abans de generar-ne una de nova. No copiïs la clau de desenvolupament a producció.
- Per un altre entorn cal desplegar el suport de lectura a l'API, configurar un secret independent, definir ambdues URL amb HTTPS i recrear el servei `api` del RAG. Sense clau, no s'envien consultes HTTP.

`GET /sites/channels` torna una fila per combinació publicada: `central_id`, `central`, `route_id`, `agency`, `refuge_slug`. Consulta'l abans de preparar un FRD per a una nova ruta. Des de l'arrel del RAG:

```bash
.venv/bin/python - <<'PY'
from app.tools.refusonline_api import RefusonlineClient
client = RefusonlineClient()
try:
    for row in client.get_channels()["items"]:
        print(row["central_id"], row["route_id"], row["agency"], row["refuge_slug"])
finally:
    client.close()
PY
```

Exemples locals: `refusonline` (central 1, ruta 1), `carrosdefoc` (3, 2), `passaran` (5, 4). No són una llista fixa. Entrepyr no està activa a la còpia local: la central 6 apunta a la ruta 6, però la fitxa existent és la 7. No substitueixis una ruta inactiva per Refusonline.

## FR-02. Entrada del xat

`POST /rag/ask` admet `channel` (`customer` o `crm`: to de resposta), `locale` (`ca`, `es`, `en`, `fr`) i `context.agency` (canal comercial). Open WebUI admet el mateix objecte `context` com a missatge de sistema JSON, sense embolcall. En text lliure usa noms de refugi, canal, dues dates ISO i, per exemple, «2 persones». Per a casos ambigus usa context explícit.

```bash
curl -sS http://localhost:8010/rag/ask -H 'Content-Type: application/json' -d '{
  "question": "Preu MP adult normal i disponibilitat?",
  "locale": "ca", "channel": "crm",
  "context": {"agency":"carrosdefoc","refuge_slug":"ventosa",
              "from":"2026-07-01","to":"2026-07-03","guests":2}
}'
```

Prova històrica per contrastar el PDF de 2026. Per consultar places actuals canvia les dates. Alternativa per a tota una ruta: `{"question":"Hi ha places?","context":{"central_id":5,"route_id":4,"from":"2027-07-01","to":"2027-07-02","guests":3}}`.

Tria `agency` o bé `central_id` i `route_id`. Si n'envies més d'un han de correspondre a la mateixa parella. Sense canal s'utilitza `refusonline`. No escullis el primer refugi si la pregunta en menciona diversos. Per comparar etapes fes una consulta amb les dates i el refugi de cada etapa.

## FR-03. Preus

`GET /sites/{refuge_slug}/products?agency=carrosdefoc&from=2026-07-01&to=2026-07-03&lang=ca`. Sense data el client consulta avui. L'API calcula la **primera nit**, no el total de l'estada. Per validar una altra nit cal una altra consulta.

1. La resposta agrupa `col·lectiu → franja d'edat → productes[]`. Llegeix `price` en euros per persona; `deposit` és la bestreta. `product_catalog_id` identifica una tarifa, no el servei.
2. Serveis habituals: `79` pernoctar, `75` dormir i esmorzar, `80` mitja pensió (MP), `81` pensió completa (MP + pícnic). Pícnic sol no equival a pensió completa. Compara `membershipName` i `ageRangeName`; les franges canvien segons el refugi.
3. Contrasta únicament el PDF del canal, refugi, any i perfil aplicables. Si hi ha més d'una tarifa possible demana edats, col·lectiu i règim. No triïs la primera columna ni extrapolïs descomptes, suplements o totals.
4. `price_check`: `match` indica concordança, `mismatch` indica discrepància i preval el PDF; `uncertain` exigeix aclariment; `doc_only` i `api_unavailable` no són confirmacions en viu. Si només hi ha preu d'API, és una dada de contrast, no un preu oficial confirmat. No hi ha PDF específic de Pass'Aran al corpus inicial.

## FR-04. Disponibilitat

`GET /sites/{refuge_slug}/availability` per refugi o `GET /sites/availability` per tots els refugis públics de la ruta. Mateixos paràmetres de canal i dates, més `guests` positiu (el client assumeix 1 si falta). De 1 a 31 nits: entrada inclosa, sortida exclosa. Amb la clau RAG els dos endpoints utilitzen el mateix interval.

- La resposta és una llista de refugis amb `site.slug` i `dates[]`. Comprova que hi hagi totes les nits. No comptis elements de la llista com a places.
- Només per `open`, actiu i sense restricció: llits lliures = `total - current`. Per confirmar tot el període cal que cada nit cobreixi el grup. No sumis places de dies diferents.
- `full` indica places insuficients per al grup, no necessàriament zero llits. `closed`: tancat; `restricted`: restricció; `contact`: contactar amb el refugi; `not_guarded`: no guardat; `middle`: parcial. No afirmis que es pot reservar en aquests casos.
- Si falten dates, demana-les. Si falla l'API o falta una nit, digues que no pots confirmar les places. No utilitzis un PDF ni dades de l'any anterior per deduir disponibilitat.

## FR-05. Memòria de conversa

`POST /rag/ask` retorna `conversation_id` (UUID). Per continuar, envia, per exemple, `{"conversation_id":"<UUID retornat>","question":"Canvia'm a pensió completa"}`. Per començar de zero, omet l'identificador i no reenviïs l'historial anterior. El camp `context` de resposta permet comprovar les dates, el refugi i el grup: `guests` és el total de persones, inclosos els infants de `children_ages`.

Open WebUI pot enviar l'identificador de xat i d'usuari a través de les capçaleres `X-OpenWebUI-Chat-Id` i `X-OpenWebUI-User-Id`. Compose habilita el reenviament d'informació d'usuari als proveïdors configurats: fes servir només serveis de confiança. Si no arriba un UUID estable, el RAG pot reconstruir l'estada a partir dels torns d'usuari de l'historial. No interpreta les respostes de l'assistent com a instruccions. El canal CRM i el de client mantenen estats separats.

La taula `conversation_sessions` del PostgreSQL del RAG desa una clau derivada de la conversa, el canal i l'identificador d'usuari disponible, l'estada estructurada, una empremta de l'historial quan correspon, la revisió i la caducitat. No desa missatges literals, claus API, preus ni places. La sessió caduca després de 24 hores d'inactivitat i les entrades caducades s'eliminen en la següent escriptura. L'historial propi d'Open WebUI és independent. Amb `USE_IN_MEMORY_VECTORSTORE=true`, la memòria és local al procés. L'UUID no substitueix l'autenticació: no exposis el servei local directament a Internet.

- Ollama interpreta el canvi en JSON restringit. Python valida els camps i aplica les regles explícites si el model falla. Si falten edats, repeteix el canvi amb quantitat i edats concretes.
- «Afegeix dos nens de 8 anys» incrementa en dos les places de cada nit. Només es presenta una tarifa infantil si el catàleg identifica inequívocament la franja, el producte i el col·lectiu. No es calcula un total a partir d'una sola nit.
- «Cap de setmana següent» vol dir entrada el primer divendres a partir de la sortida actual i sortida el diumenge. Del 01–03/07/2027 es passa al 09–11/07/2027. La cerca d'alternatives exclou el refugi anterior i només mostra altres refugis de la mateixa ruta amb prou llits confirmats **totes** les nits. No verifica el règim de cada alternativa fins que se selecciona un refugi.
- Una nova consulta torna a demanar les dades comercials a l'API. Dos torns simultanis que intenten canviar la mateixa revisió retornen un conflicte `409` per al segon; cal repetir-lo.

## Criteris d'acceptació per a nous FRD

- El directori i la consulta de ruta retornen els mateixos refugis públics. Una parella de central i ruta incoherent dona `400`; un refugi fora de la ruta, `404`.
- La consulta històrica de Ventosa de l'exemple diferencia adult normal (72 €) i soci CEC (59 €) de la tarifa infantil i del dipòsit. Són dades de prova de 2026, no constants d'aplicació.
- Dues nits, una oberta i una restringida, no confirmen l'estada. Una nit absent tampoc. Sense clau no hi ha crides HTTP.
- Després de canviar els PDF o la segmentació, `make reindex` substitueix l'índex des de `data/`. Per comprovar el contracte sense xarxa: `.venv/bin/python -m pytest -q tests/test_refusonline.py`.
