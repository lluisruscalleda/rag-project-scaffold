from app.ingestion import load_path
from app.ingestion.chunker import chunk_text
from app.rag.prompt_builder import build_messages
from app.vectorstore import RetrievedChunk


def test_example_corpus_and_citations(client):
    response = client.post("/documents/reindex")
    assert response.status_code == 200
    assert response.json()["documents"] >= 5
    result = client.post("/rag/ask", json={"question": "Quantes cartes té una baralla de Commander?"})
    assert result.status_code == 200
    body = result.json()
    assert "100 cartes" in body["answer"]
    assert body["sources"][0]["route"] == "https://magic.wizards.com/en/formats/commander"
    assert body["escalate"] is False


def test_chat_includes_sources(client):
    client.post("/documents/reindex")
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Com funciona la pila i la prioritat?"}],
    })
    content = response.json()["choices"][0]["message"]["content"]
    assert "instantani" in content
    assert "https://magic.wizards.com/en/rules" in content


def test_empty_index(client):
    body = client.post("/rag/ask", json={"question": "Què és la pila?"}).json()
    assert body["escalate"] is True
    assert body["sources"] == []


def test_different_topic_via_upload(client):
    result = client.post("/documents/upload", files={
        "file": ("astronomia.ca.txt", "Saturn té anells de gel.", "text/plain"),
    })
    assert result.json()["chunks"] == 1
    body = client.post("/rag/ask", json={"question": "Saturn"}).json()
    assert "anells" in body["answer"]
    assert body["sources"][0]["doc_type"] == "text"


def test_localized_articles(tmp_path):
    path = tmp_path / "articles.json"
    path.write_text('{"es": [{"title": "Océanos", "body": "Agua salada"}]}')
    doc, = load_path(path)
    assert doc["locale"] == "es"
    assert "Agua salada" in doc["chunks"][0]["content"]


def test_chunk_order_and_overlap():
    chunks = chunk_text("abcdefghijk", chunk_size=6, chunk_overlap=2)
    assert [(c["chunk_index"], c["content"]) for c in chunks] == [
        (0, "abcdef"), (1, "efghij"), (2, "ijk"),
    ]


def test_prompt_uses_only_provided_material():
    chunk = RetrievedChunk(id="1", title="Saturn", content="Anells de gel", score=1)
    system, user = build_messages("Què té?", "ca", "customer", [chunk], "Planetes")
    assert "language ca" in system["content"]
    assert "[1] Saturn\nAnells de gel" in user["content"]
    assert "Planetes" in user["content"]
