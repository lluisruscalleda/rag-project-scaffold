def test_follow_up_uses_only_its_own_topic(client):
    client.post("/documents/reindex")
    first = client.post("/rag/ask", json={"question": "Commander"})
    conversation_id = first.headers["X-Conversation-Id"]
    assert first.json()["conversation_id"] == conversation_id

    follow_up = client.post(
        "/rag/ask",
        headers={"X-Conversation-Id": conversation_id},
        json={"question": "I quantes?"},
    )
    assert "100 cartes" in follow_up.json()["answer"]
    other = client.post("/rag/ask", json={"question": "I quantes?"})
    assert other.json()["escalate"] is True
    assert other.json()["conversation_id"] != conversation_id


def test_invalid_conversation_id(client):
    response = client.post(
        "/rag/ask", headers={"X-Conversation-Id": "invalid"}, json={"question": "Hola"},
    )
    assert response.status_code == 422
