"""Tests de la couche API avec TestClient : sans serveur, sans clé, sans vrai index."""

from datetime import date

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from puls_events_rag.api import app
from puls_events_rag.documents import decouper
from puls_events_rag.index import construire_index
from puls_events_rag.rag import AssistantRAG

AUJOURD_HUI = date(2026, 11, 20)


@pytest.fixture
def client(evenement):
    """L'API branchée sur un vrai AssistantRAG, mais avec de faux modèles et un index de deux événements."""
    evenements = [evenement("jazz"), evenement("expo", titre="Exposition de peinture")]
    index = construire_index(decouper(evenements), DeterministicFakeEmbedding(size=64), afficher=lambda _: None)
    llm = FakeListChatModel(responses=["Je vous conseille ce concert [1]."])
    app.state.assistant = AssistantRAG(index, llm, AUJOURD_HUI, k=2)
    return TestClient(app)  # sans « with » : le lifespan (qui chargerait le vrai index) ne s'exécute pas


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"statut": "ok", "vecteurs": 2}


def test_ask_renvoie_seulement_question_reponse_sources(client):
    r = client.post("/ask", json={"question": "  un concert de jazz  "})
    assert r.status_code == 200
    corps = r.json()
    assert set(corps) == {"question", "reponse", "sources"}  # ni contextes, ni distances, ni jetons
    assert corps["question"] == "un concert de jazz"  # espaces retirés par Pydantic
    assert [s["numero"] for s in corps["sources"]] == [1]
    assert "distance" not in corps["sources"][0]


@pytest.mark.parametrize("corps", [{"question": ""}, {"question": "   "}, {}, {"question": "a" * 501}])
def test_ask_refuse_une_requete_mal_formee(client, corps):
    assert client.post("/ask", json=corps).status_code == 422


def test_ask_repond_503_quand_le_fournisseur_tombe(client, monkeypatch):
    def panne(question):
        raise openai.APIConnectionError(request=httpx.Request("POST", "https://openrouter.ai/api/v1"))

    monkeypatch.setattr(app.state.assistant, "repondre", panne)
    r = client.post("/ask", json={"question": "un concert"})
    assert r.status_code == 503
    assert "indisponible" in r.json()["detail"]