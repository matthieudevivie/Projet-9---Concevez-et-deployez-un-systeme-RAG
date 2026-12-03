"""Tests de la couche API avec TestClient : sans serveur, sans clé, sans vrai index."""

from datetime import date

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from puls_events_rag import api
from puls_events_rag.api import app
from puls_events_rag.documents import decouper
from puls_events_rag.index import construire_index
from puls_events_rag.rag import AssistantRAG

AUJOURD_HUI = date(2026, 11, 20)
INFOS = {"construit_le": "2026-11-23T11:17:35", "date_ref_collecte": "2026-11-20",
         "modele": "faux-embeddings", "evenements": 2, "chunks": 2}


@pytest.fixture
def client(evenement):
    """L'API branchée sur un vrai AssistantRAG, mais avec de faux modèles et un index de deux événements."""
    evenements = [evenement("jazz"), evenement("expo", titre="Exposition de peinture")]
    index = construire_index(decouper(evenements), DeterministicFakeEmbedding(size=64), afficher=lambda _: None)
    llm = FakeListChatModel(responses=["Je vous conseille ce concert [1]."])
    app.state.assistant = AssistantRAG(index, llm, AUJOURD_HUI, k=2)
    app.state.infos = INFOS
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
    assert corps["sources"][0]["debut"] == "2026-11-22T19:30:00Z"  # date ISO, exploitable par le site
    assert corps["sources"][0]["fin"] == "2026-11-22T22:00:00Z"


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


def test_metadata(client):
    r = client.get("/metadata")
    assert r.status_code == 200
    corps = r.json()
    assert corps["evenements"] == 2 and corps["date_collecte"] == "2026-11-20"
    assert corps["modele_llm"] == "FakeListChatModel" and corps["date_reference"] == "2026-11-20"


# --- /rebuild : la route (jeton, verrou), avec une fausse tâche de fond ---

@pytest.fixture
def taches_lancees(monkeypatch):
    """Remplace la vraie reconstruction (6 min, payante) par une fausse qui note ses appels et libère le verrou."""
    appels = []

    def fausse_reconstruction(collecter):
        appels.append(collecter)
        api.verrou_reconstruction.release()

    monkeypatch.setattr(api, "reconstruire", fausse_reconstruction)
    monkeypatch.setenv("REBUILD_TOKEN", "jeton-de-test")
    return appels


JETON = {"Authorization": "Bearer jeton-de-test"}


def test_rebuild_sans_jeton_ou_faux_jeton(client, taches_lancees):
    assert client.post("/rebuild").status_code == 401
    assert client.post("/rebuild", headers={"Authorization": "Bearer faux"}).status_code == 401
    assert taches_lancees == []  # rien n'a été lancé


def test_rebuild_desactive_sans_jeton_configure(client, taches_lancees, monkeypatch):
    monkeypatch.delenv("REBUILD_TOKEN")
    assert client.post("/rebuild", headers=JETON).status_code == 503


def test_rebuild_lance_la_tache(client, taches_lancees):
    assert client.post("/rebuild", headers=JETON).status_code == 202
    assert client.post("/rebuild?collecter=true", headers=JETON).status_code == 202
    assert taches_lancees == [False, True]


def test_rebuild_refuse_une_seconde_reconstruction(client, taches_lancees):
    api.verrou_reconstruction.acquire()  # une reconstruction est « en cours »
    try:
        assert client.post("/rebuild", headers=JETON).status_code == 409
    finally:
        api.verrou_reconstruction.release()
    assert taches_lancees == []


# --- reconstruire : la tâche elle-même, avec un faux pipeline ---

def test_reconstruire_remplace_l_assistant_a_chaud(client, monkeypatch):
    nouvelles_infos = INFOS | {"evenements": 3}
    monkeypatch.setattr(api.pipeline, "charger_evenements", list)
    monkeypatch.setattr(api.pipeline, "indexer", lambda evenements, afficher: nouvelles_infos)
    monkeypatch.setattr(api, "creer_assistant", lambda: "nouvel assistant")
    api.verrou_reconstruction.acquire()  # comme le fait la route avant de lancer la tâche
    api.reconstruire(collecter=False)
    assert app.state.assistant == "nouvel assistant" and app.state.infos == nouvelles_infos
    assert not api.verrou_reconstruction.locked()  # verrou libéré


def test_reconstruire_garde_l_ancien_assistant_en_cas_d_echec(client, monkeypatch):
    ancien = app.state.assistant

    def echec(evenements, afficher):
        raise RuntimeError("panne pendant l'indexation")

    monkeypatch.setattr(api.pipeline, "charger_evenements", list)
    monkeypatch.setattr(api.pipeline, "indexer", echec)
    api.verrou_reconstruction.acquire()
    api.reconstruire(collecter=False)
    assert app.state.assistant is ancien  # toujours en service
    assert not api.verrou_reconstruction.locked()  # verrou libéré malgré l'échec