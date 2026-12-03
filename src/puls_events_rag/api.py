"""API REST du POC : expose le système RAG en HTTP."""

import json
import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Annotated

import httpx
import openai
from dotenv import load_dotenv
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from openrouter.errors import NoResponseError, OpenRouterError
from pydantic import BaseModel, ConfigDict, Field

from puls_events_rag import pipeline
from puls_events_rag.chemins import INDEX, RACINE
from puls_events_rag.rag import creer_assistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
logger = logging.getLogger(__name__)
verrou_reconstruction = threading.Lock()  # une seule reconstruction à la fois

# Les pannes des services dont on dépend (embeddings, LLM, réseau) : pas des bugs de notre code.
ERREURS_FOURNISSEUR = (openai.OpenAIError, OpenRouterError, NoResponseError, httpx.HTTPError)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : charger l'index Faiss et créer l'assistant, une seule fois."""
    load_dotenv(RACINE / ".env")
    if not (INDEX / "index.faiss").exists():
        raise RuntimeError(f"Index Faiss absent de {INDEX} : lancez d'abord scripts/construire_index.py")
    app.state.assistant = creer_assistant()
    app.state.infos = json.loads((INDEX / "infos.json").read_text(encoding="utf-8"))
    yield


app = FastAPI(title="Puls-Events RAG", lifespan=lifespan)


class Question(BaseModel):
    """Ce que le client envoie à /ask."""

    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(
        min_length=1,
        max_length=500,
        description="La question en langage naturel",
        examples=["Je veux écouter un concert de jazz en décembre"],
    )


class Source(BaseModel):
    """Un événement cité dans la réponse."""

    numero: int = Field(description="Le numéro cité dans la réponse : [1], [2]…")
    uid: str
    titre: str
    lieu: str
    horaires: str = Field(description="Les dates et heures en clair, pour l'affichage")
    debut: datetime = Field(description="Début de la première date (ISO 8601, UTC)")
    fin: datetime = Field(description="Fin de la dernière date (ISO 8601, UTC)")
    url: str = Field(description="La page de l'événement sur OpenAgenda")


class Reponse(BaseModel):
    """Ce que /ask renvoie."""

    question: str
    reponse: str = Field(description="La réponse rédigée, appuyée sur les événements cités")
    sources: list[Source]


class Metadonnees(BaseModel):
    """Ce que /metadata renvoie : de quoi est faite la base de connaissances."""

    evenements: int = Field(description="Nombre d'événements indexés")
    chunks: int = Field(description="Nombre d'extraits vectorisés (un événement long en donne plusieurs)")
    date_collecte: date = Field(description="Date de la collecte OpenAgenda")
    index_construit_le: str
    modele_embeddings: str
    modele_llm: str
    date_reference: date = Field(description="Seuls les événements non terminés à cette date sont proposés")


class Sante(BaseModel):
    """Ce que /health renvoie."""

    statut: str
    vecteurs: int = Field(description="Nombre de vecteurs de l'index Faiss chargé en mémoire")


lire_jeton = HTTPBearer(auto_error=False)  # lit « Authorization: Bearer … » ; None si l'en-tête manque


def verifier_jeton(identifiants: Annotated[HTTPAuthorizationCredentials | None, Depends(lire_jeton)]) -> None:
    """Laisse passer seulement les requêtes qui présentent le jeton REBUILD_TOKEN."""
    attendu = os.getenv("REBUILD_TOKEN")
    if not attendu:
        raise HTTPException(status_code=503, detail="Reconstruction désactivée : REBUILD_TOKEN n'est pas configuré")
    if identifiants is None or not secrets.compare_digest(identifiants.credentials, attendu):
        raise HTTPException(status_code=401, detail="Jeton absent ou invalide",
                            headers={"WWW-Authenticate": "Bearer"})


@app.get("/health")
def health(request: Request) -> Sante:
    """L'API répond-elle, et l'index Faiss est-il chargé et non vide ?"""
    vecteurs = request.app.state.assistant.index.index.ntotal
    if vecteurs == 0:
        raise HTTPException(status_code=503, detail="Index Faiss vide")
    return Sante(statut="ok", vecteurs=vecteurs)


@app.post("/ask")
def ask(requete: Question, request: Request) -> Reponse:
    """Pose une question à l'assistant."""
    try:
        resultat = request.app.state.assistant.repondre(requete.question)
    except ERREURS_FOURNISSEUR:
        logger.exception("échec de l'appel au fournisseur de modèles")
        raise HTTPException(
            status_code=503,
            detail="Le service de génération est momentanément indisponible, réessayez dans quelques instants.",
        )
    logger.info(
        "question=%r uids=%s distances=%s jetons=%s durees_s=%s",
        resultat["question"], resultat["uids"], resultat["distances"],
        resultat["jetons"], resultat["durees_s"],
    )
    return resultat


@app.get("/metadata")
def metadata(request: Request) -> Metadonnees:
    """Décrit la base de connaissances interrogée par /ask."""
    infos = request.app.state.infos
    assistant = request.app.state.assistant
    return Metadonnees(
        evenements=infos["evenements"],
        chunks=infos["chunks"],
        date_collecte=infos["date_ref_collecte"],
        index_construit_le=infos["construit_le"],
        modele_embeddings=infos["modele"],
        modele_llm=assistant.modele_llm,
        date_reference=assistant.date_ref,
    )


def reconstruire(collecter: bool) -> None:
    """Tâche de fond : (re)collecte éventuelle, réindexation, puis remplacement à chaud de l'assistant."""
    try:
        logger.info("reconstruction lancée (collecter=%s)", collecter)
        if collecter:
            collecte = pipeline.collecter(date.today(), afficher=logger.info)
            logger.info("collecte terminée : %s", collecte["bilan"])
        infos = pipeline.indexer(pipeline.charger_evenements(), afficher=logger.info)
        app.state.assistant = creer_assistant()  # recharge l'index qu'on vient d'écrire
        app.state.infos = infos
        logger.info("reconstruction terminée : %s événements, %s chunks en %s s",
                    infos["evenements"], infos["chunks"], infos["duree_s"])
    except Exception:
        logger.exception("échec de la reconstruction : l'ancien index reste en service")
    finally:
        verrou_reconstruction.release()


@app.post("/rebuild", status_code=202, dependencies=[Depends(verifier_jeton)])
def rebuild(taches: BackgroundTasks, collecter: bool = False) -> dict:
    """Lance la reconstruction de l'index Faiss en arrière-plan ; avec collecter=true, refait d'abord la collecte."""
    if not verrou_reconstruction.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Une reconstruction est déjà en cours")
    taches.add_task(reconstruire, collecter)
    return {"statut": "reconstruction lancée", "collecter": collecter}