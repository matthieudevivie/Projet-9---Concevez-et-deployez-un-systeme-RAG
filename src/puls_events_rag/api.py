"""API REST du POC : expose le système RAG en HTTP."""

import httpx
import openai
from fastapi import FastAPI, HTTPException, Request
from openrouter.errors import NoResponseError, OpenRouterError

# Les pannes des services dont on dépend (embeddings, LLM, réseau) : pas des bugs de notre code.
ERREURS_FOURNISSEUR = (openai.OpenAIError, OpenRouterError, NoResponseError, httpx.HTTPError)

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
logger = logging.getLogger(__name__)

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from puls_events_rag.rag import creer_assistant


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Au démarrage : charger l'index Faiss et créer l'assistant, une seule fois."""
    app.state.assistant = creer_assistant()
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
    horaires: str
    url: str = Field(description="La page de l'événement sur OpenAgenda")


class Reponse(BaseModel):
    """Ce que /ask renvoie."""

    question: str
    reponse: str = Field(description="La réponse rédigée, appuyée sur les événements cités")
    sources: list[Source]


@app.get("/health")
def health() -> dict:
    """L'API répond-elle ?"""
    return {"statut": "ok"}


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