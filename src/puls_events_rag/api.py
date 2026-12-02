"""API REST du POC : expose le système RAG en HTTP."""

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


@app.get("/health")
def health() -> dict:
    """L'API répond-elle ?"""
    return {"statut": "ok"}


@app.post("/ask")
def ask(requete: Question, request: Request) -> dict:
    """Pose une question à l'assistant."""
    return request.app.state.assistant.repondre(requete.question)