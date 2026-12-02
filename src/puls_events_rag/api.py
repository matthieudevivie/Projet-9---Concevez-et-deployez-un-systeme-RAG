"""API REST du POC : expose le système RAG en HTTP."""

from fastapi import FastAPI
from pydantic import BaseModel, Field


class Question(BaseModel):
    """Ce que le client envoie à /ask."""

    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(
        min_length=1,
        max_length=500,
        description="La question en langage naturel",
        examples=["Je veux écouter un concert de jazz en décembre"],
    )

app = FastAPI(title="Puls-Events RAG")


@app.get("/health")
def health() -> dict:
    """L'API répond-elle ?"""
    return {"statut": "ok"}


@app.post("/ask")
def ask(requete: Question) -> dict:
    """Pose une question à l'assistant."""
    return {"question": requete.question, "reponse": "(bientôt la vraie réponse)"}