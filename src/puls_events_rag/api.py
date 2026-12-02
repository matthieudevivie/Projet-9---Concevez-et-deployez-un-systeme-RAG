"""API REST du POC : expose le système RAG en HTTP."""

from fastapi import FastAPI

app = FastAPI(title="Puls-Events RAG")


@app.get("/health")
def health() -> dict:
    """L'API répond-elle ?"""
    return {"statut": "ok"}