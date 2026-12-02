"""Les étapes qui construisent la base : appelables par les scripts comme par l'API."""

import json
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from puls_events_rag.chemins import COLLECTE, DONNEES, EVENEMENTS, INDEX
from puls_events_rag.documents import CHEVAUCHEMENT, TAILLE_CHUNK, decouper
from puls_events_rag.index import construire_index, sauvegarder
from puls_events_rag.modeles import creer_embeddings
from puls_events_rag.nettoyage import nettoyer
from puls_events_rag.openagenda import telecharger


def collecter(date_ref: date, brut: Path | None = None, afficher: Callable[[str], None] = print) -> dict:
    """Télécharge (ou relit) les événements, les nettoie et écrit evenements_nantes.jsonl et collecte.json."""
    DONNEES.mkdir(exist_ok=True)
    if brut:
        evenements_bruts = json.loads(brut.read_text(encoding="utf-8"))
    else:
        evenements_bruts = telecharger(date_ref)
        chemin = DONNEES / f"brut_{date_ref.isoformat()}.json"
        chemin.write_text(json.dumps(evenements_bruts, ensure_ascii=False), encoding="utf-8")
        afficher(f"instantané brut : {chemin}")

    propres, bilan = nettoyer(pd.DataFrame(evenements_bruts), date_ref)
    propres.to_json(EVENEMENTS, orient="records", lines=True, force_ascii=False, date_format="iso")
    collecte = {"date_ref": date_ref.isoformat(), "bilan": bilan}
    COLLECTE.write_text(json.dumps(collecte, ensure_ascii=False, indent=2), encoding="utf-8")
    return collecte


def charger_evenements(limite: int | None = None) -> list[dict]:
    """Les événements nettoyés (les N premiers si limite)."""
    with EVENEMENTS.open(encoding="utf-8") as f:
        evenements = [json.loads(ligne) for ligne in f]
    return evenements[:limite] if limite else evenements


def indexer(evenements: list[dict], afficher: Callable[[str], None] = print) -> dict:
    """Découpe, vectorise, sauvegarde l'index Faiss et son infos.json ; renvoie ces infos."""
    documents = decouper(evenements)
    debut = time.perf_counter()
    embeddings = creer_embeddings()
    index = construire_index(documents, embeddings, afficher=afficher)
    duree = time.perf_counter() - debut
    sauvegarder(index, INDEX)
    infos = {
        "construit_le": datetime.now().isoformat(timespec="seconds"),
        "date_ref_collecte": json.loads(COLLECTE.read_text(encoding="utf-8"))["date_ref"],
        "modele": embeddings.model,
        "evenements": len(evenements),
        "chunks": len(documents),
        "taille_chunk": TAILLE_CHUNK,
        "chevauchement": CHEVAUCHEMENT,
        "dimension": index.index.d,
        "duree_s": round(duree, 1),
    }
    (INDEX / "infos.json").write_text(json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8")
    return infos