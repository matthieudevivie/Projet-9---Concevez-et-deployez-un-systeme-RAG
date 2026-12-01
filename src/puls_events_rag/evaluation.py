"""Évaluer le RAG sur le jeu de test : nos mesures exactes, sans LLM juge."""

import json
from datetime import date
from pathlib import Path

from puls_events_rag.chemins import RACINE

JEU_TEST = RACINE / "evaluation" / "jeu_test.jsonl"
DATE_EVALUATION = date(2026, 11, 20)  # le jour de la collecte : l'évaluation se rejoue à l'identique
A_REFUSER = {"sans_reponse", "hors_sujet"}  # les types où le bon comportement est de refuser


def charger_jeu_test(chemin: Path = JEU_TEST) -> list[dict]:
    with chemin.open(encoding="utf-8") as f:
        return [json.loads(ligne) for ligne in f if ligne.strip()]


def mesurer(question: dict, resultat: dict) -> dict:
    """Sans juge : un événement attendu a-t-il été trouvé (lu par le LLM), cité, ou la question refusée ?"""
    attendus = set(question["uids"])
    cites = {s["uid"] for s in resultat["sources"]}
    mesures = {"refus": not cites, "refus_attendu": question["type"] in A_REFUSER}
    if attendus:  # pas de sens pour les questions sans réponse
        mesures["trouve"] = bool(attendus & set(resultat["uids"]))
        mesures["cite"] = bool(attendus & cites)
        mesures["precision"] = precision_moyenne([uid in attendus for uid in resultat["uids"]])
    return mesures


def precision_moyenne(verdicts: list[bool]) -> float:
    """La précision moyenne de Ragas (notion 1), mais avec des verdicts exacts : l'extrait est-il un événement attendu ?"""
    utiles, somme = 0, 0.0
    for rang, utile in enumerate(verdicts, start=1):
        if utile:
            utiles += 1
            somme += utiles / rang  # la précision du haut de la liste, jusqu'à cet extrait utile
    return round(somme / utiles, 2) if utiles else 0.0


def taux(valeurs: list[bool]) -> float | None:
    return round(sum(valeurs) / len(valeurs), 2) if valeurs else None


def synthese(lignes: list[dict]) -> dict:
    """Les taux par type de question, puis les deux erreurs de refus, et ce que l'évaluation a coûté."""
    par_type = {}
    for type_ in dict.fromkeys(ligne["type"] for ligne in lignes):  # dans l'ordre du jeu de test
        m = [ligne["mesures"] for ligne in lignes if ligne["type"] == type_]
        par_type[type_] = {"n": len(m),
                           "trouve": taux([x["trouve"] for x in m if "trouve" in x]),
                           "cite": taux([x["cite"] for x in m if "cite" in x]),
                           "precision": taux([x["precision"] for x in m if "precision" in x]),
                           "refus": taux([x["refus"] for x in m])}
    m = [ligne["mesures"] for ligne in lignes]
    jetons = [ligne["resultat"]["jetons"] for ligne in lignes]
    return {
        "par_type": par_type,
        "refus_corrects": taux([x["refus"] for x in m if x["refus_attendu"]]),
        "refus_a_tort": taux([x["refus"] for x in m if not x["refus_attendu"]]),
        "jetons": {"entree": sum(j["entree"] or 0 for j in jetons), "sortie": sum(j["sortie"] or 0 for j in jetons)},
    }