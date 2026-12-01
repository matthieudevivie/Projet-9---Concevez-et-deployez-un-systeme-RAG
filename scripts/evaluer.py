"""Poser les questions du jeu de test au RAG, enregistrer ses réponses et nos mesures exactes."""

import argparse
import json
from datetime import date, datetime
from pathlib import Path

from puls_events_rag.chemins import RACINE
from puls_events_rag.evaluation import (
    DATE_EVALUATION,
    charger_jeu_test,
    mesurer,
    synthese,
)

RESULTATS = RACINE / "evaluation" / "resultats"


def pourcent(valeur: float | None) -> str:
    return "   -" if valeur is None else f"{valeur:4.0%}"


def decimal(valeur: float | None) -> str:
    return "   -" if valeur is None else f"{valeur:4.2f}"


def ligne_question(ligne: dict) -> str:
    m = ligne["mesures"]
    return (f"{ligne['id']}  {ligne['type']:<15} trouvé {m.get('trouve', '-')!s:<5}  cité {m.get('cite', '-')!s:<5}"
            f"  précision {m.get('precision', '-')!s:<4}  refus {m['refus']}")


def afficher_synthese(lignes: list[dict]) -> None:
    s = synthese(lignes)
    print(f"\n{'type':<15} {'n':>3}  trouvé   cité  préc.  refus")
    for type_, t in s["par_type"].items():
        print(f"{type_:<15} {t['n']:>3}   {pourcent(t['trouve'])}  {pourcent(t['cite'])}  {decimal(t['precision'])}"
              f"  {pourcent(t['refus'])}")
    print(f"\nrefus corrects (doit refuser) : {pourcent(s['refus_corrects'])}")
    print(f"refus à tort (doit répondre)  : {pourcent(s['refus_a_tort'])}")
    print(f"jetons : {s['jetons']['entree']} lus, {s['jetons']['sortie']} écrits")


def relire(fichier: Path) -> None:
    """Recalculer nos mesures sur des réponses déjà enregistrées : aucun appel au RAG, rien n'est réécrit."""
    with fichier.open(encoding="utf-8") as f:
        lignes = [json.loads(ligne) for ligne in f]
    lignes = [ligne | {"mesures": mesurer(ligne, ligne["resultat"])} for ligne in lignes]
    print(f"{fichier.name} relu : {len(lignes)} questions\n")
    for ligne in lignes:
        print(ligne_question(ligne))
    afficher_synthese(lignes)


def evaluer(date_ref: date, seulement: list[str] | None) -> None:
    # import ici seulement : --relire n'a besoin ni de clé ni d'index
    from puls_events_rag.rag import creer_assistant

    questions = charger_jeu_test()
    if seulement:
        questions = [q for q in questions if q["id"] in seulement]
    assistant = creer_assistant(date_ref)
    print(f"date de référence : {date_ref}, {len(questions)} questions\n")

    lignes = []
    for q in questions:
        resultat = assistant.repondre(q["question"])
        ligne = q | {"resultat": resultat, "mesures": mesurer(q, resultat)}
        lignes.append(ligne)
        print(ligne_question(ligne))

    RESULTATS.mkdir(parents=True, exist_ok=True)
    sortie = RESULTATS / f"{datetime.now():%Y-%m-%d_%H%M}.jsonl"
    sortie.write_text("".join(json.dumps(ligne, ensure_ascii=False) + "\n" for ligne in lignes), encoding="utf-8")
    afficher_synthese(lignes)
    print(f"résultats : {sortie.relative_to(RACINE)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=DATE_EVALUATION, help="date de référence (AAAA-MM-JJ)")
    parser.add_argument("--seulement", nargs="+", metavar="ID", help="ne poser que ces questions, par ex. f01 s02")
    parser.add_argument("--relire", type=Path, metavar="FICHIER", help="remesurer des résultats enregistrés, sans le RAG")
    args = parser.parse_args()
    if args.relire:
        relire(args.relire)
    else:
        evaluer(args.date, args.seulement)


if __name__ == "__main__":
    main()