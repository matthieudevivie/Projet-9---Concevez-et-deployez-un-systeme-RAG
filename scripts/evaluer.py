"""Poser les questions du jeu de test au RAG, enregistrer ses réponses et nos mesures exactes."""

import argparse
import json
from datetime import date, datetime

from puls_events_rag.chemins import RACINE
from puls_events_rag.evaluation import (
    DATE_EVALUATION,
    charger_jeu_test,
    mesurer,
    synthese,
)
from puls_events_rag.rag import creer_assistant

RESULTATS = RACINE / "evaluation" / "resultats"


def pourcent(valeur: float | None) -> str:
    return "   -" if valeur is None else f"{valeur:4.0%}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, default=DATE_EVALUATION, help="date de référence (AAAA-MM-JJ)")
    parser.add_argument("--seulement", nargs="+", metavar="ID", help="ne poser que ces questions, par ex. f01 s02")
    args = parser.parse_args()

    questions = charger_jeu_test()
    if args.seulement:
        questions = [q for q in questions if q["id"] in args.seulement]
    assistant = creer_assistant(args.date)
    print(f"date de référence : {args.date}, {len(questions)} questions\n")

    lignes = []
    for q in questions:
        resultat = assistant.repondre(q["question"])
        ligne = q | {"resultat": resultat, "mesures": mesurer(q, resultat)}
        lignes.append(ligne)
        m = ligne["mesures"]
        print(f"{q['id']}  {q['type']:<15} trouvé {m.get('trouve', '-')!s:<5}  cité {m.get('cite', '-')!s:<5}"
              f"  refus {m['refus']}")

    RESULTATS.mkdir(parents=True, exist_ok=True)
    sortie = RESULTATS / f"{datetime.now():%Y-%m-%d_%H%M}.jsonl"
    sortie.write_text("".join(json.dumps(ligne, ensure_ascii=False) + "\n" for ligne in lignes), encoding="utf-8")

    s = synthese(lignes)
    print(f"\n{'type':<15} {'n':>3}  trouvé   cité  refus")
    for type_, t in s["par_type"].items():
        print(f"{type_:<15} {t['n']:>3}   {pourcent(t['trouve'])}  {pourcent(t['cite'])}  {pourcent(t['refus'])}")
    print(f"\nrefus corrects (doit refuser) : {pourcent(s['refus_corrects'])}")
    print(f"refus à tort (doit répondre)  : {pourcent(s['refus_a_tort'])}")
    print(f"jetons : {s['jetons']['entree']} lus, {s['jetons']['sortie']} écrits")
    print(f"résultats : {sortie.relative_to(RACINE)}")


if __name__ == "__main__":
    main()