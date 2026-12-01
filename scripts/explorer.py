"""Chercher des événements à venir pour écrire le jeu de test : uid, et texte exact que lira le LLM."""

import argparse
import json

from puls_events_rag.chemins import EVENEMENTS
from puls_events_rag.documents import corps, entete

DATE_REF = "2026-11-20"  # la date figée de l'évaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mots", nargs="+", help="mots à trouver tous dans le texte de l'événement")
    parser.add_argument("--max", type=int, default=10, help="nombre d'événements affichés")
    parser.add_argument("--texte", action="store_true", help="afficher le texte complet vu par le LLM")
    args = parser.parse_args()

    with EVENEMENTS.open(encoding="utf-8") as f:
        evenements = [json.loads(ligne) for ligne in f]
    a_venir = [ev for ev in evenements if ev["fin"] >= DATE_REF]  # le même critère que pas_termine
    mots = [m.lower() for m in args.mots]
    trouves = sorted((ev for ev in a_venir if all(m in f"{entete(ev)}\n{corps(ev)}".lower() for m in mots)),
                     key=lambda ev: ev["debut"])

    print(f"{len(trouves)} événements à venir au {DATE_REF} contiennent : {' + '.join(args.mots)}\n")
    for ev in trouves[: args.max]:
        print(f"[{ev['uid']}] {ev['titre']} | {ev['horaires']} | {ev['lieu']}")
        if args.texte:
            print(f"{entete(ev)}\n\n{corps(ev)}\n{'-' * 60}")


if __name__ == "__main__":
    main()