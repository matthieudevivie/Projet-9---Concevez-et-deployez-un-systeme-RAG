"""Télécharge les événements OpenAgenda de Nantes, les nettoie et les enregistre dans data/."""

import argparse
from datetime import date
from pathlib import Path

from puls_events_rag.chemins import COLLECTE, EVENEMENTS
from puls_events_rag.pipeline import collecter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date-ref", type=date.fromisoformat, default=date.today(),
                        help="date de référence AAAA-MM-JJ (défaut : aujourd'hui)")
    parser.add_argument("--brut", type=Path,
                        help="réutiliser un téléchargement déjà fait au lieu d'appeler l'API")
    args = parser.parse_args()

    collecte = collecter(args.date_ref, args.brut)
    for raison, nombre in collecte["bilan"].items():
        print(f"{raison:>28} : {nombre}")
    print(f"écrit : {EVENEMENTS} et {COLLECTE}")


if __name__ == "__main__":
    main()