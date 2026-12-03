"""Découpe les événements nettoyés en chunks, les vectorise avec mistral-embed et construit l'index Faiss."""

import argparse

from puls_events_rag.chemins import INDEX
from puls_events_rag.documents import decouper
from puls_events_rag.pipeline import charger_evenements, indexer

PRIX_PAR_MILLION = 0.10  # $ par million de jetons pour mistral-embed (OpenRouter, novembre 2026)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limite", type=int, help="n'indexer que les N premiers événements (essai)")
    parser.add_argument("--estimer", action="store_true", help="afficher le découpage et le coût, sans appeler l'API")
    args = parser.parse_args()

    evenements = charger_evenements(args.limite)
    documents = decouper(evenements)
    caracteres = sum(len(d.page_content) for d in documents)
    jetons = caracteres / 3.5  # ordre de grandeur pour du français ; le vrai compte est sur OpenRouter
    print(f"{len(evenements)} événements -> {len(documents)} chunks, {caracteres:,} caractères")
    print(f"coût estimé : ≈ {jetons / 1e6:.2f} M jetons ≈ {jetons / 1e6 * PRIX_PAR_MILLION:.2f} $")
    if args.estimer:
        return

    infos = indexer(evenements)
    print(f"index écrit dans {INDEX} en {infos['duree_s']:.0f} s "
          f"({infos['chunks']} vecteurs de dimension {infos['dimension']})")


if __name__ == "__main__":
    main()