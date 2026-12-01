"""Noter avec Ragas les réponses enregistrées par evaluer.py : un LLM juge, quatre métriques."""

import argparse
import asyncio
import json
import math
from pathlib import Path

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    Faithfulness,
)

from puls_events_rag.chemins import RACINE
from puls_events_rag.modeles import (
    MODELE_EMBEDDINGS,
    OPENROUTER_BASE_URL,
    ROUTAGE,
    cle_openrouter,
)

MODELE_JUGE = "mistralai/mistral-large-2512"  # Mistral Large 3 : plus fort que le modèle jugé, et sans raisonnement
RESULTATS = RACINE / "evaluation" / "resultats"
METRIQUES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


class Juge:
    """Les quatre métriques, branchées sur le même LLM juge et les mêmes embeddings que le RAG."""

    def __init__(self):
        client = AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=cle_openrouter(), max_retries=8)  # 429 : réessayer
        llm = llm_factory(MODELE_JUGE, client=client, temperature=0, max_tokens=3000, extra_body={"provider": ROUTAGE})
        self.faithfulness = Faithfulness(llm=llm)
        self.answer_relevancy = AnswerRelevancy(llm=llm, embeddings=OpenAIEmbeddings(client=client, model=MODELE_EMBEDDINGS))
        self.context_precision = ContextPrecisionWithReference(llm=llm)
        self.context_recall = ContextRecall(llm=llm)

    async def noter(self, ligne: dict) -> dict:
        q, ref = ligne["question"], ligne["reference"]
        rep, ctx = ligne["resultat"]["reponse"], ligne["resultat"]["contextes"]
        scores = [
            await self.faithfulness.ascore(user_input=q, response=rep, retrieved_contexts=ctx),
            await self.answer_relevancy.ascore(user_input=q, response=rep),
            await self.context_precision.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
            await self.context_recall.ascore(user_input=q, reference=ref, retrieved_contexts=ctx),
        ]
        return {nom: propre(s.value) for nom, s in zip(METRIQUES, scores)}


def propre(valeur) -> float | None:
    """Arrondi, et None au lieu de NaN (rien à juger) : NaN fausserait les moyennes et n'existe pas en JSON."""
    return None if valeur is None or math.isnan(valeur) else round(float(valeur), 3)


def moyennes(notes: list[dict]) -> dict:
    """La moyenne de chaque métrique, sur les questions où elle a pu être calculée."""
    sortie = {}
    for nom in METRIQUES:
        valeurs = [n[nom] for n in notes if n.get(nom) is not None]
        sortie[nom] = round(sum(valeurs) / len(valeurs), 3) if valeurs else None
    return sortie


async def principal(fichier: Path, seulement: list[str] | None) -> None:
    with fichier.open(encoding="utf-8") as f:
        lignes = [json.loads(ligne) for ligne in f]
    lignes = [ligne for ligne in lignes if ligne["uids"]]  # Ragas n'a de sens que si une réponse est attendue
    if seulement:
        lignes = [ligne for ligne in lignes if ligne["id"] in seulement]
    juge = Juge()
    print(f"{fichier.name} : {len(lignes)} questions notées par {MODELE_JUGE}\n")
    print(f"{'id':<4} {'type':<15} {'faith':>6} {'relev':>6} {'prec':>6} {'recall':>6}")

    notes = []
    for ligne in lignes:  # une question après l'autre : moins de 429, et on suit l'avancement
        try:
            n = {"id": ligne["id"], "type": ligne["type"]} | await juge.noter(ligne)
        except Exception as erreur:  # noqa: BLE001 (une question en échec ne doit pas faire perdre les autres)
            print(f"{ligne['id']:<4} erreur : {erreur}")
            continue
        notes.append(n)
        print(f"{n['id']:<4} {n['type']:<15} " + " ".join(f"{n[m] if n[m] is not None else '-':>6}" for m in METRIQUES))

    bilan = {"juge": MODELE_JUGE, "resultats": fichier.name, "moyennes": moyennes(notes),
             "par_type": {t: moyennes([n for n in notes if n["type"] == t]) for t in dict.fromkeys(n["type"] for n in notes)},
             "notes": notes}
    sortie = fichier.with_suffix(".ragas.json")
    sortie.write_text(json.dumps(bilan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nmoyennes : {bilan['moyennes']}")
    for type_, m in bilan["par_type"].items():
        print(f"  {type_:<15} {m}")
    print(f"notes : {sortie.relative_to(RACINE)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fichier", nargs="?", type=Path, help="résultats d'evaluer.py (par défaut : les plus récents)")
    parser.add_argument("--seulement", nargs="+", metavar="ID", help="ne noter que ces questions, par ex. f01 r02")
    args = parser.parse_args()
    fichier = args.fichier or max(RESULTATS.glob("*.jsonl"))  # noms horodatés : le plus grand est le plus récent
    asyncio.run(principal(fichier, args.seulement))


if __name__ == "__main__":
    main()