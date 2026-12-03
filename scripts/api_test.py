"""Test fonctionnel de l'API : interroge un serveur qui tourne et vérifie chaque route (✅ / ❌).

Lancer d'abord le serveur (uv run fastapi dev src/puls_events_rag/api.py, ou le conteneur Docker), puis :
    uv run python scripts/api_test.py [--url http://127.0.0.1:8000]
Coût : deux questions posées au LLM ; tous les autres cas sont rejetés avant d'atteindre le RAG.
"""

import argparse
import sys
from collections.abc import Callable

import httpx

QUESTION_VALIDE = "Je veux écouter un concert de jazz en décembre"
QUESTION_SANS_REPONSE = "Y a-t-il un concert de Taylor Swift à Nantes ?"


def verifier(nom: str, reponse: httpx.Response, code: int,
             condition: Callable[[dict], object] = lambda _: True) -> bool:
    """Affiche ✅ si le code HTTP et la condition sur le JSON reçu sont ceux attendus, ❌ sinon."""
    try:
        ok = reponse.status_code == code and bool(condition(reponse.json()))
    except (ValueError, KeyError, TypeError):  # pas du JSON, ou un champ attendu qui manque
        ok = False
    detail = "" if ok else f"\n     reçu {reponse.status_code} : {reponse.text[:300]}"
    print(f"{'✅' if ok else '❌'} {nom}{detail}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="adresse de l'API")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=60) as client:  # 60 s : une réponse du LLM peut prendre du temps
        try:
            client.get("/health")
        except httpx.ConnectError:
            sys.exit(f"API injoignable à {args.url} : lance d'abord le serveur")

        resultats = [
            verifier("GET /health : index chargé", client.get("/health"), 200,
                     lambda j: j["vecteurs"] > 0),
            verifier("GET /metadata : base de connaissances décrite", client.get("/metadata"), 200,
                     lambda j: j["evenements"] > 0 and j["date_collecte"]),
            verifier("POST /ask : question valide → réponse avec sources",
                     client.post("/ask", json={"question": QUESTION_VALIDE}), 200,
                     lambda j: j["reponse"] and j["sources"] and all(s["titre"] and s["url"] and s["debut"] and s["fin"] for s in j["sources"])),
            verifier("POST /ask : question sans réponse → aucune source",
                     client.post("/ask", json={"question": QUESTION_SANS_REPONSE}), 200,
                     lambda j: j["reponse"] and j["sources"] == []),
            verifier("POST /ask : question vide → 422", client.post("/ask", json={"question": ""}), 422),
            verifier("POST /ask : que des espaces → 422", client.post("/ask", json={"question": "   "}), 422),
            verifier("POST /ask : champ absent → 422", client.post("/ask", json={}), 422),
            verifier("POST /ask : plus de 500 caractères → 422",
                     client.post("/ask", json={"question": "a" * 501}), 422),
            verifier("POST /rebuild : sans jeton → 401", client.post("/rebuild"), 401),
            verifier("POST /rebuild : faux jeton → 401",
                     client.post("/rebuild", headers={"Authorization": "Bearer faux-jeton"}), 401),
        ]

    print(f"\n{sum(resultats)}/{len(resultats)} vérifications réussies")
    sys.exit(0 if all(resultats) else 1)


if __name__ == "__main__":
    main()