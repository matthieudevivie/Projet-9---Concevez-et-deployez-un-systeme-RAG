# Puls-Events : assistant RAG de recommandation d'événements culturels

POC d'un assistant qui répond aux questions sur les événements culturels à venir à Nantes,
à partir des données publiques OpenAgenda, avec un système RAG
(Retrieval-Augmented Generation) : LangChain, modèles Mistral (via OpenRouter) et Faiss.
Le système est exposé par une API REST (FastAPI) et tourne dans un conteneur Docker.

**Principe** : l'assistant ne répond qu'à partir des fiches d'événements qu'il a retrouvées,
cite ses sources (lien vers la fiche OpenAgenda) et dit qu'il n'a pas trouvé plutôt que d'inventer.

Le [rapport technique](docs/rapport-technique.md) explique les choix (données, découpage,
modèles, prompt, index), détaille l'évaluation avec des exemples commentés, et liste les limites
et les pistes d'amélioration.

## Démarrage rapide (Docker)

Prérequis : Docker (Docker Desktop, ou Colima sur macOS) et une clé d'API
[OpenRouter](https://openrouter.ai/settings/keys).

```bash
git clone https://github.com/matthieudevivie/Projet-9---Concevez-et-deployez-un-systeme-RAG.git puls-events-rag
cd puls-events-rag
cp .env.example .env          # renseigner OPENROUTER_API_KEY et REBUILD_TOKEN
docker compose up --build
```

L'index Faiss est versionné avec le dépôt et copié dans l'image : l'API est prête en
quelques secondes, sans vectorisation. Ensuite :

- documentation interactive (Swagger) : http://localhost:8000/docs
- vérification complète, dans un second terminal : `uv run python scripts/api_test.py` (10 vérifications ✅ / ❌)

## Architecture

```mermaid
flowchart LR
    subgraph Construction["Construction de la base (une fois, scripts/)"]
        OA[OpenAgenda<br>Nantes] --> C[collecte et<br>nettoyage] --> D[découpage<br>en chunks] --> E[mistral-embed] --> F[(index Faiss<br>11 664 vecteurs)]
    end
    subgraph Requete["Chaque question (API)"]
        Q[POST /ask] --> R[recherche Faiss<br>5 événements à venir] --> P[prompt<br>+ extraits] --> L[Mistral Small 4] --> S[réponse<br>+ sources citées]
    end
    F -.-> R
```

| Brique | Choix | Pourquoi |
|---|---|---|
| Données | OpenAgenda, Nantes, instantané du 20/11/2026 : 10 172 événements téléchargés, 9 018 gardés | données publiques ; instantané figé pour rejouer l'évaluation à l'identique |
| Découpage | un événement à la fois ; ses paragraphes regroupés jusqu'à 1 000 caractères au plus, coupés entre deux paragraphes, sinon entre deux mots ; jusqu'à 150 caractères repris du chunk précédent ; un en-tête (titre, lieu, horaires) répété dans chaque chunk | longueur médiane des textes 625 caractères : 77 % des événements tiennent en un seul chunk |
| Embeddings | `mistral-embed` (1 024 dimensions) | bon en français, même fournisseur que le LLM |
| Index | Faiss `IndexFlatL2` (recherche exacte) | à 11 664 vecteurs, comparer à tous prend quelques millisecondes |
| Recherche | événements non terminés à la date du jour, un seul chunk par événement, 5 événements | ne pas proposer d'événement passé ni le même deux fois |
| Génération | Mistral Small 4, température 0, prompt anti-hallucination | répondre uniquement à partir des extraits, citer leurs numéros, refuser sinon |
| Fournisseur | OpenRouter, point d'accès européen de Mistral, sans conservation des données | une seule clé pour les embeddings, le LLM et le juge ; ≈ 0,0003 $ par question |
| Exposition | FastAPI, Docker | Swagger généré automatiquement ; lancement en une commande |

## L'API

| Route | Rôle | Réponses |
|---|---|---|
| `POST /ask` | pose une question en langage naturel ; renvoie la réponse et les événements cités (titre, lieu, horaires, dates ISO, lien) | 200 ; 422 si la question est vide, ne contient que des espaces, dépasse 500 caractères ou si le JSON est mal formé ; 503 si le fournisseur de modèles est indisponible |
| `GET /health` | l'API répond et l'index Faiss est chargé | 200 (nombre de vecteurs) ; 503 si l'index est vide |
| `GET /metadata` | décrit la base : nombre d'événements et de chunks, date de collecte, modèles, date de référence | 200 |
| `POST /rebuild` | reconstruit l'index en arrière-plan ; `?collecter=true` refait d'abord la collecte OpenAgenda | 202 ; 401 sans jeton valide (`Authorization: Bearer <REBUILD_TOKEN>`) ; 409 si une reconstruction est déjà en cours ; 503 si `REBUILD_TOKEN` n'est pas configuré |

Une question sans réponse dans les données ne provoque pas d'erreur : 200, avec une réponse
qui le dit (« Je n'ai pas trouvé d'événement correspondant dans l'agenda. ») et aucune source.
Le code 500 est réservé aux bugs. Le détail de chaque question (événements lus, distances,
jetons, durées) est écrit dans les logs du serveur, pas dans la réponse.

### Exemples avec curl

```bash
curl http://localhost:8000/health
# {"statut":"ok","vecteurs":11664}

curl http://localhost:8000/metadata
# {"evenements":9018,"chunks":11664,"date_collecte":"2026-11-20","index_construit_le":"2026-11-23T11:17:35",
#  "modele_embeddings":"mistralai/mistral-embed-2312","modele_llm":"mistralai/mistral-small-2603","date_reference":"2026-12-03"}

curl -X POST http://localhost:8000/ask \
     -H "Content-Type: application/json" \
     -d '{"question": "Je veux écouter un concert de jazz en décembre"}'
```

Réponse (le 3 décembre 2026) :

```json
{
  "question": "Je veux écouter un concert de jazz en décembre",
  "reponse": "Voici un événement correspondant à votre demande :\n\n- **Concert de Jazz au Panno'**\n  Lieu : Salle Pannonica, 9 Rue Basse Porte, Nantes\n  Quand : Mercredi 9 décembre, 19h00 [1]",
  "sources": [
    {
      "numero": 1,
      "uid": "20243371",
      "titre": "Concert de Jazz au Panno'",
      "lieu": "Salle Pannonica",
      "horaires": "Mercredi 9 décembre, 19h00",
      "debut": "2026-12-09T18:00:00Z",
      "fin": "2026-12-09T22:59:00Z",
      "url": "https://openagenda.com/nantesmetropole/events/concert-de-jazz-au-panno-3731059"
    }
  ]
}
```

Le numéro `[1]` cité dans la réponse renvoie à la source `"numero": 1` : un site peut en faire
un lien cliquable. `horaires` sert à l'affichage, `debut` et `fin` (ISO 8601, UTC) au tri et au filtrage.

```bash
# requête mal formée : 422, avec le détail de l'erreur
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": ""}'

# reconstruction de l'index (≈ 6 minutes et ≈ 0,30 $ d'embeddings, en arrière-plan) ;
# le jeton est lu dans .env, que le terminal ne charge pas tout seul
REBUILD_TOKEN=$(grep '^REBUILD_TOKEN=' .env | cut -d= -f2-)
curl -X POST http://localhost:8000/rebuild -H "Authorization: Bearer $REBUILD_TOKEN"
```

### Exemple en Python (`requests`)

```python
import requests

API = "http://localhost:8000"

r = requests.post(f"{API}/ask", json={"question": "Un spectacle pour enfants pendant les vacances de Noël ?"}, timeout=60)
if r.status_code == 503:
    print("Service de génération indisponible : réessayer plus tard")
r.raise_for_status()  # 422 si la question est mal formée

donnees = r.json()
print(donnees["reponse"])
for s in donnees["sources"]:
    print(f"[{s['numero']}] {s['titre']} – {s['lieu']}, {s['horaires']} ({s['debut'][:10]}) – {s['url']}")
```

## Évaluation

Un jeu de test annoté de **24 questions** (`evaluation/jeu_test.jsonl`), vérifiées à la main
dans les données : 7 factuelles, 7 recommandations, 4 temporelles, 4 sans réponse, 2 hors sujet.
Chacune a une réponse de référence et la liste des événements acceptables (`uids`).
Deux mesures se complètent :

- **nos mesures exactes**, calculées sans LLM à partir des identifiants : le bon événement
  a-t-il été lu (« trouvé ») puis cité (« cité ») ? le système refuse-t-il quand il le faut ?
- **Ragas**, avec un LLM juge (Mistral Large 3), sur les 18 questions qui ont une réponse.

| Type | Trouvé | Cité | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|---|---|
| Factuelles (7) | 100 % | 86 % | 0,75 | 0,63 | 0,94 | 1,00 |
| Recommandations (7) | 100 % | 86 % | 0,86 | 0,72 | 0,34 | 0,67 |
| Temporelles (4) | 50 % | 50 % | 0,67 | 0,61 | 0,31 | 0,33 |
| **Moyenne Ragas** | | | **0,77** | **0,66** | **0,57** | **0,72** |

Refus corrects sur les questions sans réponse ou hors sujet : **83 %**. Aucune invention relevée.
La context precision basse des recommandations vient surtout de la métrique : le juge attend
que chaque extrait contienne toute la référence, alors qu'une recommandation en cite plusieurs.

```bash
uv run python scripts/evaluer.py                  # pose les 24 questions (≈ 0,01 $), enregistre les réponses
uv run python scripts/evaluer.py --relire evaluation/resultats/2026-11-30_1625.jsonl   # remesure, sans appel
uv run --group eval python scripts/noter_ragas.py   # notes Ragas (LLM juge Mistral Large 3)
```

## Limites et pistes d'amélioration

- **Questions temporelles** (« ce soir », « ce week-end ») : la recherche vectorielle compare le
  sens des mots, pas les dates. Piste : convertir l'expression en plage de dates et filtrer sur
  `debut` / `fin`. Limite des données : pour un événement récurrent (« les lundis »), seul le
  texte `horaires` porte la récurrence ; le jeu ne fournit pas la liste des séances.
- **Doublons entre agendas** : un même spectacle publié dans deux agendas peut occuper deux des
  cinq places. Piste : dédoublonner par titre et date.
- **Prix et conditions d'accès** absents des chunks. Piste : ajouter le champ `conditions`.
- **Dépendance au fournisseur** : si OpenRouter est indisponible, `/ask` répond 503 proprement.
- **Données figées** : l'index livré date du 20/11/2026 ; les événements terminés depuis sont
  écartés automatiquement. Piste de production : `/rebuild?collecter=true` planifié chaque nuit,
  un volume Docker pour conserver l'index reconstruit, et une évaluation sur un instantané figé.

## Développement

Prérequis : Python 3.13 et [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked              # installe exactement les versions de uv.lock
cp .env.example .env          # puis renseigner OPENROUTER_API_KEY et REBUILD_TOKEN
uv run pytest                 # 63 tests, sans clé ni réseau (faux modèles)
uv run fastapi dev src/puls_events_rag/api.py   # API en local, rechargée à chaque modification
```

Sans uv : `python3.13 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

### Structure du dépôt

```
src/puls_events_rag/
  openagenda.py, nettoyage.py   collecte et nettoyage des événements
  documents.py, index.py        découpage en chunks, index Faiss
  pipeline.py                   collecte puis indexation, partagées par les scripts et l'API
  modeles.py, prompt.py, rag.py modèles OpenRouter, prompt, chaîne RAG (AssistantRAG)
  evaluation.py                 mesures exactes de l'évaluation
  api.py                        l'API FastAPI
scripts/                        collecter_evenements, construire_index, demander, evaluer,
                                noter_ragas, explorer, api_test (test fonctionnel de l'API)
tests/                          tests pytest (CI GitHub Actions : ruff + pytest à chaque PR)
data/                           index Faiss, événements nettoyés et bilan de collecte (versionnés)
evaluation/                     jeu de test annoté et résultats
docs/                           rapport technique
Dockerfile, docker-compose.yml  l'image de l'API et son lancement
```

### Reconstruire les données

```bash
uv run python scripts/collecter_evenements.py --date-ref 2026-11-20   # télécharge et nettoie
uv run python scripts/construire_index.py --estimer                    # découpage et coût, sans appel
uv run python scripts/construire_index.py                              # vectorise (≈ 6 min, ≈ 0,30 $)
uv run python scripts/demander.py "un concert de jazz"                 # interroger le RAG sans l'API
```

La collecte écarte les événements annulés, en ligne uniquement, terminés depuis plus d'un an,
les doublons et trois agendas non culturels (voir `AGENDAS_EXCLUS` dans `nettoyage.py`).
L'index versionné correspond aux événements versionnés : la CI le vérifie.

### Notes de version

- LangChain 1.x : `FAISS` s'importe depuis `langchain_community.vectorstores`
  (paquet archivé depuis juin 2026, d'où un `DeprecationWarning` attendu).
- Modèles : Mistral Small 4 (`mistralai/mistral-small-2603`) et `mistral-embed`, appelés par
  OpenRouter (`ChatOpenRouter`, `OpenAIEmbeddings` avec `check_embedding_ctx_length=False`).
  Changer `EMBEDDING_MODEL` impose de reconstruire l'index.
- Après chaque `uv add`, régénérer `requirements.txt` :
  `uv export --format requirements.txt --no-hashes --no-dev -o requirements.txt`
