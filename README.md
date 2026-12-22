# Assistant documentaire d'entreprise (RAG)

Projet personnel de Yassine Elfoughali, en cours de construction.

Un employé pose une question en langage naturel ; l'assistant répond uniquement
à partir des documents internes fournis, cite ses sources (document + page),
et dit « je ne sais pas » quand la réponse n'est pas dans les documents.

## État actuel

- [x] Étape 1 — Chargement de documents texte/Markdown et découpage en chunks
      avec chevauchement, en gardant la source et la page de chaque chunk.
- [x] Étape 2 — Extraction PDF avec numéros de page (pypdf), embeddings
      multilingues en local (paraphrase-multilingual-MiniLM-L12-v2 via
      fastembed/ONNX, 384 dimensions) et index vectoriel local (numpy,
      similarité cosinus, sauvegarde disque).
- [x] Étape 3 — Recherche sémantique top-k en ligne de commande
      (`scripts/search.py`), avec rang, score cosinus, citation et extrait.
- [x] Étape 4 — Génération de réponse avec citations et refus hors corpus
      (`scripts/ask.py`) : le refus est décidé avant toute génération, sur
      un seuil de score (d'abord provisoire à 0,20, calibré à 0,36 à
      l'étape 6) ; la
      réponse par défaut est extractive (phrases exactes des documents,
      citées, zéro hallucination, sans clé API) et un prompt strict
      (`build_prompt`) prépare le branchement d'un LLM sur la même interface.
- [x] Étape 5 — API FastAPI (`POST /ask`, `GET /health`, doc interactive
      sur `/docs`) et interface de chat servie à la racine
      (`scripts/serve.py`) : réponse citée, passages retenus affichés avec
      leurs scores, refus motivé (meilleur score vs seuil). L'API réutilise
      la même chaîne que le CLI, sans logique dupliquée.
- [x] Étape 6 — Évaluation sur 40 questions étiquetées (32 dans le corpus,
      8 hors corpus) et calibration du seuil de refus : corpus élargi à 17
      documents fictifs (18 chunks), hit@1 78,1 %, hit@5 100 %, MRR 0,872,
      F1 du refus 0,545 au seuil provisoire 0,20 puis 0,769 au seuil calibré
      0,36. Rapport complet et limites dans `docs/evaluation.md`.
- [ ] Étape 7 — Docker Compose et déploiement.

## Essayer

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/make_sample_pdf.py   # PDF de démo (2 pages)
PYTHONPATH=src .venv/bin/python scripts/build_index.py
PYTHONPATH=src .venv/bin/python scripts/search.py --k 3 "Combien de jours de congés payés ai-je par an ?"
PYTHONPATH=src .venv/bin/python scripts/ask.py "Combien de jours de congés payés ai-je par an ?"
PYTHONPATH=src .venv/bin/python scripts/ask.py "Quelle est la capitale du Japon ?"  # hors corpus : refus
PYTHONPATH=src .venv/bin/python scripts/serve.py   # chat sur http://127.0.0.1:8000, doc API sur /docs
PYTHONPATH=src .venv/bin/python scripts/evaluate.py   # métriques sur les 40 questions étiquetées
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

Le premier lancement télécharge le modèle d'embeddings (mise en cache
locale). Les tests, eux, n'en ont pas besoin : ils utilisent une baseline
lexicale déterministe (`HashingEmbedder`).

## Principe

Le corpus de démonstration est synthétique (17 documents de procédures
d'une entreprise fictive : congés, télétravail, mutuelle, sécurité…) :
aucune donnée confidentielle. Chaque choix technique et son résultat mesuré
sont notés dans `docs/journal.md`, et l'évaluation complète dans
`docs/evaluation.md`.
