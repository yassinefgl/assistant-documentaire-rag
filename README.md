# Assistant documentaire d'entreprise (RAG)

Projet personnel de Yassine Elfoughali, en cours de construction.

Un employé pose une question en langage naturel ; l'assistant répond uniquement
à partir des documents internes fournis, cite ses sources (document + page),
et dit « je ne sais pas » quand la réponse n'est pas dans les documents.

## État actuel

- [x] Étape 1 — Chargement de documents texte/Markdown et découpage en chunks
      avec chevauchement, en gardant la source et la page de chaque chunk.
- [ ] Étape 2 — Extraction PDF avec numéros de page.
- [ ] Étape 3 — Embeddings multilingues et recherche vectorielle (top-k).
- [ ] Étape 4 — Génération de réponse avec citations et refus hors corpus.
- [ ] Étape 5 — API FastAPI et interface de chat.
- [ ] Étape 6 — Évaluation sur un jeu de questions de test.
- [ ] Étape 7 — Docker Compose et déploiement.

## Lancer les tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Principe

Le corpus de démonstration est synthétique (procédures d'une entreprise
fictive) : aucune donnée confidentielle. Chaque choix technique et son
résultat mesuré sont notés dans `docs/journal.md`.
