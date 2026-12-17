# Journal du projet

Chaque étape : ce qui a été fait, pourquoi, et ce qu'il faut savoir défendre
en entretien.

## 2026-12-17 — Étape 1 : chargement et chunking

- Structure du projet, README avec l'état d'avancement honnête.
- `documents.py` : un document devient des `Page`, chaque page est découpée
  en `Chunk` de 180 mots maximum avec 30 mots de chevauchement entre chunks
  voisins. Chaque chunk garde sa source et sa page, donc sa citation.
- Pourquoi le chevauchement : sans lui, une phrase coupée à la frontière de
  deux chunks peut devenir introuvable pour la recherche.
- Pourquoi 180/30 : point de départ raisonnable, à comparer plus tard
  (500 vs 1 000 tokens) avec les métriques d'évaluation, pas au feeling.
- Tests unitaires : découpage, chevauchement, aucun mot perdu, page vide,
  paramètres invalides, chargement Markdown.
- Corpus de démo : procédures d'entreprise fictive, aucune donnée réelle.

Prochaine étape : extraction PDF avec numéros de page.
