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

## 2026-12-18 — Étape 2 : PDF, embeddings multilingues, index vectoriel

- `load_pdf_document` (pypdf) : une `Page` par page du PDF, numérotée dès 1,
  donc les citations restent vérifiables. Limite connue : PDF scanné sans
  texte = pages vides, il faudrait de l'OCR (hors MVP). `load_document`
  choisit selon l'extension (.txt/.md/.pdf).
- `embeddings.py` : modèle ouvert multilingue
  `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) exécuté en local
  via fastembed/ONNX — pas de GPU, pas de clé API, les documents ne quittent
  pas la machine. Vecteurs normalisés : la similarité cosinus devient un
  produit scalaire. `HashingEmbedder` est une baseline lexicale
  déterministe pour les tests (mots exacts seulement, pas de sémantique).
- `index.py` : index vectoriel local numpy (chunks + matrice alignés),
  recherche top-k par cosinus, sauvegarde/chargement disque
  (`vectors.npy` + `chunks.json`). À cette échelle le calcul exact est
  instantané ; pgvector/Chroma se justifieraient à grande échelle ou pour
  les droits d'accès par document.
- Corpus de démo : `scripts/make_sample_pdf.py` génère une procédure notes
  de frais fictive de 2 pages ; `scripts/build_index.py` indexe tout
  `data/sample/` (3 chunks : congés .md + notes de frais p. 1 et 2).
- Mesuré le 2026-12-18 sur ce corpus : « Combien de jours de congés payés
  ai-je par an ? » → politique-conges.md en tête, score 0,702. La même
  question en anglais (« How many paid leave days do I get each year? »)
  retrouve le document français en tête, 0,660 : c'est l'intérêt du modèle
  multilingue. « Quel est le plafond pour un repas d'affaires ? » →
  procedure-notes-de-frais.pdf p. 2 en tête, 0,373. Les scores absolus
  varient selon la question : le seuil de refus (étape 4) devra être
  calibré sur des questions hors corpus, pas choisi au hasard.
- Tests : 13 au total, verts (extraction PDF 2 pages, citations, baseline
  déterministe/normalisée, classement de l'index, dimensions incompatibles,
  sauvegarde/chargement).

À défendre en entretien : pourquoi un modèle d'embeddings multilingue
local plutôt qu'une API (coût, confidentialité, français), pourquoi
normaliser les vecteurs, et pourquoi un index numpy suffit au MVP mais pas
à l'échelle entreprise.

Prochaine étape : recherche top-k en ligne de commande avec scores.
