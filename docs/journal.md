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

## 2026-12-19 — Étape 3 : recherche top-k en ligne de commande

- `retrieval.py` : `search_chunks` embedde la question avec le même modèle
  que les documents (indispensable : deux modèles = deux espaces de
  vecteurs incompatibles), puis retourne les k chunks les plus proches
  triés par score cosinus. `format_results` affiche rang, score, citation
  [document, p. X] et extrait tronqué.
- `scripts/search.py` : CLI (`--k`, `--index-dir`), message clair si
  l'index n'existe pas encore (lancer `build_index.py` d'abord).
- Point clé : la recherche retourne *toujours* les k passages les plus
  proches, même pour une question hors corpus. Elle ne dit jamais « je ne
  sais pas » : ce refus, basé sur un seuil de score calibré, est l'étape 4.
- Mesuré le 2026-12-19 sur le corpus de démo (3 chunks, `--k 3`) :
  « Combien de jours de congés payés ai-je par an ? » → politique-conges.md
  0,702, puis 0,397 et 0,343. « Quel est le plafond pour un repas
  d'affaires ? » → procedure-notes-de-frais.pdf p. 2 à 0,373, puis 0,208
  et 0,162. Question hors corpus « Quelle est la capitale du Japon ? » →
  meilleur score 0,078 seulement : l'écart avec les questions valides est
  net sur ces exemples, mais 3 questions ne suffisent pas pour fixer un
  seuil — il sera calibré sur le jeu d'évaluation (étape 6), pas au feeling.
- Tests : 20 au total, verts (7 nouveaux : classement et scores, k plus
  grand que l'index, question vide / k invalide rejetés, formatage avec
  citation et troncature, CLI de bout en bout, index manquant).

À défendre en entretien : pourquoi la question doit être embeddée avec le
même modèle que les documents, ce que vaut un score cosinus (et pourquoi
0,37 peut être une bonne réponse alors que 0,08 signale du hors corpus),
et pourquoi top-k seul ne suffit pas sans seuil de refus.

Prochaine étape : génération de réponse avec citations et refus hors corpus.

## 2026-12-20 — Étape 4 (début) : décision de refus hors corpus

- `refusal.py` : `decide_refusal` tranche à partir des scores de l'étape 3.
  Si aucun passage n'atteint le seuil, l'assistant refuse (« Je ne sais
  pas… ») au lieu de répondre à partir de passages hors sujet. Si au moins
  un passage passe, seuls ceux au-dessus du seuil sont gardés pour la
  génération à venir.
- Seuil par défaut 0,20, *provisoire* : placé entre les scores mesurés le
  2026-12-19 (question valide la plus faible 0,373, hors corpus 0,078),
  mais à calibrer sur le jeu d'évaluation de l'étape 6. L'arbitrage :
  seuil trop haut = on refuse de vraies questions ; trop bas = on répond
  hors corpus et on risque d'halluciner.
- Tests : 6 nouveaux (réponse au-dessus du seuil, refus hors corpus, aucun
  résultat, score exactement au seuil, seuil configurable, seuil invalide),
  26 au total.

À défendre en entretien : pourquoi le refus se décide *avant* la
génération, sur le score de recherche, et pourquoi le seuil se calibre sur
des données étiquetées plutôt qu'au feeling.

Prochaine étape : génération de réponse avec citations, en ne donnant au
modèle que les passages gardés.
