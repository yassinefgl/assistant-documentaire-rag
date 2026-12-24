# Assistant documentaire d'entreprise (RAG)

Projet personnel de Yassine Elfoughali, construit en un sprint d'une
semaine (17–23 décembre 2026), une brique testée par jour, puis amélioré
en « phase 2 » : chaque amélioration est jugée avant/après sur le jeu
d'évaluation, chiffres mesurés uniquement.

Un employé pose une question en langage naturel ; l'assistant répond
uniquement à partir des documents internes fournis, cite ses sources
(document + page), et dit « je ne sais pas » quand la réponse n'est pas
dans les documents. Le corpus de démonstration est synthétique
(17 documents de procédures d'une entreprise fictive : congés,
télétravail, mutuelle, sécurité…) : aucune donnée réelle.

## Lancer la démo

Avec Docker (le modèle d'embeddings et l'index sont préparés pendant le
build, le conteneur démarre sans réseau) :

```bash
docker compose up --build
# chat : http://127.0.0.1:8000   doc API interactive : /docs
```

Sans Docker :

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/make_sample_pdf.py   # PDF de démo (2 pages)
PYTHONPATH=src .venv/bin/python scripts/build_index.py
PYTHONPATH=src .venv/bin/python scripts/serve.py   # chat sur http://127.0.0.1:8000
```

Autres entrées : `scripts/search.py` (recherche top-k avec scores),
`scripts/ask.py` (réponse citée ou refus), `scripts/evaluate.py`
(métriques sur les 40 questions étiquetées). Le premier lancement sans
Docker télécharge le modèle d'embeddings (mise en cache locale) ; les
tests n'en ont pas besoin (baseline lexicale déterministe).

Transcription réelle de la démo, y compris un cas qui échoue encore :
[`docs/demo.md`](docs/demo.md).

## Architecture

```
documents (.md/.txt/.pdf)
  → chargement par page            documents.py   (pypdf, numéros de page)
  → chunks de 180 mots,            documents.py   (chevauchement 30 mots,
    chevauchement, source+page                    citation gardée)
  → embeddings multilingues        embeddings.py  (MiniLM-L12-v2, 384 dim,
    en local                                      fastembed/ONNX)
  → index vectoriel local          index.py       (numpy, cosinus exact,
                                                   sauvegarde disque)
question
  → recherche hybride top-k        retrieval.py   (sémantique cosinus +
                                                   lexical BM25, fusionnés
                                                   par Reciprocal Rank Fusion)
  → décision de refus AVANT        refusal.py     (seuil calibré 0,36,
    génération                                    sur le score cosinus)
    génération
  → génération citée               generation.py  (extractive par défaut ;
                                                   prompt strict prêt pour
                                                   brancher un LLM)
  → API + chat                     api.py         (FastAPI, sources et
                                                   scores affichés)
évaluation                         evaluation.py  (40 questions étiquetées)
```

Une seule logique métier : le CLI, l'API et l'évaluation appellent la même
chaîne (`search_chunks` → `answer_question`), rien n'est dupliqué.

## Choix techniques (et pourquoi)

- **Embeddings locaux multilingues** (`paraphrase-multilingual-MiniLM-L12-v2`
  via fastembed/ONNX) plutôt qu'une API hébergée : gratuit, pas de GPU,
  les documents ne quittent pas la machine, et une question en anglais
  retrouve le document français. Vecteurs normalisés : la similarité
  cosinus devient un produit scalaire.
- **Index numpy exact** plutôt qu'une base vectorielle : à cette échelle
  le calcul exact est instantané et transparent. pgvector/Chroma se
  justifieraient à grande échelle, pour la persistance multi-utilisateur
  ou les droits d'accès par document.
- **Recherche hybride BM25 + sémantique** (phase 2) : les embeddings
  comprennent les reformulations mais peuvent classer devant un passage
  proche du sujet sans le terme exact ; BM25 (`bm25.py`, implémenté à la
  main : rareté des mots, saturation des occurrences, normalisation par
  la longueur) ne comprend rien mais ne rate aucun sigle, nom propre ou
  montant. Les deux classements sont fusionnés par Reciprocal Rank
  Fusion (rangs, pas scores : un cosinus et un score BM25 ne sont pas
  comparables, et RRF n'a aucun poids à régler). Le seuil de refus
  continue de comparer le score cosinus, seul score calibré.
- **Refus décidé avant la génération**, sur le score de recherche, avec
  un seuil calibré sur des questions étiquetées (pas choisi au feeling).
  Si le seuil n'est pas atteint, le générateur n'est pas appelé du tout :
  un modèle ne peut pas halluciner une réponse qu'on ne lui demande pas.
- **Génération extractive par défaut** : les phrases exactes des
  documents, citées telles quelles — zéro hallucination possible, aucun
  coût, pas de clé API ; en échange une réponse moins fluide qu'un LLM.
  Les citations sont ajoutées par le code à partir des passages
  réellement utilisés, pas écrites par le générateur. `build_prompt`
  prépare le branchement d'un LLM sur la même interface, avec un prompt
  strict ; le choix du fournisseur (API hébergée vs modèle local) est
  une décision coût/confidentialité explicite, pas encore prise.
- **Transparence** : l'API expose `refused`, `best_score` et `threshold`,
  et l'interface affiche les passages retenus avec leurs scores. En cas
  de refus, les sources sont vides, pour ne pas laisser croire que des
  passages hors sujet fondent la réponse.
- **Docker** : image `python:3.12-slim`, utilisateur non-root, modèle et
  index embarqués au build (démarrage rapide, hors ligne ; image plus
  lourde en échange). Pour un vrai déploiement on séparerait image
  applicative légère et modèle/index en volume.

## Résultats mesurés (phase 2, étape 1, 2026-12-24)

40 questions étiquetées (32 dans le corpus dont 1 en anglais, 8 hors
corpus dont des pièges proches du sujet), corpus de 18 chunks, top-5,
seuil de refus 0,36 dans les deux cas. Rapport complet :
[`docs/evaluation.md`](docs/evaluation.md).

| Classement | hit@1 | hit@5 | MRR | F1 refus | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|
| Sémantique seule | 78,1 % | 100 % | 0,872 | 0,769 | 84,4 % | 90,6 % |
| Hybride BM25 + sémantique | 78,1 % | 100 % | **0,883** | 0,769 | 84,4 % | 90,6 % |

Lecture honnête : sur ce petit jeu, le gain est faible — MRR +0,011,
hit@1 inchangé (3 questions mieux classées, dont « avance avant un
déplacement professionnel » du rang 3 au rang 1 grâce aux mots exacts ;
2 questions dégradées du rang 1 au rang 2, où des mots communs tirent
un autre document devant). Aucune métrique ne baisse, le refus est
inchangé, et les cas que BM25 protège en production (sigles, montants,
noms propres exacts) sont peu représentés dans ces 40 questions.
Régler un poids de fusion sur ce jeu serait du sur-apprentissage :
l'hybride est gardé tel quel, à rejuger sur le jeu élargi de la phase 2.

Historique (étape 6, 2026-12-22) : refus F1 0,545 au seuil provisoire
0,20, puis 0,769 au seuil calibré 0,36 (3 réponses à tort restantes,
0 refus à tort) ; réponses exactes 90,6 % au seuil 0,20 contre 84,4 %
au seuil calibré, car le même seuil filtre aussi le contexte du
générateur.

## Limites honnêtes

- Le seuil est calibré sur le même jeu qui le mesure : le F1 calibré est
  optimiste, et la marge est mince (0,351 hors corpus vs 0,364 valide).
  Suite : jeu plus grand issu de vraies questions, jeu de test jamais
  touché pendant la calibration.
- Un seuil sur le score seul ne distingue pas « proche du sujet » de
  « la réponse est dans le document » : « congés pour mon mariage »
  (0,548) reçoit une réponse citée mais à côté. Il faudrait un contrôle
  de répondabilité au-delà du score.
- Génération extractive : fidèle mais parfois maladroite (phrase voisine
  incluse, pas de reformulation ni de synthèse multi-documents).
- PDF scannés sans texte : pages vides, il faudrait de l'OCR (hors MVP).
  Pas de gestion des droits d'accès par document, pas d'authentification.
- Corpus de démo petit et fictif : les métriques montrent que la chaîne
  fonctionne et où elle casse, pas une performance en production.
- BM25 maison : normalisation légère (accents, casse, pluriel simple),
  pas de vrai stemmer (« remboursement » ≠ « remboursé »), aucune aide
  pour une question en anglais sur un corpus français (le bon document
  y reste 4e, porté par la seule sémantique). L'index BM25 est
  reconstruit à chaque question : instantané sur 18 chunks, à
  précalculer à l'indexation à grande échelle.

## Étapes du sprint

- [x] Étape 1 — Chargement texte/Markdown, chunking avec chevauchement.
- [x] Étape 2 — Extraction PDF avec pages, embeddings multilingues, index local.
- [x] Étape 3 — Recherche sémantique top-k en CLI, avec scores.
- [x] Étape 4 — Réponse citée, refus hors corpus avant génération.
- [x] Étape 5 — API FastAPI et interface de chat, sources affichées.
- [x] Étape 6 — Évaluation sur 40 questions, calibration du seuil.
- [x] Étape 7 — Docker Compose, README final, démo documentée.

Phase 2 (améliorations mesurées, une brique par jour) :

- [x] Étape 1 — Recherche hybride BM25 + sémantique (fusion RRF),
  comparée avant/après sur les 40 questions (MRR 0,872 → 0,883).
- [ ] Étape 2 — Qualité du refus et du contexte (découplage des seuils,
  contrôle de répondabilité pour les pièges proches du sujet).
- [ ] Étape 3 — Évaluation plus solide (jeu élargi, calibration et
  mesure séparées).

Chaque étape, ses mesures et ce qu'il faut savoir défendre en entretien
sont notés dans [`docs/journal.md`](docs/journal.md). 62 tests unitaires,
verts, sans téléchargement de modèle :

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Suite possible (à mesurer, pas à supposer)

Découplage du seuil de refus et du filtrage du contexte, contrôle de
répondabilité pour les pièges proches du sujet, évaluation sur un jeu
élargi avec calibration et mesure séparées, puis — seulement après
choix explicite — fine-tuning des embeddings sur des paires
question/document, agent IA réutilisant la brique RAG, ou dashboard
Power BI. Branchement d'un LLM sur `build_prompt` reste possible.
Chaque amélioration se juge sur le jeu d'évaluation, avant/après.
