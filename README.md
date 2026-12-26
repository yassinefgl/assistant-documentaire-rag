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
(métriques sur les 80 questions étiquetées : 40 de calibration, 40 de test). Le premier lancement sans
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
  → décision de refus AVANT        refusal.py     (refus : meilleur score
    génération                                    ≥ 0,36 calibré ; contexte
                                                  donné au générateur ≥ 0,20,
                                                  seuils découplés)
  → génération citée               generation.py  (extractive par défaut ;
                                                   prompt strict prêt pour
                                                   brancher un LLM)
  → API + chat                     api.py         (FastAPI, sources et
                                                   scores affichés)
évaluation                         evaluation.py  (80 questions : 40 calibration
                                                   + 40 test jamais réglées dessus)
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
- **Refus décidé avant la génération**, sur le meilleur score de
  recherche, avec un seuil calibré sur des questions étiquetées (pas
  choisi au feeling). Si le seuil n'est pas atteint, le générateur n'est
  pas appelé du tout : un modèle ne peut pas halluciner une réponse qu'on
  ne lui demande pas.
- **Seuils de refus et de contexte découplés** (phase 2, étape 2) : le
  refus compare le meilleur score à 0,36 ; une fois le refus passé, les
  passages dès 0,20 sont donnés au générateur. Avant, le même seuil 0,36
  filtrait aussi le contexte et écartait le bon document classé 2e
  (budget formation à 0,325, conjoint à la mutuelle à 0,254). Balayage
  mesuré : plateau de 0,25 à 0 pour les réponses exactes, 0,20 gardé
  pour la marge et pour ne pas donner tout le top-k à un futur LLM.
- **Génération extractive par défaut** : les phrases exactes des
  documents, citées telles quelles — zéro hallucination possible, aucun
  coût, pas de clé API ; en échange une réponse moins fluide qu'un LLM.
  Les citations sont ajoutées par le code à partir des passages
  réellement utilisés, pas écrites par le générateur. `build_prompt`
  prépare le branchement d'un LLM sur la même interface, avec un prompt
  strict ; le choix du fournisseur (API hébergée vs modèle local) est
  une décision coût/confidentialité explicite, pas encore prise.
- **Transparence** : l'API expose `refused`, `best_score`, `threshold`
  et `context_threshold`, et l'interface affiche les passages retenus
  avec leurs scores. En cas de refus, les sources sont vides, pour ne
  pas laisser croire que des passages hors sujet fondent la réponse.
- **Docker** : image `python:3.12-slim`, utilisateur non-root, modèle et
  index embarqués au build (démarrage rapide, hors ligne ; image plus
  lourde en échange). Pour un vrai déploiement on séparerait image
  applicative légère et modèle/index en volume.

## Résultats mesurés (phase 2, étape 3, 2026-12-26)

Jeu élargi à 80 questions étiquetées, calibration et mesure séparées :
les 40 questions d'origine (32 dans le corpus, 8 hors corpus) sont le jeu
de **calibration** — c'est sur elles que les seuils refus 0,36 / contexte
0,20 ont été réglés. 40 nouvelles questions (32 dans le corpus, 8 hors
corpus, toutes des pièges proches du sujet : congés de déménagement,
prime de Noël, télétravail depuis l'étranger, cantine…) forment le jeu
de **test**, mesuré aux seuils gelés, sans aucun réglage dessus. Corpus
fictif de 18 chunks, top-5, classement hybride. Rapport complet :
[`docs/evaluation.md`](docs/evaluation.md).

| Jeu | hit@1 | hit@5 | MRR | F1 refus | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|
| Calibration (réglage) | 78,1 % | 100 % | 0,883 | 0,769 | 90,6 % | 96,9 % |
| **Test (mesure honnête)** | **93,8 %** | **96,9 %** | **0,944** | **0,200** | **75,0 %** | **90,6 %** |

Lecture honnête, en deux moitiés. La recherche tient : sur des questions
jamais vues, le bon document est premier dans 30 cas sur 32 (les questions
de test reprennent plus souvent les mots des documents, ce qui aide BM25 ;
une question, le verrouillage automatique du poste, sort même du top-5).
Le refus, lui, s'effondre : 7 des 8 pièges proches du sujet reçoivent une
réponse à tort (déménagement 0,630, télétravail depuis l'étranger 0,600,
cantine 0,554…), et 1 question valide est refusée à tort (parking vélo,
0,327). Deux causes à ne pas confondre : le jeu de test est plus dur côté
hors corpus (8 pièges sur 8, contre 4 questions absurdes faciles sur 8 en
calibration), et surtout un seuil sur le score cosinus ne distingue pas
« proche du sujet » de « la réponse est dans le document » — c'était déjà
le cas connu « mariage » (0,548), le test montre que c'est la règle, pas
l'exception. Aucun seuil n'a été retouché après cette mesure : régler sur
le test détruirait le seul chiffre honnête du projet. La suite logique
serait un contrôle de répondabilité par modèle, à mesurer comme une
brique à part.

Historique phase 2, étape 1 (2026-12-24) : hybride BM25 + sémantique
contre sémantique seule, même seuil couplé 0,36 — hit@1 78,1 % dans les
deux cas, MRR 0,872 → 0,883, F1 refus 0,769, réponses exactes 84,4 %.
Historique étape 6 (2026-12-22) : refus F1 0,545 au seuil provisoire
0,20, puis 0,769 au seuil calibré 0,36 (3 réponses à tort restantes,
0 refus à tort).

## Limites honnêtes

- Calibration et mesure sont séparées depuis l'étape 3, mais les
  questions de test sont écrites par l'auteur à partir du même corpus
  fictif, pas par de vrais utilisateurs, et elles sont plus dures côté
  hors corpus (8 pièges proches du sujet sur 8). Le F1 de refus mesuré
  sur le test (0,200) est le chiffre à citer, pas le 0,769 de calibration.
- Un seuil sur le score seul ne distingue pas « proche du sujet » de
  « la réponse est dans le document » : « congés pour mon mariage »
  (0,548) reçoit une réponse citée mais à côté, et sur le jeu de test
  7 pièges sur 8 passent le seuil (jusqu'à 0,630 pour le déménagement). Un contrôle lexical de
  répondabilité (part des mots de la question présents dans les passages
  gardés) a été mesuré le 2026-12-25 et écarté : il attraperait
  « salaire moyen » et « cours de l'action » (1 mot sur 5 présent) mais
  refuserait aussi des questions valides (anglais 0/5, visiteur 1/6), et
  ne verrait pas « mariage » (3/3, le mot existe dans mutuelle-sante.md).
  Un vrai contrôle demanderait un modèle de répondabilité/entailment,
  pas un comptage de mots.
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
- [x] Étape 2 — Qualité du refus et du contexte : seuils découplés
  (refus 0,36, contexte 0,20), réponses exactes 84,4 % → 90,6 %,
  citations 90,6 % → 96,9 %, refus inchangé ; contrôle lexical de
  répondabilité mesuré et écarté (voir limites).
- [x] Étape 3 — Évaluation plus solide : jeu élargi à 80 questions,
  calibration (40) et test (40) séparés, seuils gelés mesurés sur le test
  (hit@1 93,8 %, MRR 0,944, mais F1 refus 0,200 : le seuil seul ne suffit
  pas contre les pièges proches du sujet).

Chaque étape, ses mesures et ce qu'il faut savoir défendre en entretien
sont notés dans [`docs/journal.md`](docs/journal.md). 70 tests unitaires,
verts, sans téléchargement de modèle :

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Suite possible (à mesurer, pas à supposer)

Contrôle de répondabilité par modèle pour les pièges proches du sujet
(le défaut mesuré à l'étape 3), puis — seulement après choix explicite —
fine-tuning des embeddings sur des paires question/document, agent IA
réutilisant la brique RAG, ou dashboard Power BI. Tout nouveau réglage
devra se calibrer sur le jeu de calibration et se mesurer sur le test,
ou sur un nouveau jeu de test si celui-ci a servi à décider. Branchement d'un LLM sur `build_prompt` reste
possible. Chaque amélioration se juge sur le jeu d'évaluation,
avant/après.
