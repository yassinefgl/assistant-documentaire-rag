# Assistant documentaire d'entreprise (RAG)

Projet personnel de Yassine Elfoughali, construit en un sprint d'une
semaine (17–23 décembre 2026), une brique testée par jour, puis amélioré
en « phase 2 » puis « phase 3 » : chaque amélioration est jugée
avant/après sur le jeu d'évaluation, chiffres mesurés uniquement.

Un employé pose une question en langage naturel ; l'assistant répond
uniquement à partir des documents internes fournis, cite ses sources
(document + page), et dit « je ne sais pas » quand la réponse n'est pas
dans les documents. Le corpus de démonstration est synthétique
(17 documents de procédures d'une entreprise fictive : congés,
télétravail, mutuelle, sécurité…) : aucune donnée réelle.

## Lancer la démo

Avec Docker (les modèles — embeddings et cross-encoder de
répondabilité — et l'index sont préparés pendant le build, le conteneur
démarre sans réseau) :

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
Docker télécharge les modèles (embeddings, puis le cross-encoder de
répondabilité et de reranking ~0,57 Go, activés par défaut depuis la
phase 3 ; `--no-answerability --no-rerank` sur `ask.py`/`serve.py`
revient à l'ancien gate cosinus et au top-5 hybride direct, sans le
télécharger) ; les tests n'en ont pas besoin (baseline lexicale et faux
scorer déterministes).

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
  → recherche hybride candidats    retrieval.py   (sémantique cosinus +
                                                   lexical BM25, fusionnés
                                                   par Reciprocal Rank Fusion,
                                                   top-10 candidats)
  → reranking top-k                reranking.py   (phase 3, étape 5 : le
                                                   même cross-encoder relit
                                                   chaque candidat avec la
                                                   question, top-5 final)
  → décision de refus AVANT        answerability.py (phase 3 : cross-encoder
    génération                                    multilingue local lit
                                                  question+passage ensemble,
                                                  meilleur score ≥ −3,443
                                                  calibré ; vérification
                                                  phrase optionnelle étape 6,
                                                  désactivée par défaut ;
                                                  ancien gate cosinus ≥ 0,36
                                                  dans refusal.py, contexte
                                                  donné au générateur ≥ 0,20)
  → génération citée               generation.py  (extractive par défaut ;
                                                   prompt strict prêt pour
                                                   brancher un LLM)
  → versions contradictoires       conflicts.py   (même document, plusieurs
    signalées                                     versions dans les sources :
                                                   avertissement explicite,
                                                   pas de choix silencieux)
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
- **Refus décidé avant la génération**, avec un seuil calibré sur des
  questions étiquetées (pas choisi au feeling). Si le seuil n'est pas
  atteint, le générateur n'est pas appelé du tout : un modèle ne peut
  pas halluciner une réponse qu'on ne lui demande pas.
- **Reranking par cross-encoder** (phase 3, étape 5) : la recherche
  hybride récupère d'abord 10 candidats (reclasser seulement le top-5
  ne peut pas faire revenir un document absent du top-5 — c'était le
  cas mesuré du verrouillage automatique du poste), puis le même
  cross-encoder local relit chaque paire (question, candidat) et garde
  les 5 meilleurs. Les scores sont réutilisés par le gate de
  répondabilité : un seul passage du modèle, sur les candidats, au
  lieu de deux. Nombre de candidats fixé avant mesure ; activation par
  défaut selon une règle fixée avant mesure sur la calibration seule
  (voir résultats) ; `--no-rerank` revient au top-5 hybride direct.
  Coût : 10 inférences cross-encoder par question au lieu de 5.
- **Contrôle de répondabilité par modèle** (phase 3, étape 4) : le
  seuil cosinus mesurait la proximité de sujet, pas la présence de la
  réponse (7 pièges sur 8 répondus à tort sur le test). Un cross-encoder
  multilingue local (`BAAI/bge-reranker-v2-m3-int8`, ONNX INT8 via
  fastembed, ~0,57 Go, Apache-2.0) lit maintenant la question et chaque
  passage récupéré *ensemble* et note chaque paire ; on répond seulement
  si le meilleur score atteint −3,443, seuil calibré sur le jeu de
  calibration uniquement. Recherche, contexte (cosinus ≥ 0,20) et
  génération inchangés : seule la décision de refus change de base.
  Score de pertinence apprise (famille reranking), pas une preuve
  logique que la réponse est dans le passage. Activé par défaut dans le
  CLI et le serveur selon une règle fixée avant la mesure (voir
  résultats) ; `--no-answerability` revient à l'ancien gate cosinus,
  et `answer_question` sans scorer injecté garde l'ancien comportement.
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
- **Versions contradictoires signalées, pas tranchées** (2026-12-28,
  suite à une question de gouvernance documentaire) : expérience sur un
  corpus séparé du jeu d'évaluation figé
  (`data/experiments/versions-contradictoires/`, politique de
  télétravail fictive v1 « 2 jours/semaine » 2024-2025 contre v2
  « 3 jours/semaine » depuis 2026, métadonnées
  `Document :`/`Version :`/`Validité :` dans les documents ;
  `scripts/experiment_versions.py`). Avant : à « Combien de jours de
  télétravail sont autorisés par semaine ? », les deux phrases
  contradictoires étaient juxtaposées et citées (cosinus 0,778 pour la
  v2, 0,775 pour la v1), sans avertissement. Après (`conflicts.py`) :
  si les passages gardés contiennent plusieurs versions du même
  identifiant de document, la réponse commence par un avertissement
  explicite citant chaque version et sa validité, avant les phrases
  extraites ; l'API expose `version_conflicts`. On signale, on ne
  choisit pas silencieusement ; la vraie correction reste en amont
  (ne garder que la version en vigueur, ou filtrer par validité à
  l'indexation). Corpus d'évaluation et métriques inchangés.
- **Transparence** : l'API expose `refused`, `best_score`, `threshold`,
  `context_threshold` et, quand le gate répondabilité décide,
  `answerability_score` / `answerability_threshold` ; l'interface motive
  le refus avec le gate qui a réellement décidé et affiche les passages
  retenus avec leurs scores. En cas de refus, les sources sont vides,
  pour ne pas laisser croire que des passages hors sujet fondent la
  réponse.
- **Docker** : image `python:3.12-slim`, utilisateur non-root, modèle et
  index embarqués au build (démarrage rapide, hors ligne ; image plus
  lourde en échange). Pour un vrai déploiement on séparerait image
  applicative légère et modèle/index en volume.

## Résultats mesurés (phase 3, étapes 4-7 ; historique phase 2 ci-dessous)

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

Phase 3, étape 4 (2026-12-27) : contrôle de répondabilité par modèle,
jugé avant/après à recherche, contexte et génération inchangés. Seuil
cross-encoder calibré sur la calibration uniquement (balayage, optimum
F1, candidat médian arrondi : −3,443), gelé, puis mesuré sur le test.
Règle d'activation fixée avant la mesure : activer par défaut seulement
si le F1 du refus sur la calibration est strictement meilleur que
l'ancien (0,769) sans plus de refus à tort que l'ancien (0) — remplie
(1,000 et 0), donc gate activé par défaut dans le CLI et le serveur.

| Jeu et gate | Précision refus | Rappel refus | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|
| Calibration, ancien gate cosinus | 100 % | 62,5 % | 0,769 | 3 | 0 | 90,6 % | 96,9 % |
| Calibration, nouveau gate | 100 % | 100 % | 1,000 | 0 | 0 | 90,6 % | 96,9 % |
| Test, ancien gate cosinus | 50,0 % | 12,5 % | 0,200 | 7 | 1 | 75,0 % | 90,6 % |
| **Test, nouveau gate** | **85,7 %** | **75,0 %** | **0,800** | **2** | **1** | **78,1 %** | **93,8 %** |

Lecture honnête : le nouveau gate refuse 6 des 8 pièges du test (dont
cantine −3,823, prime de Noël, crèche, voiture de fonction) et accepte
la question valide que le cosinus refusait (parking vélo, cosinus 0,327
mais répondabilité 1,178) ; le cas historique « congés pour mon
mariage » (cosinus 0,548) est enfin refusé (−3,562 < −3,443, de peu).
Restent 2 réponses à tort — déménagement (−2,675) et télétravail depuis
l'étranger (−2,325), les pièges les plus proches d'un vrai sujet du
corpus — et 1 refus à tort, le verrouillage automatique du poste
(−4,961), dont le bon document n'était de toute façon pas dans le top-5
récupéré : le gate ne peut pas valider un passage absent. La marge de
calibration est mince (pire valide −3,324, meilleur piège −3,562) et le
jeu de test avait déjà motivé le choix de cette brique : il n'est plus
vierge pour le choix d'architecture, même si le seuil n'y a pas été
réglé. Détail par question dans [`docs/evaluation.md`](docs/evaluation.md).

Phase 3, étape 5 (2026-12-29) : reranking par cross-encoder, jugé
avant/après à gate, seuil gelé −3,443, contexte et génération
inchangés. Candidats hybrides top-10 reclassés, top-5 final ; nombre
de candidats fixé avant mesure. Règle d'activation fixée avant la
mesure, sur la calibration seule : MRR strictement meilleur, sans
baisse de hit@5 ni du F1 du refus, sans refus à tort supplémentaire —
remplie (MRR 0,883 → 1,000, hit@5 100 %, F1 1,000, 0 refus à tort),
donc reranking activé par défaut dans le CLI et le serveur.

| Jeu et chaîne | hit@1 | hit@5 | MRR | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|---|
| Calibration, sans reranking | 78,1 % | 100 % | 0,883 | 1,000 | 0 | 0 | 90,6 % | 96,9 % |
| Calibration, avec reranking | 100 % | 100 % | 1,000 | 1,000 | 0 | 0 | 93,8 % | 100 % |
| Test, sans reranking | 93,8 % | 96,9 % | 0,944 | 0,800 | 2 | 1 | 78,1 % | 93,8 % |
| **Test, avec reranking** | **100 %** | **100 %** | **1,000** | **0,857** | **2** | **0** | **81,2 %** | **96,9 %** |

Lecture honnête : le bon document est premier pour les 64 questions
valides des deux jeux, y compris le verrouillage du poste (hors top-5
avant, rang 1 après, enfin répondu et cité ; vérifié en CLI) et la
question en anglais de la calibration (rang 4 → 1). Le F1 du refus du
test monte à 0,857 uniquement parce que ce refus à tort disparaît :
les 2 réponses à tort (déménagement, télétravail depuis l'étranger)
sont inchangées, le reranking ne corrige pas le gate. Et un classement
parfait ne donne pas des réponses parfaites : 81,2 % de réponses
exactes sur le test, la génération extractive reste le maillon faible.
Surtout, ces chiffres parfaits sont à citer avec leur limite : corpus
fictif de 18 chunks, donc 10 candidats couvrent plus de la moitié du
corpus, et questions écrites par l'auteur — en production, sur des
milliers de documents, on récupérerait 50 à 100 candidats et le gain
serait plus modeste. Détail par question dans
[`docs/evaluation.md`](docs/evaluation.md).

Phase 3, étape 6 (2026-12-30) : vérification phrase par phrase,
jugée avant/après à chaîne inchangée. Le même cross-encoder note
chaque phrase des passages récupérés ; on répond seulement si la
meilleure phrase atteint le seuil calibré −0,899 en plus du gate
passage. Règle d'activation fixée sur la calibration seule, avant de
mesurer le test : marge de séparation de calibration au moins aussi
large que celle du gate passage (0,240) et F1 de calibration parfait.
Marge mesurée : 0,005 seulement (pire valide −0,897, meilleur piège
−0,902) — règle non remplie, vérification gardée optionnelle et
désactivée par défaut (`--sentence-gate`).

| Jeu et chaîne | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|
| Calibration, sans vérification phrase | 1,000 | 0 | 0 | 93,8 % | 100 % |
| Calibration, avec vérification phrase | 1,000 | 0 | 0 | 93,8 % | 100 % |
| Test, sans vérification phrase | 0,857 | 2 | 0 | 81,2 % | 96,9 % |
| **Test, avec vérification phrase** | **0,800** | **0** | **4** | **75,0 %** | **84,4 %** |

Lecture honnête : la vérification phrase attrape bien les 2 pièges
restants (meilleures phrases −2,501 pour le déménagement et −3,235
pour le télétravail depuis l'étranger, très sous le seuil −0,899 ;
vérifié en CLI), mais elle refuse aussi 4 questions valides du test :
le F1 du refus baisse (0,857 → 0,800) et les réponses exactes aussi.
Un score de pertinence phrase par phrase ne distingue toujours pas
« la phrase répond à l'aspect précis » de « la phrase est formulée
autrement » ; avec une marge de calibration quasi nulle, activer
serait régler sur le test. La brique reste dans le code, mesurée et
désactivée : c'est un résultat négatif assumé, pas un gain. Deux
autres pistes ont été mesurées sur la calibration et écartées le même
jour : couverture sémantique mot à mot (similarités absurdes sur mots
isolés) et entailment NLI multilingue (recouvrement valides/pièges).
Détail dans [`docs/evaluation.md`](docs/evaluation.md).

Phase 3, étape 7 (2026-12-31) : nouveau jeu de test vierge et plus dur,
mesuré une fois, sans aucun réglage. 40 questions écrites le jour même en
reformulations et scénarios du quotidien (dont 2 en anglais, aucune
reprise des jeux calibration/test v1), 32 dans le corpus et 8 pièges
nouveaux (congés décès, RTT, congé sans solde, lunettes, prime
d'ancienneté…), figées avant la première mesure (SHA-256 dans le
rapport). Chaîne par défaut inchangée : hybride top-10, reranking, gate
au seuil gelé −3,443, contexte 0,20, vérification phrase désactivée.
Rapport complet : [`docs/evaluation-test-v2.md`](docs/evaluation-test-v2.md),
reproductible avec `scripts/evaluate_holdout.py`.

| Jeu | hit@1 | hit@5 | MRR | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|---|
| Test v1 (étape 5, formulations directes) | 100 % | 100 % | 1,000 | 0,857 | 2 | 0 | 81,2 % | 96,9 % |
| **Test v2 vierge (reformulations/scénarios)** | **96,9 %** | **100 %** | **0,984** | **0,435** | **3** | **10** | **50,0 %** | **65,6 %** |

Lecture honnête : la recherche généralise (bon document premier 31 fois
sur 32, toujours dans le top-5), mais le gate de répondabilité, calibré
sur des questions directes, casse sur des formulations indirectes :
10 questions valides sur 32 sont refusées à tort (verrouillage de session
−8,747, vacances non prises −5,313, lien suspect −5,138…) alors que leur
bon document est classé premier, et 3 pièges passent encore (congés
décès −1,597, RTT −1,127, prime d'ancienneté −3,120). Le score
cross-encoder récompense la ressemblance de formulation question/passage,
pas seulement la présence de la réponse. Aucun seuil n'a été retouché
après cette mesure : le jeu v2 vient de servir, il n'est plus vierge
pour régler quoi que ce soit. La suite honnête serait un jeu de
calibration beaucoup plus grand et varié en formulations (ou un juge qui
raisonne), mesuré ensuite sur un nouveau jeu vierge — pas un nouveau
seuil choisi en regardant ces 40 questions.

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
  hors corpus (8 pièges proches du sujet sur 8). Depuis la phase 3, le
  test avait en plus motivé le choix du contrôle de répondabilité : il
  n'est plus vierge pour le choix d'architecture, même si le seuil
  −3,443 n'y a pas été réglé. Le F1 de refus à citer est celui du test
  avec le nouveau gate (0,800), pas le 1,000 de calibration.
- Le contrôle de répondabilité par modèle (phase 3) réduit le défaut
  sans l'effacer : 2 pièges du test passent encore (déménagement,
  télétravail depuis l'étranger, inchangés par le reranking), la marge
  de calibration du seuil est mince (0,24 entre pire valide et meilleur
  piège), et le score est une pertinence apprise, pas une preuve
  d'entailment.
- Vérification phrase par phrase (phase 3, étape 6) : mesurée et
  désactivée par défaut. Elle attrape les 2 pièges restants du test
  mais refuse 4 questions valides (F1 du refus 0,857 → 0,800) et sa
  marge de calibration est quasi nulle (0,005 contre 0,240 pour le
  gate passage) ; `--sentence-gate` permet de l'essayer. Les 2 pièges
  restent donc répondus à tort dans la chaîne par défaut.
- Jeu vierge v2 (étape 7) : sur des reformulations/scénarios jamais
  vus, le gate refuse 10 questions valides sur 32 et laisse passer
  3 pièges sur 8 (F1 du refus 0,435, réponses exactes 50,0 %), alors
  que la recherche classe le bon document premier 31 fois sur 32. Les
  chiffres des étapes 4-5 valent pour des formulations directes
  proches des documents ; ils ne se généralisent pas tels quels à des
  questions du quotidien. Aucun paramètre n'a été réglé sur le v2.
- Reranking (phase 3, étape 5) : hit@1/MRR parfaits sur les deux jeux,
  mais 10 candidats sur un corpus fictif de 18 chunks couvrent plus de
  la moitié du corpus — l'effet est plus facile ici qu'en production.
  Le meilleur score du gate devient un max sur 10 candidats : il ne
  peut pas baisser, mais un passage piège classé 6e-10e par l'hybride
  pourrait en théorie valider une réponse à tort (non observé ici :
  réponses à tort inchangées). Coût : 10 inférences cross-encoder par
  question au lieu de 5 ; `--no-rerank` permet de comparer. Le contrôle lexical
  mesuré le 2026-12-25 reste écarté pour les raisons notées au journal
  (il refusait des questions valides reformulées et ne voyait pas
  « mariage »). Coût assumé : un deuxième modèle local (~0,57 Go) et une
  inférence cross-encoder par passage récupéré, là où le seuil cosinus
  était gratuit ; `--no-answerability` permet de comparer ou de s'en
  passer.
- Détection de versions contradictoires : elle repose sur les
  métadonnées `Document :`/`Version :` écrites dans les documents, pas
  sur une compréhension logique du contenu. Sans métadonnées, ou entre
  documents d'identifiants différents, le conflit n'est pas vu ; et
  signaler n'est pas résoudre.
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

Phase 3 :

- [x] Étape 4 — Contrôle de répondabilité par modèle : cross-encoder
  multilingue local, seuil −3,443 calibré sur la calibration, F1 du
  refus sur le test 0,200 → 0,800 (2 réponses à tort restantes, 1 refus
  à tort), activé par défaut selon la règle fixée avant mesure.

- [x] 2026-12-28 — Versions contradictoires d'un même document signalées
  (`conflicts.py`, expérience sur corpus séparé, métriques d'évaluation
  inchangées).
- [x] Étape 5 — Reranking par cross-encoder : candidats hybrides
  top-10 reclassés, top-5 final, même gate au seuil gelé ; hit@1 du
  test 93,8 % → 100 %, MRR 0,944 → 1,000, F1 du refus 0,800 → 0,857
  (refus à tort du verrouillage corrigé, 2 réponses à tort inchangées),
  activé par défaut selon la règle fixée avant mesure sur la
  calibration.
- [x] Étape 6 — Vérification phrase par phrase : mesurée, elle attrape
  les 2 pièges restants du test mais refuse 4 questions valides
  (F1 du refus 0,857 → 0,800) et sa marge de calibration est quasi
  nulle (0,005) ; gardée optionnelle et désactivée par défaut
  (`--sentence-gate`), selon la règle fixée avant la mesure du test.
- [x] Étape 7 — Jeu de test vierge v2 plus dur (reformulations et
  scénarios, 40 questions figées avant mesure) : recherche quasi
  parfaite (hit@1 96,9 %, MRR 0,984) mais gate fragile hors formulations
  directes (F1 du refus 0,435, 10 refus à tort, 3 réponses à tort,
  réponses exactes 50,0 %). Aucun réglage après mesure.

Chaque étape, ses mesures et ce qu'il faut savoir défendre en entretien
sont notés dans [`docs/journal.md`](docs/journal.md). 121 tests unitaires,
verts, sans téléchargement de modèle :

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

## Suite possible (à mesurer, pas à supposer)

Le contrôle de répondabilité (étape 4), le reranking (étape 5), la vérification phrase mesurée puis désactivée (étape 6) et le jeu vierge v2 (étape 7) sont faits. Le v2 désigne le vrai chantier : le gate casse sur les formulations indirectes (10 refus à tort) alors que la recherche tient. Suite utile, seulement après choix explicite : un jeu de calibration beaucoup plus grand et varié en formulations pour recalibrer le gate (puis mesure sur un nouveau jeu vierge), un juge LLM local comparé au cross-encoder, ou la génération. Puis — toujours après choix — fine-tuning des embeddings, agent IA réutilisant la brique RAG, ou dashboard Power BI. 
Branchement d'un LLM sur `build_prompt` reste
possible. Chaque amélioration se juge sur le jeu d'évaluation,
avant/après, seuil calibré sur la calibration uniquement.
