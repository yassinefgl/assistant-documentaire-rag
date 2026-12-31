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

## 2026-12-20 — Étape 4 (fin) : génération citée, refus avant génération

- `generation.py` : `answer_question` enchaîne refus puis génération. Si le
  seuil n'est pas atteint, le générateur n'est *pas appelé du tout* (testé
  avec un faux générateur qui enregistre ses appels) : un modèle ne peut pas
  halluciner une réponse qu'on ne lui demande pas. S'il est appelé, il ne
  reçoit que les passages au-dessus du seuil, jamais tout le top-k.
- Générateur par défaut extractif (`ExtractiveGenerator`) : il sélectionne
  les phrases exactes des documents les plus proches de la question et les
  cite telles quelles. Zéro hallucination possible, aucun coût, aucune
  donnée qui quitte la machine, pas de clé API ; en échange, réponse moins
  fluide qu'un LLM. Les citations finales sont ajoutées par le code à partir
  des passages réellement utilisés, pas écrites par le générateur.
- `build_prompt` prépare le branchement d'un LLM sur la même interface
  (`Generator`) : prompt strict « uniquement les passages, cite chaque
  affirmation [document, p. X], sinon dis je ne sais pas ». Le choix du
  fournisseur (API hébergée vs modèle local) est une décision
  coût/confidentialité explicite, pas encore prise.
- Mesuré le 2026-12-20 sur le corpus de démo (`scripts/ask.py`) :
  « Combien de jours de congés payés ai-je par an ? » → « 25 jours ouvrés
  de congés payés par an » [politique-conges.md, p. 1] ; « Quel est le
  plafond pour un repas d'affaires ? » → « remboursés jusqu'à 30 euros par
  personne » [procedure-notes-de-frais.pdf, p. 2] ; « Quelle est la capitale
  du Japon ? » → refus « Je ne sais pas… ». Au premier essai, la réponse
  congés incluait aussi des phrases des passages voisins (scores 0,397 et
  0,343, au-dessus du seuil 0,20) : le générateur écarte maintenant les
  phrases dont le recouvrement de mots avec la question vaut moins de la
  moitié du meilleur. Le seuil de refus reste provisoire, à calibrer à
  l'étape 6.
- Tests : 11 nouveaux (réponse citée, refus sans appel au générateur,
  filtrage des passages sous le seuil, choix de phrase, accents/casse,
  passage voisin écarté, prompt strict, CLI réponse/refus/index manquant),
  37 au total, verts.

À défendre en entretien : pourquoi le refus se décide avant la génération
et sur le score plutôt qu'en faisant confiance au prompt, pourquoi les
citations sont ajoutées par le code et pas par le modèle, et l'arbitrage
extractif (fidélité totale, fluidité moindre) vs LLM (inverse).

Prochaine étape : API FastAPI et interface de chat simple, sources affichées.

## 2026-12-21 — Étape 5 : API FastAPI et interface de chat

- `api.py` : `create_app(index, embedder)` expose `POST /ask` (question,
  k et seuil optionnels), `GET /health` (état + nombre de chunks) et la page
  de chat à la racine. L'API ne réimplémente rien : elle appelle
  `search_chunks` puis `answer_question`, exactement comme le CLI — une
  seule logique métier, plusieurs interfaces. Les dépendances sont reçues
  en paramètres (injection) : les tests branchent la baseline lexicale et un
  index en mémoire, sans modèle à télécharger ; le vrai chargement (index
  sauvegardé + modèle multilingue, une fois au démarrage) est dans
  `scripts/serve.py`.
- La réponse JSON expose `refused`, `best_score` et `threshold` en plus du
  texte et des citations : le refus est motivé (« meilleur score 0,078 <
  seuil 0,20 ») au lieu d'être opaque, et ces champs serviront à
  l'évaluation (étape 6). Les `sources` sont les passages au-dessus du
  seuil — ceux que le générateur a réellement vus — avec document, page,
  score et extrait ; vide en cas de refus, pour ne pas laisser croire que
  des passages hors sujet fondent la réponse. Validation Pydantic :
  question vide, k hors [1, 20] ou seuil hors [-1, 1] → 422 avant le code
  métier.
- Interface de chat (`static/index.html`, HTML/CSS/JS sans framework) :
  question, réponse citée, passages retenus avec scores, refus affiché en
  orange avec sa motivation. Tout texte venu de l'API est inséré via
  `textContent`, jamais `innerHTML` : un document contenant du HTML ne
  peut pas l'exécuter dans la page.
- Mesuré le 2026-12-21, serveur réel lancé sur le corpus de démo (3
  chunks) : `GET /health` → `{"status": "ok", "chunks": 3}` ;
  `POST /ask` « Combien de jours de congés payés ai-je par an ? » →
  réponse « 25 jours ouvrés… » [politique-conges.md, p. 1],
  `best_score` 0,702, 3 passages retenus (0,702 / 0,397 / 0,343 — les deux
  voisins passent le seuil provisoire 0,20 mais ne sont pas cités, ce que
  l'interface montre honnêtement) ; « Quelle est la capitale du Japon ? »
  → refus, `best_score` 0,078, sources vides ; page de chat servie en 200.
- Tests : 7 nouveaux (health, page de chat, réponse citée avec sources
  filtrées par le seuil, refus hors corpus sources vides, seuil forcé,
  requêtes invalides en 422, index vide), 44 au total, verts.

À défendre en entretien : pourquoi l'API réutilise la chaîne du CLI au lieu
de la dupliquer, pourquoi les dépendances sont injectées (testabilité),
pourquoi exposer scores et seuil dans la réponse (transparence du refus,
évaluation), et pourquoi les sources sont vides en cas de refus.

Prochaine étape : évaluation sur 30-50 questions de test (dont ~20 % hors
corpus), métriques réelles et calibration du seuil de refus.

## 2026-12-22 — Étape 6 : évaluation sur 40 questions, calibration du seuil

- Corpus élargi avant d'évaluer (évaluer sur 3 chunks n'aurait rien voulu
  dire) : 15 documents fictifs ajoutés (télétravail, matériel, sécurité,
  formation, mutuelle, tickets restaurant, déplacements, horaires, maladie,
  parentalité, support, accès, évaluation annuelle, mobilité, astreintes),
  le paragraphe télétravail sorti de politique-conges.md vers son propre
  document. Total : 17 documents, 18 chunks.
- Jeu d'évaluation `data/eval/questions.jsonl` : 40 questions étiquetées,
  32 dans le corpus (document + page attendus, termes que la réponse doit
  contenir, dont 1 en anglais) et 8 hors corpus (20 %), dont des pièges
  proches du sujet (« congés pour mon mariage », « salaire moyen d'un data
  scientist ») et pas seulement des questions absurdes.
- `evaluation.py` + `scripts/evaluate.py` : la vraie chaîne tourne sur le
  jeu, rapport généré dans `docs/evaluation.md`. Métriques : hit@1/hit@5/MRR
  pour la recherche, précision/rappel/F1 pour le refus, réponses contenant
  les termes attendus, citations sur le bon document. Vérification par
  sous-chaînes normalisées : reproductible et sans coût, mais elle ne juge
  pas les reformulations.
- Mesuré le 2026-12-22 (top-5, seuil provisoire 0,20) : hit@1 78,1 %,
  hit@5 100 %, MRR 0,872 — le bon document est toujours dans les 5, mais pas
  toujours premier (la question en anglais sur le télétravail classe le bon
  document 4e). Réponses exactes 90,6 %, citations exactes 96,9 %.
- Le refus, lui, était faible : à 0,20, seulement 3 questions hors corpus
  sur 8 refusées (F1 0,545). Les pièges proches du sujet scorent haut :
  « congés pour mon mariage » 0,548, « cours de l'action » 0,413, « salaire
  moyen » 0,403 — plus haut que certaines vraies questions (la plus faible :
  0,364). Un seuil sur le score seul ne distingue pas « proche du sujet » de
  « la réponse est dans le document ».
- Calibration par balayage : optimum F1 à 0,358, seuil par défaut passé à
  0,36 (F1 0,769, 3 réponses à tort restantes, 0 refus à tort sur le jeu).
  Arbitrage assumé : répondre à tort est l'erreur dangereuse, donc on
  accepte le coût mesuré — réponses exactes 90,6 % → 84,4 %, parce que le
  même seuil filtre aussi les passages donnés au générateur et écarte
  parfois le bon document classé 2e ou 3e. Découpler seuil de refus et
  filtrage du contexte est une amélioration à mesurer, pas à supposer.
- Limite honnête : le seuil est calibré sur le même jeu qui le mesure, donc
  le F1 calibré est optimiste, et la marge est mince (0,351 hors corpus vs
  0,364 valide). Suite : jeu plus grand issu de vraies questions, jeu de
  test jamais touché pendant la calibration, et un contrôle de
  « répondabilité » au-delà du score pour les pièges proches du sujet.
- Tests : 6 nouveaux (chargement du jeu, ligne invalide, métriques sur
  petit jeu, rapport, calibration qui sépare, sans scores), 50 au total,
  verts.

À défendre en entretien : pourquoi évaluer avant d'optimiser, ce que
mesurent hit@k/MRR et le F1 du refus, pourquoi les questions hors corpus
doivent inclure des pièges proches du sujet, et pourquoi un seuil calibré
sur le jeu de test est un chiffre optimiste à annoncer comme tel.

Prochaine étape : Docker Compose, README final (architecture, choix,
métriques, limites), démo.

## 2026-12-23 — Étape 7 : Docker Compose, README final, démo

- `Dockerfile` (`python:3.12-slim`, utilisateur non-root) et
  `docker-compose.yml` : `docker compose up --build`, chat sur
  http://127.0.0.1:8000. Choix assumé : le modèle d'embeddings et
  l'index du corpus de démo sont préparés pendant le build et embarqués
  dans l'image — démarrage rapide et hors ligne, image plus lourde en
  échange. Pour un vrai déploiement, on séparerait image applicative
  légère et modèle/index en volume. Le serveur écoute sur 0.0.0.0 dans
  le conteneur (sinon le port publié ne l'atteint pas) ; Compose ne
  publie que sur 127.0.0.1.
- `FASTEMBED_CACHE_PATH` : `FastEmbedEmbedder` accepte maintenant un
  `cache_dir` (ou la variable d'environnement), pour que le modèle
  téléchargé au build dans `/app/.model-cache` soit retrouvé au
  démarrage au lieu d'être re-téléchargé. `.dockerignore` exclut
  `.venv`, l'index local et le PDF régénéré.
- Honnêteté de validation : Docker n'est pas installé sur la machine de
  développement de ce sprint, l'image n'a donc pas été construite ici.
  Ce qui a été vérifié : le YAML de Compose se parse, les 53 tests
  passent, et le comportement du conteneur a été simulé en local
  (même commande de serveur, mêmes requêtes) pour la démo. Le premier
  `docker compose up --build` reste à confirmer sur une machine avec
  Docker.
- `docs/demo.md` : transcription réelle du 2026-12-23 — réponse citée
  congés (score 0,717), plafond repas d'affaires cité depuis le PDF
  p. 2 (0,411, avec une phrase voisine en trop, limite extractive
  visible), refus capitale du Japon (0,135 < 0,36, sources vides), et
  le cas qui échoue encore : « congés pour mon mariage » (0,548)
  répond à côté, comme mesuré à l'étape 6.
- README final : architecture, choix et leurs raisons, métriques de
  l'étape 6, limites honnêtes, lancement Docker et sans Docker, suite
  possible à mesurer. Le sprint d'une semaine est terminé : les 7
  briques sont codées et testées.
- Tests : 3 nouveaux (cache modèle depuis l'environnement, paramètre
  explicite prioritaire, défaut), 53 au total, verts.

À défendre en entretien : pourquoi embarquer modèle et index dans
l'image pour une démo mais pas en production, pourquoi écouter sur
0.0.0.0 dans le conteneur tout en ne publiant que sur 127.0.0.1, et
pourquoi montrer dans la démo un cas qui échoue encore plutôt que
seulement les cas qui marchent.

Suite : seulement si Yassine le demande — améliorations mesurées
(hybride BM25, reranking, découplage des seuils, fine-tuning
d'embeddings), chacune jugée avant/après sur le jeu d'évaluation.

## 2026-12-24 — Phase 2, étape 1 : recherche hybride BM25 + sémantique

- Objectif de la phase 2 : chaque amélioration est jugée avant/après sur
  le jeu de 40 questions, chiffres mesurés uniquement. Première brique :
  ajouter le lexical (mots exacts) à côté du sémantique (sens), comme
  dans les systèmes RAG en production.
- `bm25.py`, implémenté à la main et lisible : score par mot =
  rareté dans le corpus (IDF) × occurrences saturées (k1 = 1,5 : passer
  de 1 à 2 occurrences compte, de 10 à 11 presque pas) × normalisation
  par la longueur du chunk (b = 0,75). Valeurs standard de la
  littérature, pas réglées sur notre jeu. Normalisation légère des mots
  (minuscules, accents retirés, pluriel simple replié, mots-outils
  écartés, chiffres gardés) ; ce n'est pas un stemmer : « remboursement »
  et « remboursé » restent distincts, c'est la partie sémantique qui
  couvre ce cas.
- Fusion dans `retrieval.py` par Reciprocal Rank Fusion : chaque
  classement (cosinus, BM25) donne 1 / (60 + rang), on additionne.
  Fusionner des rangs plutôt que des scores, parce qu'un cosinus
  (entre -1 et 1) et un score BM25 (sans borne) ne sont pas comparables
  et qu'un poids de mélange serait un paramètre de plus à calibrer.
  Seuls les chunks contenant un mot de la question reçoivent le crédit
  lexical. `search_chunks(hybrid=False)` garde le classement sémantique
  seul, pour la mesure avant/après (`scripts/evaluate.py` évalue les
  deux au même seuil, `scripts/search.py --no-hybrid` pour comparer à
  la main).
- Décision clé : le seuil de refus compare toujours le score *cosinus*,
  pas le score de fusion. Le classement change, la décision de refus
  garde sa base calibrée à l'étape 6 (0,36) ; un score RRF n'a pas
  d'échelle interprétable et aucun seuil n'a été calibré dessus.
  `SearchResult` expose `bm25_score` et `fused_score` en plus du
  cosinus, pour la transparence (CLI : les trois scores affichés).
- Mesuré le 2026-12-24, même jeu, même seuil 0,36, corpus fictif de
  18 chunks : hit@1 78,1 % → 78,1 %, hit@5 100 % → 100 %,
  MRR 0,872 → 0,883, F1 du refus 0,769 → 0,769, réponses exactes
  84,4 % → 84,4 %, citations exactes 90,6 % → 90,6 %. Rapport :
  `docs/evaluation.md`, section avant/après.
- Lecture honnête : gain faible, pas un triomphe. Trois questions mieux
  classées — « avance avant un déplacement professionnel » rang 3 → 1
  (les mots exacts « avance » et « déplacement », BM25 7,97, alors que
  la sémantique préférait la mobilité interne), budget formation 3 → 2,
  incident bloquant 2 → 1 — et deux dégradées du rang 1 au rang 2
  (heures par semaine, prévenir en cas de maladie : des mots communs
  comme « heures » ou « heure » tirent un autre document devant).
  La question en anglais reste rang 4 : BM25 ne peut rien pour elle sur
  un corpus français. Le piège « congés pour mon mariage » répond
  toujours à côté (0,548) : c'est l'étape 2, pas celle-ci.
- Choix gardé, et pourquoi : aucune métrique ne baisse, le refus est
  inchangé, et les cas que BM25 protège en production (sigles, montants,
  noms propres écrits tels quels) sont peu représentés dans ces
  40 questions, surtout des reformulations. Régler un poids de fusion
  pour gagner une question sur 32 serait du sur-apprentissage sur le
  jeu de mesure ; on garde RRF standard et on rejugera sur le jeu
  élargi de l'étape 3. Limite assumée : l'index BM25 est reconstruit à
  chaque question (instantané sur 18 chunks ; à grande échelle, à
  précalculer à l'indexation, et ne fusionner que les premiers
  candidats de chaque méthode).
- Tests : 9 nouveaux (tokenisation, mot rare contre mot partout,
  saturation des occurrences, chunk court avantagé, aucun mot commun =
  aucun crédit, corpus vide/paramètres invalides, les mots exacts
  corrigent un classement sémantique trompeur, le refus reste sur le
  cosinus), 62 au total, verts.

À défendre en entretien : pourquoi hybride (la sémantique comprend les
reformulations, le lexical ne rate pas les termes exacts ; chacun
couvre l'angle mort de l'autre), ce que BM25 pondère (rareté,
saturation, longueur), pourquoi fusionner des rangs plutôt que des
scores, pourquoi le seuil de refus reste sur le cosinus, et comment
annoncer un gain faible mesuré sans le survendre.

Prochaine étape (phase 2, étape 2) : qualité du refus et du contexte —
découpler le seuil de refus du filtrage des passages donnés au
générateur, et/ou contrôle de répondabilité pour les pièges proches
du sujet, mesuré avant/après.

## 2026-12-25 — Phase 2, étape 2 : seuils de refus et de contexte découplés

- Le défaut mesuré depuis l'étape 6 : le même seuil 0,36 décidait du refus
  *et* filtrait les passages donnés au générateur. Deux questions valides
  perdaient ainsi leur bon document, classé 2e sous 0,36 : budget
  formation (formation.md à 0,325, refus passé grâce à
  evaluation-annuelle.md à 0,397) et conjoint à la mutuelle
  (mutuelle-sante.md à 0,254, refus passé grâce à parentalite.md à
  0,364). Réponses exactes 84,4 % au lieu des 90,6 % mesurés au seuil
  provisoire 0,20.
- Correctif : deux seuils, deux questions. Le refus compare toujours le
  meilleur score à 0,36 (`DEFAULT_REFUSAL_THRESHOLD`) ; une fois le refus
  passé, le contexte gardé descend à 0,20 (`DEFAULT_CONTEXT_THRESHOLD`,
  `refusal.py`). En cas de refus, aucun passage n'est gardé, comme avant.
  Garde-fou : le seuil de contexte effectif est plafonné au seuil de
  refus, pour ne jamais « répondre » avec zéro passage si on abaisse le
  refus (calibration, tests). L'API expose `context_threshold` et ses
  sources sont les passages du contexte ; `scripts/ask.py` et
  `scripts/evaluate.py` acceptent `--context-threshold`, et l'évaluation
  compare couplé (contexte = refus, ancien comportement) contre découplé.
- Choix de 0,20, mesuré pas deviné : balayage du seuil de contexte à
  refus fixe 0,36 sur les 40 questions — réponses exactes 27/32 à 0,36,
  28/32 à 0,32–0,28, puis plateau 29/32 de 0,25 jusqu'à 0 (tout le
  top-5), citations 29/32 → 31/32 sur le même plateau. 0,20 est dans le
  plateau, avec de la marge sous le passage récupéré le plus faible
  (0,254 ; 0,25 serait à 0,004 près), et encore assez strict pour écarter
  les passages franchement hors sujet du prompt d'un futur LLM — donner
  tout le top-k sans filtre n'apporte rien de mesuré ici et nourrit les
  hallucinations là-bas.
- Mesuré le 2026-12-25, même jeu, même classement hybride, même refus
  0,36, corpus fictif de 18 chunks : hit@1 78,1 %, hit@5 100 %,
  MRR 0,883, F1 du refus 0,769 (3 réponses à tort, 0 refus à tort)
  inchangés par construction ; réponses exactes 84,4 % → 90,6 %
  (27 → 29/32), citations exactes 90,6 % → 96,9 % (29 → 31/32).
  Rapport : `docs/evaluation.md`, section avant/après. Vérifié aussi en
  CLI : « Puis-je ajouter mon conjoint et mes enfants à la mutuelle ? »
  répond maintenant la phrase des ayants droit citée
  [mutuelle-sante.md, p. 1].
- Lecture honnête : 2 questions sur 32 = 6,2 points. C'est le correctif
  d'un défaut précis et mesuré, pas une preuve générale, et le seuil de
  contexte est lui aussi réglé sur le jeu qui le mesure : l'étape 3
  (jeu élargi, calibration et mesure séparées) devra revalider les deux
  seuils. Le piège « congés pour mon mariage » (0,548) répond toujours à
  côté, avec même une phrase de plus dans la réponse puisque le contexte
  est plus large.
- Contrôle de répondabilité lexical : mesuré, écarté. Idée testée hors
  code : refuser si la part des mots significatifs de la question
  présents dans les passages gardés est trop faible. Elle attraperait
  « salaire moyen d'un data scientist » et « cours de l'action »
  (1 mot sur 5 présent dans le contexte), mais tout seuil qui les
  attrape refuse aussi des questions valides — la question en anglais
  (0/5, corpus français) et « enregistrer un visiteur » (1/6,
  reformulation) — et « mariage » passerait de toute façon (3/3 : le mot
  existe dans mutuelle-sante.md, « événement familial (mariage,
  naissance) »). Un comptage de mots ne distingue pas « proche du sujet »
  de « la réponse est là » ; un vrai contrôle demanderait un modèle de
  répondabilité/entailment, à évaluer comme une brique à part.
- Tests : 5 nouveaux (contexte découplé récupère le passage à 0,254, le
  contexte ne contourne pas le refus, couplé = ancien comportement,
  contexte jamais plus strict que le refus, générateur voit le passage
  de contexte sous 0,36), 67 au total, verts.

À défendre en entretien : pourquoi un seul seuil pour deux décisions
était un défaut (refuser est une décision de risque sur le meilleur
score, filtrer le contexte est une décision de rappel sur les passages
suivants), comment le balayage choisit 0,20 dans un plateau plutôt qu'un
optimum fragile, pourquoi recherche et refus inchangés rendent la
comparaison propre, et comment on écarte une idée (répondabilité
lexicale) chiffres à l'appui plutôt qu'au feeling.

Prochaine étape (phase 2, étape 3) : évaluation plus solide — élargir le
jeu de questions et séparer calibration et mesure (jeu de test jamais
touché pendant la calibration), puis re-mesurer les deux seuils et les
métriques honnêtement.

## 2026-12-26 — Phase 2, étape 3 : évaluation plus solide, calibration et mesure séparées

- Le défaut de méthode assumé depuis l'étape 6 : les seuils (refus 0,36,
  contexte 0,20) étaient réglés sur le même jeu de 40 questions qui les
  mesurait, donc le F1 de refus 0,769 était optimiste par construction.
  Correctif : séparer calibration et mesure, comme on sépare entraînement
  et test en ML.
- Jeu élargi à 80 questions (`data/eval/questions.jsonl`, champ `split`) :
  les 40 d'origine deviennent le jeu de calibration (32 dans le corpus,
  8 hors corpus) ; 40 nouvelles questions écrites le 2026-12-26 forment
  le jeu de test (32 dans le corpus, sur des faits non demandés avant —
  parking vélo, revue de mi-année, verrouillage du poste… — et 8 hors
  corpus, toutes des pièges proches du sujet : congés de déménagement,
  prime de Noël, télétravail depuis l'étranger, abonnement sport,
  augmentation de salaire, prix de la cantine, voiture de fonction,
  crèche d'entreprise). `evaluation.py` : `split_dataset` sépare les deux
  jeux, un split inconnu est rejeté au chargement ; `scripts/evaluate.py`
  calibre uniquement sur la calibration et mesure le test aux seuils
  gelés. Règle du jeu : aucun paramètre ne se règle en regardant le test,
  sinon il devient un second jeu de calibration.
- Mesuré le 2026-12-26, corpus fictif de 18 chunks, seuils gelés refus
  0,36 / contexte 0,20. Calibration (inchangée, c'est le jeu de réglage) :
  hit@1 78,1 %, hit@5 100 %, MRR 0,883, F1 refus 0,769 (3 réponses à
  tort, 0 refus à tort), réponses exactes 90,6 %, citations 96,9 %.
  Test (mesure honnête) : hit@1 93,8 % (30/32), hit@5 96,9 %, MRR 0,944,
  F1 refus 0,200 (précision 50 %, rappel 12,5 % : 7 réponses à tort sur
  8 pièges, 1 refus à tort), réponses exactes 75,0 % (24/32), citations
  90,6 %. Rapport : `docs/evaluation.md`, tableau calibration contre test.
- Lecture honnête : la recherche généralise (le bon document est presque
  toujours premier sur des questions jamais vues ; les questions de test
  reprennent plus souvent les mots exacts des documents, ce qui aide
  BM25 — et une question, le verrouillage automatique du poste après
  10 minutes, sort du top-5 malgré un meilleur score de 0,618 sur un
  autre document). Le refus ne généralise pas : les pièges scorent haut
  (déménagement 0,630, télétravail depuis l'étranger 0,600, cantine
  0,554, sport 0,485…) parce qu'ils parlent le vocabulaire du corpus, et
  la question valide la plus faible (parking vélo, 0,327) passe sous le
  seuil. Deux causes distinctes : le test est plus dur côté hors corpus
  (8 pièges sur 8, contre 4 questions absurdes faciles sur 8 en
  calibration — les deux F1 ne sont donc pas directement comparables),
  et le fond du problème déjà connu : un seuil sur le score cosinus
  mesure la proximité de sujet, pas la présence de la réponse. Le cas
  « mariage » (0,548) n'était pas une exception, c'était l'avertissement.
- Décision : aucun seuil retouché après la mesure. Remonter le seuil en
  regardant les scores du test donnerait un beau chiffre et détruirait
  sa valeur. La suite logique est un contrôle de répondabilité par
  modèle (le comptage de mots a été mesuré et écarté à l'étape 2), calibré
  sur la calibration et mesuré sur ce test — ou sur un nouveau jeu si
  celui-ci sert à décider. Limite qui reste : questions de test écrites
  par l'auteur à partir du même corpus fictif, pas par de vrais
  utilisateurs ; sur 32 questions valides, une question vaut ~3 points.
- Tests : 3 nouveaux (séparation calibration/test et défaut compatible,
  split inconnu rejeté, rapport avec section test aux seuils gelés),
  70 au total, verts.

À défendre en entretien : pourquoi calibrer et mesurer sur le même jeu
donne un chiffre optimiste (c'est le sur-apprentissage appliqué à un
seuil), comment on sépare les rôles (réglage contre mesure, seuils
gelés), pourquoi annoncer le F1 de test 0,200 plutôt que le 0,769 de
calibration, et comment un résultat décevant mais honnête désigne la
prochaine brique (répondabilité par modèle) au lieu d'être maquillé par
un nouveau réglage sur le jeu de mesure.

Suite : la feuille de route phase 2 (étapes 1 à 3) est terminée. Étape 4
seulement après le choix explicite de Yassine : contrôle de répondabilité
par modèle, fine-tuning des embeddings, agent IA réutilisant la brique
RAG, dashboard Power BI — ou pause.

## 2026-12-27 — Phase 3, étape 4 : contrôle de répondabilité par modèle

- Le défaut désigné par l'étape 3 : le seuil cosinus 0,36 laisse passer
  7 pièges proches du sujet sur 8 dans le jeu de test (F1 du refus
  0,200), parce que la similarité mesure la proximité de sujet, pas la
  présence de la réponse. Le comptage de mots avait été mesuré et écarté
  à l'étape 2. Brique choisie explicitement par Yassine le 2026-12-27 :
  un contrôle de répondabilité par modèle, dans ce dépôt, pas un nouveau
  projet.
- `answerability.py` : un cross-encoder multilingue local
  (`BAAI/bge-reranker-v2-m3-int8`, ONNX INT8 via fastembed, ~0,57 Go,
  Apache-2.0 d'après le catalogue fastembed installé) lit la question et
  chaque passage récupéré *ensemble* — contrairement aux embeddings, qui
  encodent question et passages séparément — et note chaque paire. On
  répond seulement si le meilleur score sur le top-k atteint le seuil
  calibré. Honnêteté sur la nature du score : une pertinence apprise sur
  des données de reranking, pas une preuve logique d'entailment ; il peut
  encore se tromper dans les deux sens, et la mesure ci-dessous le montre.
  Interface injectable (`AnswerabilityScorer`) : les tests utilisent un
  faux scorer déterministe, aucun téléchargement ; le vrai modèle est
  chargé paresseusement, cache `FASTEMBED_CACHE_PATH` comme les embeddings.
- Une seule variable change : recherche hybride, contexte cosinus ≥ 0,20
  et génération extractive inchangés, donc hit@k/MRR identiques par
  construction. Deux conséquences voulues : un piège à cosinus élevé peut
  être refusé, et une vraie question sous 0,36 peut être acceptée — si
  alors aucun passage n'atteint le contexte 0,20, le passage au meilleur
  score cross-encoder devient le contexte (jamais zéro passage). En cas
  de refus, générateur non appelé et sources vides, comme avant.
  `answer_question` sans scorer injecté garde l'ancien gate cosinus ;
  CLI (`ask.py`) et serveur (`serve.py`) injectent le vrai modèle selon
  `--answerability` / `--no-answerability`, l'API expose
  `answerability_score` / `answerability_threshold` et motive le refus
  avec le gate qui a décidé.
- Méthode : scores calculés une fois par question ; seuil calibré
  uniquement sur les 40 questions de calibration (balayage, optimum du
  F1 du refus, candidat médian de l'intervalle optimal arrondi à
  3 décimales : −3,443), gelé, puis mesuré sur les 40 de test. Règle
  d'activation fixée *avant* la mesure : activer par défaut seulement si,
  sur la calibration, le F1 du refus est strictement meilleur que
  l'ancien (0,769) et les refus à tort pas plus nombreux que l'ancien (0).
- Mesuré le 2026-12-27, corpus fictif de 18 chunks, top-5. Calibration :
  ancien gate F1 0,769 (3 réponses à tort, 0 refus à tort), nouveau gate
  F1 1,000 (0 et 0), réponses exactes 90,6 % et citations 96,9 %
  inchangées — règle remplie, gate activé par défaut dans le CLI et le
  serveur. Test, seuil gelé : F1 du refus 0,200 → 0,800 (précision
  50,0 % → 85,7 %, rappel 12,5 % → 75,0 %), réponses à tort 7 → 2, refus
  à tort 1 → 1, réponses exactes 75,0 % → 78,1 %, citations 90,6 % →
  93,8 %. Rapport : `docs/evaluation.md`, section phase 3, détail par
  question avec les deux gates côte à côte.
- Lecture honnête, cas par cas. Gagnés : 6 pièges du test refusés (dont
  cantine −3,823, prime de Noël −6,017, crèche, voiture de fonction), le
  cas historique « congés pour mon mariage » enfin refusé (−3,562 <
  −3,443, cosinus 0,548 — vérifié en CLI), et la question valide que le
  cosinus refusait acceptée (parking vélo, cosinus 0,327, répondabilité
  1,178, réponse citée vérifiée en CLI). Restent : 2 réponses à tort,
  déménagement (−2,675, cosinus 0,630) et télétravail depuis l'étranger
  (−2,325) — les pièges les plus proches d'un vrai sujet du corpus, le
  modèle les juge encore assez pertinents ; et 1 refus à tort, le
  verrouillage automatique du poste (−4,961), dont le bon document
  n'était de toute façon pas dans le top-5 récupéré : un gate de
  répondabilité ne peut pas valider un passage absent, c'est un problème
  de recherche (reranking du top-k serait la brique suivante possible).
  La marge de calibration est mince : pire question valide −3,324
  (ordinateur en panne), meilleur piège −3,562 (mariage), soit 0,24
  d'écart — le F1 de calibration 1,000 est optimiste, le chiffre à citer
  est le 0,800 du test.
- Limite de méthode à annoncer : le jeu de test avait déjà motivé le
  choix de cette brique (son F1 de 0,200 est la raison d'être de
  l'étape), donc il n'est plus vierge pour le choix d'architecture, même
  si le seuil n'y a pas été réglé et si l'activation a été décidée sur la
  calibration seule. Corpus et questions synthétiques, écrits par
  l'auteur ; 8 questions hors corpus par jeu, une question vaut 12,5
  points de rappel du refus.
- Coût assumé : un deuxième modèle local (~0,57 Go, pré-téléchargé au
  build dans le Dockerfile puisque le gate est le défaut ; image non
  construite ici, Docker absent de la machine — comme à l'étape 7, le
  premier `docker compose up --build` reste à confirmer) et une
  inférence cross-encoder par passage récupéré, là où le seuil cosinus
  était gratuit. `--no-answerability` permet de comparer ou de s'en
  passer, sans télécharger le modèle.
- Tests : 18 nouveaux (piège à cosinus élevé refusé sans appel au
  générateur, vraie question à cosinus bas acceptée, repli de contexte
  jamais zéro passage, contexte inchangé, calibration qui sépare, rejeu
  des métriques sans relancer le modèle, chargement paresseux et cache,
  API et CLI avec faux scorer), 88 au total, verts, sans téléchargement.

À défendre en entretien : pourquoi un cross-encoder lit question et
passage ensemble là où les embeddings les encodent séparément, et ce que
ça change pour distinguer « proche du sujet » de « la réponse est là » ;
pourquoi le score reste une pertinence apprise et pas une preuve
d'entailment ; comment on calibre un seuil sur la calibration, on le
gèle, et on décide l'activation par une règle fixée avant de regarder le
test ; comment annoncer le F1 du test (0,800) plutôt que celui de
calibration (1,000), avec les 2 pièges restants et la marge mince ; et
le prix du gate (modèle, latence) contre le seuil cosinus gratuit.

Suite : seulement après le choix explicite de Yassine — nouveau jeu de
test vierge, reranking du top-k par le même cross-encoder, modèle
d'entailment comparé, fine-tuning des embeddings, agent IA réutilisant
la brique RAG, dashboard Power BI — ou pause.

## 2026-12-28 — Versions contradictoires d'un même document

- Origine : commentaire LinkedIn de Nicolas D. (manager de
  l'information) sous la vidéo de démonstration RAG : l'assistant
  a-t-il été testé avec plusieurs versions contradictoires d'un même
  document ? Réponse honnête au départ : non. Test fait le jour même,
  avant de répondre.
- Expérience, corpus séparé du jeu d'évaluation figé pour ne pas
  toucher aux métriques calibration/test :
  `data/experiments/versions-contradictoires/` contient la politique
  de télétravail fictive en version 1 (2 jours/semaine, en vigueur du
  2024-01-01 au 2025-12-31) et version 2 (3 jours/semaine, en vigueur
  depuis le 2026-01-01), métadonnées `Document :` / `Version :` /
  `Validité :` en tête de chaque document.
  `scripts/experiment_versions.py` rejoue la chaîne réelle complète
  (embeddings, recherche hybride, gate répondabilité, génération
  extractive) sur ce corpus de 2 chunks.
- Avant, mesuré : question « Combien de jours de télétravail sont
  autorisés par semaine ? » → v2 classée 1re (cosinus 0,778), v1 2e
  (0,775), réponse = les deux phrases contradictoires juxtaposées et
  citées, sans aucun avertissement. L'utilisateur devait remarquer
  seul que 2 ≠ 3.
- Choix : signaler, pas trancher. `conflicts.py` détecte, parmi les
  passages gardés pour répondre, un même identifiant `Document :`
  avec au moins deux `Version :` distinctes ; la réponse commence
  alors par un avertissement explicite citant chaque version et sa
  validité, les deux versions sont dans les citations, et l'API expose
  `version_conflicts`. La gouvernance documentaire reste la vraie
  correction en amont : ne garder que la version en vigueur dans le
  corpus, ou filtrer par date de validité à l'indexation.
- Après, mesuré avec le même script : même classement, réponse
  précédée de « Attention : plusieurs versions du document
  « politique-teletravail » sont présentes dans les sources et peuvent
  se contredire : version 1 (en vigueur du 2024-01-01 au 2025-12-31)
  [politique-teletravail-v1.md, p. 1] ; version 2 (en vigueur depuis
  le 2026-01-01) [politique-teletravail-v2.md, p. 1]. Vérifiez quelle
  version est en vigueur avant d'appliquer la réponse. », puis les
  deux phrases citées comme avant.
- Limites : détection par métadonnées, pas par compréhension logique
  du contenu ; sans métadonnées ou entre identifiants différents,
  rien n'est détecté (testé). Un seul cas d'expérience, construit par
  l'auteur : ça prouve le mécanisme, pas une couverture générale des
  conflits documentaires.
- Tests : 7 nouveaux (`tests/test_conflicts.py`, sans téléchargement
  de modèle), 95 au total, verts. Corpus d'évaluation, seuils et
  métriques calibration/test inchangés.

À défendre en entretien : pourquoi signaler plutôt que choisir
silencieusement la version la plus récente ou la mieux classée (le
classement par pertinence ne dit rien de la validité) ; où la vraie
correction se joue (gouvernance en amont, métadonnées version/date,
filtrage à l'indexation) ; et la limite de la détection par
métadonnées contre une détection sémantique de contradiction.

## 2026-12-28 (soir) — Vérification et cohérence de la documentation

- La feuille de route phase 2 (étapes 1 à 3), le contrôle de
  répondabilité (phase 3, étape 4, choisi explicitement) et le test des
  versions contradictoires (aujourd'hui, à la demande de Yassine) sont
  terminés. La suite possible (nouveau jeu de test vierge, reranking du
  top-k, modèle d'entailment, fine-tuning des embeddings, agent IA,
  dashboard Power BI, ou pause) attend son choix explicite : aucune
  brique nouvelle n'a été lancée ce soir sans ce choix.
- Vérification : les 95 tests unitaires passent (sans téléchargement de
  modèle). Le README annonçait encore 88 tests et ne mentionnait pas
  `conflicts.py` dans l'architecture : corrigé, pour que les chiffres
  affichés restent ceux mesurés.
- Le QCM de l'étape 3 reste en attente de ses réponses : pas de nouveau
  QCM empilé par-dessus.

À défendre en entretien : un projet d'ingénieur sait aussi s'arrêter,
mesurer, et laisser le choix de la suite à une décision explicite plutôt
qu'empiler des briques non jugées.

## 2026-12-29 — Phase 3, étape 5 : reranking par cross-encoder

- Origine : brique choisie explicitement par Yassine le 2026-12-29
  (d'abord le reranking RAG, ensuite un autre projet), fiche
  d'explication préparée le matin même. Le défaut mesuré à corriger :
  sur le jeu de test, le bon document de la question « verrouillage
  automatique du poste après 10 minutes » n'était même pas dans le
  top-5 hybride (hit@5 du test 96,9 %), et le gate de répondabilité le
  refusait à tort (−4,961, meilleur score parmi des passages qui ne
  contenaient pas la réponse).
- Idée en deux étages, comme en production : étage rapide et large, la
  recherche hybride récupère 10 candidats ; étage lent et fin, le même
  cross-encoder local que l'étape 4 (`BAAI/bge-reranker-v2-m3-int8`)
  relit chaque paire (question, candidat) ensemble et garde les
  5 meilleurs (`reranking.py`, `search_with_reranking`). Point clé :
  reclasser seulement le top-5 actuel n'aurait rien corrigé, le bon
  document n'y était pas. Nombre de candidats (10) fixé avant mesure,
  pas réglé sur le test.
- Un seul passage du modèle, deux usages : les scores du reranking
  sont attachés aux résultats (`SearchResult.rerank_score`) et le gate
  de répondabilité les réutilise au lieu de re-noter les passages
  finaux. Par rapport à l'ancien top-5, le meilleur score du gate est
  un max sur 10 candidats : il ne peut pas baisser (l'ancien top-5 est
  inclus dans les candidats) et peut monter quand le bon passage était
  hors top-5. Risque symétrique assumé et mesuré : un passage piège
  classé 6e-10e par l'hybride pourrait valider une réponse à tort —
  c'est pour cela que le F1 du refus fait partie de la règle
  d'activation. Seuil gelé −3,443, contexte cosinus ≥ 0,20 et
  génération inchangés : seule la composition du top-5 final change.
  CLI (`ask.py`, `search.py`), serveur/API (sources avec
  `rerank_score`, interface de chat) et évaluation branchés sur la
  même chaîne ; `--no-rerank` revient au top-5 hybride direct.
- Règle d'activation fixée avant la mesure, sur la calibration seule :
  MRR strictement meilleur, sans baisse de hit@5 ni du F1 du refus,
  sans refus à tort supplémentaire.
- Mesuré le 2026-12-29, corpus fictif de 18 chunks, même gate au seuil
  gelé. Calibration : hit@1 78,1 % → 100 %, hit@5 100 % → 100 %,
  MRR 0,883 → 1,000, F1 du refus 1,000 → 1,000, réponses exactes
  90,6 % → 93,8 %, citations 96,9 % → 100 % — règle remplie,
  reranking activé par défaut dans le CLI et le serveur. Test, sans
  aucun réglage : hit@1 93,8 % → 100 %, hit@5 96,9 % → 100 %,
  MRR 0,944 → 1,000, F1 du refus 0,800 → 0,857, réponses exactes
  78,1 % → 81,2 %, citations 93,8 % → 96,9 %. Rapport :
  `docs/evaluation.md`, section phase 3 étape 5, rang avant/après par
  question.
- Lecture honnête, cas par cas. Le verrouillage passe de hors top-5 à
  rang 1 et est enfin répondu et cité (vérifié en CLI : « se
  verrouillent automatiquement après 10 minutes d'inactivité »
  [securite-informatique.md, p. 1], répondabilité 3,006 contre
  −4,961 avant ; deux phrases voisines en trop dans la réponse, limite
  extractive inchangée). La question en anglais de la calibration
  passe du rang 4 au rang 1, l'authentification à double facteur du
  test du rang 5 au rang 1. Le F1 du test ne monte que parce que le
  refus à tort disparaît (précision 85,7 % → 100 %, rappel 75 %
  inchangé) : les 2 réponses à tort (déménagement, télétravail depuis
  l'étranger) sont inchangées, le reranking ne corrige pas le gate.
  Et un classement parfait ne donne pas des réponses parfaites :
  81,2 % de réponses exactes sur le test, la génération extractive
  reste le maillon faible.
- Limite principale à annoncer avec ces chiffres parfaits : 10
  candidats sur un corpus fictif de 18 chunks couvrent plus de la
  moitié du corpus, et les questions sont écrites par l'auteur. En
  production, sur des milliers de documents, on récupérerait 50 à
  100 candidats et le gain serait plus modeste. Le jeu de test avait
  en plus montré le défaut corrigé : il n'est pas vierge pour le choix
  de cette brique, même si ni le nombre de candidats ni l'activation
  n'y ont été réglés. Coût : 10 inférences cross-encoder par question
  au lieu de 5 (évaluation complète : environ 8 minutes sur cette
  machine, contre environ 5 avant — ordre de grandeur, pas un
  benchmark).
- Tests : 12 nouveaux (`tests/test_reranking.py`, faux scorer
  déterministe : candidat hors top-5 promu, égalité = ordre hybride
  conservé, gate sans deuxième inférence, entrées invalides,
  évaluation/API/CLI), 107 au total, verts, sans téléchargement.

À défendre en entretien : pourquoi deux étages de recherche (rapide et
large d'abord, lent et fin ensuite, jamais le cross-encoder sur tout le
corpus) ; pourquoi élargir les candidats avant de reclasser
(reclasser le top-5 ne fait pas revenir un document absent) ; comment
le même modèle sert au reranking et au gate sans double inférence, et
pourquoi le meilleur score du gate devient un max sur les candidats
(effet voulu et risque symétrique, tous deux mesurés) ; comment
annoncer un MRR parfait sans le survendre (18 chunks, candidats =
plus de la moitié du corpus, questions de l'auteur) ; et pourquoi la
suite utile n'est plus la recherche mais un jeu de test vierge plus
dur, le gate, ou la génération.

Suite : seulement après le choix explicite de Yassine — nouveau jeu de
test vierge, modèle d'entailment pour les 2 pièges restants, génération
(LLM sur `build_prompt`), fine-tuning des embeddings, agent IA,
dashboard Power BI — ou pause. Le QCM de l'étape 3 reste en attente de
ses réponses : pas de nouveau QCM empilé par-dessus.

## 2026-12-30 — Phase 3, étape 6 : vérification phrase par phrase (mesurée, désactivée)

- Origine : plan validé par Yassine le 2026-12-29 — corriger les
  2 pièges restants du test (congés pour un déménagement, télétravail
  depuis l'étranger), répondus à tort parce que le passage entier est
  proche du sujet. Idée : noter aussi chaque phrase des passages
  récupérés avec le même cross-encoder, et exiger qu'au moins une
  phrase atteigne un seuil calibré, en plus du gate passage (ET : la
  phrase ne peut que refuser davantage). `split_sentences` et
  `sentence_threshold` dans `answerability.py`, branchés dans
  `answer_question`, l'API (`sentence_score`/`sentence_threshold`),
  `ask.py`/`serve.py` (`--sentence-gate`) et l'évaluation.
- Méthode : seuil phrase calibré uniquement sur la calibration
  (balayage, optimum F1 du score phrase seul, candidat médian arrondi :
  −0,899), gelé, puis mesuré sur le test. Règle d'activation fixée sur
  la calibration seule, avant de mesurer le test : marge de séparation
  de calibration au moins aussi large que celle du gate passage
  (0,240) et F1 de calibration parfait.
- Mesuré le 2026-12-30, corpus fictif de 18 chunks. Calibration :
  F1 du refus 1,000 avec et sans vérification phrase, mais marge de
  séparation quasi nulle : pire question valide −0,897 (ordinateur en
  panne), meilleur piège −0,902 (mariage), soit 0,005 — règle non
  remplie, vérification désactivée par défaut. Test, seuil gelé :
  réponses à tort 2 → 0 (les 2 pièges sont enfin refusés, meilleures
  phrases −2,501 et −3,235 en CLI, très sous le seuil), mais refus à
  tort 0 → 4, F1 du refus 0,857 → 0,800, réponses exactes
  81,2 % → 75,0 %, citations 96,9 % → 84,4 %. Rapport :
  `docs/evaluation.md`, section phase 3 étape 6.
- Lecture honnête : résultat négatif assumé. Un score de pertinence
  phrase par phrase attrape les pièges parce qu'aucune phrase ne parle
  de déménagement ni d'étranger, mais il refuse aussi des questions
  valides dont la phrase réponse est formulée autrement. Activer
  malgré la marge quasi nulle reviendrait à régler sur le test ; la
  brique reste dans le code, testée et mesurée, désactivée. Les
  2 pièges restent donc répondus à tort dans la chaîne par défaut.
- Pistes mesurées sur la calibration et écartées le même jour :
  couverture sémantique mot à mot (embeddings de mots isolés :
  similarités absurdes, « étranger » proche de « être » à 0,846) et
  entailment NLI multilingue local (hypothèse = mots-clés de la
  question : recouvrement valides/pièges, mariage 0,553 contre des
  valides à 0,109). Un vrai correctif demanderait un juge qui raisonne
  sur l'aspect précis (LLM local) ou un jeu de calibration beaucoup
  plus grand.
- Tests : 11 nouveaux (`tests/test_sentence_gate.py`, faux scorer :
  découpage, ET avec le gate passage, aucune phrase = refus,
  calibration et rejeu), 118 au total, verts, sans téléchargement.

À défendre en entretien : pourquoi noter la phrase plutôt que le
passage semblait prometteur et pourquoi la mesure dit non (marge de
calibration quasi nulle, arbitrage réponses à tort contre refus à
tort chiffré) ; comment une règle d'activation fixée avant la mesure
empêche de « corriger » les pièges en réglant sur le test ; et
comment annoncer un résultat négatif sans le maquiller.

Suite : plan validé le 2026-12-29 — 2026-12-31, nouveau jeu de test
plus dur jamais vu, mesure honnête de la chaîne par défaut ; à partir
du 2027-01-01 au Maroc, plateforme temps réel (Kafka, PostgreSQL,
Power BI) le soir si le temps le permet. Le QCM de l'étape 3 reste en
attente de ses réponses : pas de nouveau QCM empilé par-dessus.

## 2026-12-31 — Phase 3, étape 7 : jeu de test vierge v2, mesure honnête

- Origine : plan validé le 2026-12-29 — après le résultat négatif de
  l'étape 6, mesurer la chaîne par défaut sur un nouveau jeu plus dur
  jamais vu, au lieu d'empiler une brique. Le jeu de test v1 avait servi
  à décider des étapes 4-6 ; ses chiffres parfaits de recherche et son
  F1 de refus 0,857 ne prouvaient plus la généralisation.
- Jeu v2 (`data/eval/questions-test-v2.jsonl`) : 40 questions écrites le
  2026-12-31, 32 dans le corpus en reformulations et scénarios du
  quotidien (« Je pars en pause déjeuner sans fermer ma session… »,
  « Mon PC portable a trois ans… », 2 en anglais, aucune question reprise
  des jeux calibration/test v1, vérifié par test) et 8 pièges nouveaux
  proches du sujet (congés décès, congé sans solde, RTT, chaise
  ergonomique, lunettes, prime d'ancienneté, téléphone mobile, parking
  voiture). Figé avant la première mesure : SHA-256
  `d086ed32f26d3f1a33dd03578330309282076ac90b3675de1ecddb1c4f8e793b`,
  inscrit dans le rapport. `scripts/evaluate_holdout.py` fait tourner la
  chaîne par défaut telle quelle (hybride top-10, reranking, gate au
  seuil gelé −3,443, contexte 0,20, vérification phrase désactivée) ;
  rapport `docs/evaluation-test-v2.md`, détail par question.
- Mesuré le 2026-12-31, corpus fictif de 18 chunks : hit@1 96,9 %
  (31/32), hit@5 100 %, MRR 0,984 — la recherche généralise aux
  formulations nouvelles. Mais F1 du refus 0,435 (précision 33,3 %,
  rappel 62,5 %) : 10 refus à tort sur 32 questions valides et
  3 réponses à tort sur 8 pièges ; réponses exactes 50,0 % (16/32),
  citations exactes 65,6 %. Contre le test v1 (formulations directes) :
  F1 0,857 → 0,435, réponses exactes 81,2 % → 50,0 %.
- Lecture honnête, cas par cas. Les refus à tort ont presque tous leur
  bon document classé premier : ce n'est pas la recherche qui casse,
  c'est le gate. Le cross-encoder note très bas des questions indirectes
  dont la réponse est pourtant dans le passage premier (verrouillage de
  session −8,747, vacances non prises −5,313, lien suspect −5,138,
  certification −4,688, PC de trois ans −4,734, question télétravail en
  anglais −4,186). Son score récompense la ressemblance de formulation
  entre question et passage ; calibré sur 40 questions directes, le
  seuil −3,443 ne tient pas sur des scénarios. Les 3 pièges qui passent
  (congés décès −1,597, RTT −1,127, prime d'ancienneté −3,120) sont
  formulés comme des questions directes sur des sujets voisins : le
  gate confond « bien formulé et proche » avec « réponse présente », et
  « mal formulé mais répondable » avec « hors corpus ». Quelques
  réponses acceptées perdent aussi les termes attendus (génération
  extractive, limite connue).
- Décision : aucun seuil, aucune question, aucun paramètre retouché
  après la mesure. Baisser le seuil en regardant ces scores
  « corrigerait » les refus à tort et détruirait la valeur du jeu ; le
  v2 vient de servir, il n'est plus vierge. La suite honnête, si
  Yassine la choisit : construire un jeu de calibration beaucoup plus
  grand et varié en formulations (directes, scénarios, anglais),
  recalibrer le gate dessus, puis mesurer sur un nouveau jeu vierge
  v3 — ou comparer un juge LLM local. Limites qui restent : questions
  écrites par l'auteur sur le même corpus fictif de 18 chunks, pas de
  vrais utilisateurs ; 8 pièges, une question vaut 12,5 points de
  rappel du refus.
- Tests : 3 nouveaux (`tests/test_holdout.py` : forme du jeu v2,
  aucun recouvrement avec les questions v1, rapport avec empreinte),
  121 au total, verts, sans téléchargement de modèle. Première
  tentative de mesure échouée sur le cache modèle (téléchargement dans
  /tmp plein) ; relancée avec le cache local `.model-cache`, questions
  et seuils inchangés — aucun résultat n'avait été produit avant.

À défendre en entretien : pourquoi un jeu vierge plus dur vaut plus
qu'une brique de plus (il a révélé que le maillon faible n'est pas la
recherche mais le gate hors formulations directes) ; comment on fige un
jeu avant mesure (empreinte, aucun réglage après) ; comment annoncer
un F1 qui chute de 0,857 à 0,435 sans le maquiller, en distinguant ce
qui généralise (recherche) de ce qui casse (gate calibré sur peu de
questions directes) ; et pourquoi la correction n'est pas « baisser le
seuil » mais plus de données de calibration variées, puis un nouveau
jeu vierge.

Suite : seulement après le choix explicite de Yassine — calibration
élargie et variée puis jeu v3, juge LLM local, génération, fine-tuning
des embeddings, agent IA, dashboard Power BI, plateforme temps réel
prévue au Maroc à partir du 2027-01-01 si le temps le permet — ou
pause. Le QCM de l'étape 3 reste en attente de ses réponses : pas de
nouveau QCM empilé par-dessus.
