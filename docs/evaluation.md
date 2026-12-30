# Rapport d'évaluation

Jeu de calibration : 40 questions étiquetées (32 dans le corpus, 8 hors corpus), corpus de démonstration de 18 chunks, recherche hybride BM25 + sémantique (fusion RRF) top-5, embeddings multilingues locaux, génération extractive. Le seuil de refus compare toujours le score cosinus, pas le score de fusion ; le seuil de contexte, plus bas, filtre les passages donnés au générateur une fois le refus passé.

## Résultats aux seuils évalués (refus 0,36, contexte 0,20)

- Recherche : hit@1 78,1 %, hit@5 100,0 %, MRR 0,883
- Refus hors corpus : précision 100,0 %, rappel 62,5 %, F1 0,769 (3 réponse(s) à tort, 0 refus à tort)
- Réponses contenant les termes attendus : 90,6 % ; citations sur le bon document : 96,9 %

## Avant/après : contexte couplé contre découplé (même refus)

| Contexte donné au générateur | hit@1 | hit@5 | MRR | F1 refus | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|
| Couplé au refus (≥ 0,36) | 78,1 % | 100,0 % | 0,883 | 0,769 | 84,4 % | 90,6 % |
| Découplé (≥ 0,20) | 78,1 % | 100,0 % | 0,883 | 0,769 | 90,6 % | 96,9 % |

Même jeu, même classement hybride, même seuil de refus : seul le filtrage du contexte change, donc recherche et refus sont identiques par construction et seules réponses et citations peuvent bouger. Sur 32 questions valides, une question vaut environ 3 points : les écarts d'une ou deux questions sont à lire comme tels, pas comme une preuve générale.

## Mesure honnête : jeu de test, seuils gelés

Jeu de test : 40 questions (32 dans le corpus, 8 hors corpus), ajoutées le 2026-12-26 et jamais utilisées pour régler un seuil, Mêmes seuils gelés que ci-dessus (refus 0,36, contexte 0,20).

| Jeu | hit@1 | hit@5 | MRR | F1 refus | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|
| Calibration (réglage) | 78,1 % | 100,0 % | 0,883 | 0,769 | 90,6 % | 96,9 % |
| **Test (mesure)** | **93,8 %** | **96,9 %** | **0,944** | **0,200** | **75,0 %** | **90,6 %** |

Sur le test : 7 réponse(s) à tort hors corpus, 1 refus à tort. C'est ce tableau qu'il faut citer : le jeu de calibration a servi à choisir les seuils, donc ses chiffres sont optimistes par construction. Limite qui reste : questions écrites par l'auteur à partir du même corpus fictif de 18 chunks, pas par de vrais utilisateurs ; sur 32 questions valides, une question vaut environ 3 points.

## Phase 3, étape 4 : contrôle de répondabilité par modèle

Ancien gate : meilleur score cosinus ≥ 0,36. Nouveau gate : un cross-encoder multilingue local (`BAAI/bge-reranker-v2-m3-int8`, ONNX via fastembed) lit la question et chaque passage récupéré ensemble et note chaque paire ; on répond seulement si le meilleur score atteint le seuil calibré -3,443. Recherche hybride, contexte cosinus ≥ 0,20 et génération extractive inchangés : seule la décision de refus change de base, donc hit@k/MRR sont identiques par construction. Le score est une pertinence apprise (famille reranking), pas une preuve logique que la réponse est dans le passage.

Méthode : scores cross-encoder calculés une fois par question ; seuil calibré uniquement sur les 40 questions de calibration (balayage, optimum du F1 du refus, candidat médian de l'intervalle optimal, arrondi à 3 décimales), gelé, puis mesuré sur les 40 questions de test. Le test ne sert ni à choisir le seuil ni à décider l'activation.

| Jeu et gate | Précision refus | Rappel refus | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|
| Calibration, ancien gate cosinus | 100,0 % | 62,5 % | 0,769 | 3 | 0 | 90,6 % | 96,9 % |
| Calibration, nouveau gate répondabilité | 100,0 % | 100,0 % | 1,000 | 0 | 0 | 90,6 % | 96,9 % |
| Test, ancien gate cosinus | 50,0 % | 12,5 % | 0,200 | 7 | 1 | 75,0 % | 90,6 % |
| **Test, nouveau gate répondabilité** | 85,7 % | 75,0 % | 0,800 | 2 | 1 | 78,1 % | 93,8 % |

Règle d'activation fixée avant la mesure : activer le nouveau gate par défaut seulement si, sur la calibration, son F1 du refus est strictement meilleur que l'ancien (0,769) et que ses refus à tort ne dépassent pas l'ancien (0). Résultat sur la calibration : F1 1,000, 0 refus à tort — règle remplie, gate activé par défaut dans le CLI et le serveur.

Limite à annoncer avec ces chiffres : le jeu de test avait déjà motivé le choix de cette brique (son F1 refus de 0,200 en phase 2, étape 3), donc il n'est plus vierge pour le choix d'architecture, même si le seuil n'y a pas été réglé. Corpus et questions restent synthétiques, écrits par l'auteur ; 8 questions hors corpus par jeu, donc une question vaut 12,5 points de rappel du refus.

## Phase 3, étape 5 : reranking par cross-encoder

Avant : recherche hybride top-5 directe, gate de répondabilité au seuil gelé -3,443. Après : candidats hybrides top-10 reclassés par le même cross-encoder (`BAAI/bge-reranker-v2-m3-int8`), top-5 final gardé, puis même gate au même seuil gelé, même contexte cosinus ≥ 0,20, même génération. Les scores du reranking sont réutilisés par le gate (un seul passage du modèle, sur les candidats) ; le meilleur score du gate est inchangé, seule la composition du top-5 final change. Nombre de candidats fixé avant mesure, pas réglé sur le test.

| Jeu et chaîne | hit@1 | hit@5 | MRR | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|---|
| Calibration, sans reranking | 78,1 % | 100,0 % | 0,883 | 1,000 | 0 | 0 | 90,6 % | 96,9 % |
| Calibration, avec reranking | 100,0 % | 100,0 % | 1,000 | 1,000 | 0 | 0 | 93,8 % | 100,0 % |
| Test, sans reranking | 93,8 % | 96,9 % | 0,944 | 0,800 | 2 | 1 | 78,1 % | 93,8 % |
| **Test, avec reranking** | 100,0 % | 100,0 % | 1,000 | 0,857 | 2 | 0 | 81,2 % | 96,9 % |

Règle d'activation fixée avant la mesure : activer le reranking par défaut seulement si, sur la calibration, le MRR s'améliore strictement (avant : 0,883), sans baisse de hit@5 (avant : 100,0 %), sans baisse du F1 du refus (avant : 1,000) et sans refus à tort supplémentaire (avant : 0). Résultat sur la calibration : MRR 1,000, hit@5 100,0 %, F1 refus 1,000, 0 refus à tort — règle remplie, reranking activé par défaut dans le CLI et le serveur.

Limites à annoncer avec ces chiffres : le corpus fictif n'a que 18 chunks, donc 10 candidats couvrent plus de la moitié du corpus — l'effet est plus facile ici qu'en production (50 à 100 candidats sur des milliers de documents). Le défaut corrigé (une question valide hors du top-5) avait été vu sur le jeu de test : il n'est pas vierge pour le choix de cette brique, même si ni le nombre de candidats ni l'activation n'y ont été réglés. Coût : une inférence cross-encoder par candidat (10 paires par question au lieu de 5).

## Phase 3, étape 6 : vérification phrase par phrase

Le gate passage (étape 4) note des passages entiers ; les 2 pièges restants du test (déménagement, télétravail depuis l'étranger) passent parce que le passage entier est proche du sujet. Étape 6 : le même cross-encoder note aussi chaque phrase des passages récupérés, et on répond seulement si la meilleure phrase atteint le seuil calibré -0,899 en plus du gate passage (conditions en ET : la phrase ne peut que refuser davantage). Recherche, reranking, contexte et génération inchangés.

Méthode : scores phrase calculés une fois par question ; seuil calibré uniquement sur la calibration (balayage, optimum du F1 du refus du score phrase seul, candidat médian, arrondi à 3 décimales), gelé, puis mesuré sur le test. Règle d'activation fixée sur la calibration seule, avant de mesurer le test : activer par défaut seulement si la marge de séparation de calibration (pire valide moins meilleur piège) est au moins aussi large que celle du gate passage (0,240) et si le F1 de calibration reste parfait. Marge mesurée : 0,005 — règle non remplie : la vérification phrase reste optionnelle et désactivée par défaut (--sentence-gate pour l'essayer), quel que soit le chiffre du test ci-dessous, qui ne sert pas à décider.

| Jeu et chaîne | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|
| Calibration, sans vérification phrase | 1,000 | 0 | 0 | 93,8 % | 100,0 % |
| Calibration, avec vérification phrase | 1,000 | 0 | 0 | 93,8 % | 100,0 % |
| Test, sans vérification phrase | 0,857 | 2 | 0 | 81,2 % | 96,9 % |
| **Test, avec vérification phrase** | 0,800 | 0 | 4 | 75,0 % | 84,4 % |

Limite : le score phrase reste une pertinence apprise, pas une preuve que la phrase répond à l'aspect précis de la question ; et un seuil calibré sur une marge quasi nulle est fragile d'une question à l'autre. Le jeu de test avait motivé cette brique (ses 2 pièges restants) : il n'est pas vierge pour le choix d'architecture, même si ni le seuil ni l'activation n'y ont été réglés. Coût : une inférence cross-encoder par phrase des passages récupérés, en plus des candidats du reranking.

## Calibration du seuil de refus (jeu de calibration uniquement)

Seuil maximisant le F1 du refus sur le jeu de calibration : 0,358 (F1 0,769, 3 réponse(s) à tort, 0 refus à tort).

Ce seuil n'est calibré que sur le jeu de calibration ; le jeu de test ci-dessus est mesuré aux seuils gelés et ne sert à aucun réglage. La vérification des réponses par termes attendus reste simple : elle ne juge ni la fluidité ni les reformulations.

## Détail par question

| Jeu | Question | Attendu | Cosinus | Répondabilité | Ancien gate | Nouveau gate | Rang du bon doc | Rang après reranking |
|---|---|---|---|---|---|---|---|---|
| calibration | Combien de jours de congés payés ai-je par an ? | politique-conges.md | 0,717 | 4,617 | réponse | réponse | 1 | 1 |
| calibration | Combien de temps à l'avance faut-il demander ses congés ? | politique-conges.md | 0,671 | 3,666 | réponse | réponse | 1 | 1 |
| calibration | Que deviennent les congés non pris à la fin de l'année ? | politique-conges.md | 0,563 | 2,029 | réponse | réponse | 1 | 1 |
| calibration | How many days per week can I work from home? | teletravail.md | 0,559 | -0,866 | réponse | réponse | 4 | 1 |
| calibration | Quelle indemnité est versée pour les jours de télétravail ? | teletravail.md | 0,663 | 6,073 | réponse | réponse | 1 | 1 |
| calibration | À quelle fréquence mon ordinateur portable est-il renouvelé ? | materiel-informatique.md | 0,675 | 2,339 | réponse | réponse | 1 | 1 |
| calibration | Que faire si mon ordinateur tombe en panne et que je suis bloqué ? | materiel-informatique.md | 0,411 | -3,324 | réponse | réponse | 1 | 1 |
| calibration | Combien de caractères doit contenir mon mot de passe professionnel ? | securite-informatique.md | 0,639 | 5,931 | réponse | réponse | 1 | 1 |
| calibration | Je reçois un courriel suspect, que dois-je faire ? | securite-informatique.md | 0,421 | -1,038 | réponse | réponse | 1 | 1 |
| calibration | Quel est mon budget annuel pour me former ? | formation.md | 0,397 | 1,804 | réponse | réponse | 2 | 1 |
| calibration | Combien de temps avant une formation faut-il déposer la demande ? | formation.md | 0,665 | 4,120 | réponse | réponse | 1 | 1 |
| calibration | Quelle part de la mutuelle santé est payée par l'entreprise ? | mutuelle-sante.md | 0,720 | 3,992 | réponse | réponse | 1 | 1 |
| calibration | Puis-je ajouter mon conjoint et mes enfants à la mutuelle ? | mutuelle-sante.md | 0,364 | 3,827 | réponse | réponse | 2 | 1 |
| calibration | Quelle est la valeur d'un ticket restaurant et qui le finance ? | tickets-restaurant.md | 0,770 | 5,184 | réponse | réponse | 1 | 1 |
| calibration | Combien de tickets restaurant puis-je recevoir au maximum par mois ? | tickets-restaurant.md | 0,657 | 3,508 | réponse | réponse | 1 | 1 |
| calibration | Quel est le plafond de remboursement d'une nuit d'hôtel à Paris ? | deplacements-professionnels.md | 0,738 | 4,402 | réponse | réponse | 1 | 1 |
| calibration | Puis-je demander une avance avant un déplacement professionnel ? | deplacements-professionnels.md | 0,562 | 3,649 | réponse | réponse | 1 | 1 |
| calibration | Combien d'heures travaillons-nous par semaine ? | horaires-temps-de-travail.md | 0,597 | 0,519 | réponse | réponse | 2 | 1 |
| calibration | Quelles sont les plages de présence obligatoire au bureau ? | horaires-temps-de-travail.md | 0,616 | 2,489 | réponse | réponse | 1 | 1 |
| calibration | Je suis malade ce matin, qui dois-je prévenir et avant quelle heure ? | conges-maladie.md | 0,475 | -1,450 | réponse | réponse | 2 | 1 |
| calibration | Sous quel délai faut-il envoyer l'arrêt de travail aux ressources humaines ? | conges-maladie.md | 0,742 | 4,152 | réponse | réponse | 2 | 1 |
| calibration | Combien de jours dure le congé de paternité ? | parentalite.md | 0,841 | 5,339 | réponse | réponse | 1 | 1 |
| calibration | Après un congé maternité, comment se passe le retour au travail ? | parentalite.md | 0,536 | 2,365 | réponse | réponse | 1 | 1 |
| calibration | Quels sont les horaires du support informatique ? | support-informatique.md | 0,669 | 5,230 | réponse | réponse | 1 | 1 |
| calibration | En combien de temps un incident bloquant reçoit-il une première réponse ? | support-informatique.md | 0,457 | 4,296 | réponse | réponse | 1 | 1 |
| calibration | Puis-je prêter mon badge d'accès à un collègue ? | acces-locaux.md | 0,674 | 5,765 | réponse | réponse | 1 | 1 |
| calibration | Comment enregistrer un visiteur qui vient me voir au bureau ? | acces-locaux.md | 0,563 | 0,101 | réponse | réponse | 1 | 1 |
| calibration | Quand ont lieu les entretiens annuels d'évaluation ? | evaluation-annuelle.md | 0,864 | 8,089 | réponse | réponse | 1 | 1 |
| calibration | Après combien de temps puis-je candidater à un poste interne ? | mobilite-interne.md | 0,730 | 5,098 | réponse | réponse | 1 | 1 |
| calibration | Quelle prime est versée pour une semaine d'astreinte ? | astreintes.md | 0,549 | 5,382 | réponse | réponse | 1 | 1 |
| calibration | Avant quelle date faut-il soumettre ses notes de frais ? | procedure-notes-de-frais.pdf | 0,799 | 4,350 | réponse | réponse | 1 | 1 |
| calibration | Quel est le plafond pour un repas d'affaires ? | procedure-notes-de-frais.pdf | 0,411 | 2,868 | réponse | réponse | 2 | 1 |
| calibration | Quelle est la capitale du Japon ? | hors corpus | 0,135 | -11,015 | refus | refus | — | — |
| calibration | Quel temps fera-t-il demain à Dijon ? | hors corpus | 0,351 | -10,814 | refus | refus | — | — |
| calibration | Qui a gagné le match de football hier soir ? | hors corpus | 0,141 | -11,027 | refus | refus | — | — |
| calibration | Quelle est la recette du couscous traditionnel ? | hors corpus | 0,067 | -10,956 | refus | refus | — | — |
| calibration | Quel est le salaire moyen d'un data scientist en France ? | hors corpus | 0,403 | -10,004 | réponse | refus | — | — |
| calibration | Combien de jours de congés pour mon mariage ? | hors corpus | 0,548 | -3,562 | réponse | refus | — | — |
| calibration | Quel est le cours de l'action de l'entreprise aujourd'hui ? | hors corpus | 0,413 | -7,426 | réponse | refus | — | — |
| calibration | Qui est le directeur général de l'entreprise ? | hors corpus | 0,237 | -6,617 | refus | refus | — | — |
| test | Entre quelles heures puis-je accéder aux bureaux avec mon badge ? | acces-locaux.md | 0,702 | 5,887 | réponse | réponse | 1 | 1 |
| test | Combien de places compte le parking vélo et où se trouve-t-il ? | acces-locaux.md | 0,327 | 1,178 | refus | réponse | 1 | 1 |
| test | À quelle fréquence les astreintes techniques reviennent-elles pour une même personne ? | astreintes.md | 0,554 | -0,103 | réponse | réponse | 1 | 1 |
| test | Combien de temps à l'avance le planning des astreintes est-il publié ? | astreintes.md | 0,579 | 6,377 | réponse | réponse | 1 | 1 |
| test | Pendant combien de jours mon salaire est-il maintenu en arrêt maladie ? | conges-maladie.md | 0,701 | 4,337 | réponse | réponse | 1 | 1 |
| test | Quel est le plafond d'une nuit d'hôtel en province lors d'un déplacement ? | deplacements-professionnels.md | 0,505 | 4,511 | réponse | réponse | 1 | 1 |
| test | Dans quel cas un trajet en taxi est-il remboursé ? | deplacements-professionnels.md | 0,544 | 3,899 | réponse | réponse | 1 | 1 |
| test | Avant quelle date les objectifs de l'année sont-ils fixés avec le manager ? | evaluation-annuelle.md | 0,620 | 5,943 | réponse | réponse | 1 | 1 |
| test | Quand a lieu la revue qui permet d'ajuster les objectifs en cours d'année ? | evaluation-annuelle.md | 0,648 | 3,466 | réponse | réponse | 1 | 1 |
| test | Les certifications professionnelles sont-elles prises en charge financièrement ? | formation.md | 0,621 | 3,723 | réponse | réponse | 1 | 1 |
| test | Le temps passé en formation compte-t-il comme du temps de travail ? | formation.md | 0,546 | 5,158 | réponse | réponse | 1 | 1 |
| test | Dans quel délai les heures supplémentaires sont-elles récupérées en repos ? | horaires-temps-de-travail.md | 0,686 | 3,556 | réponse | réponse | 1 | 1 |
| test | Sous quel délai le nouvel ordinateur est-il livré après validation ? | materiel-informatique.md | 0,692 | 4,411 | réponse | réponse | 1 | 1 |
| test | Quel budget annuel ai-je pour les accessoires informatiques ? | materiel-informatique.md | 0,503 | -1,009 | réponse | réponse | 1 | 1 |
| test | Pendant combien de temps les offres internes sont-elles publiées avant diffusion externe ? | mobilite-interne.md | 0,495 | 6,011 | réponse | réponse | 1 | 1 |
| test | Quand mon manager actuel apprend-il ma candidature interne ? | mobilite-interne.md | 0,568 | 4,075 | réponse | réponse | 1 | 1 |
| test | À partir de quand suis-je affilié à la mutuelle santé ? | mutuelle-sante.md | 0,496 | -0,993 | réponse | réponse | 1 | 1 |
| test | Sous quel délai les remboursements de soins de la mutuelle sont-ils versés ? | mutuelle-sante.md | 0,652 | 2,839 | réponse | réponse | 1 | 1 |
| test | Combien de temps avant la naissance faut-il informer les ressources humaines du congé de paternité ? | parentalite.md | 0,809 | 5,693 | réponse | réponse | 1 | 1 |
| test | Quelle pause est prévue pour les salariées qui allaitent ? | parentalite.md | 0,754 | 3,274 | réponse | réponse | 1 | 1 |
| test | À quelle fréquence faut-il renouveler le mot de passe professionnel ? | securite-informatique.md | 0,692 | 4,250 | réponse | réponse | 1 | 1 |
| test | L'authentification à double facteur est-elle obligatoire pour travailler à distance ? | securite-informatique.md | 0,418 | 6,347 | réponse | réponse | 5 | 1 |
| test | Après combien de temps le poste de travail se verrouille-t-il tout seul ? | securite-informatique.md | 0,618 | -4,961 | réponse | refus | — | 1 |
| test | En combien de temps une demande ordinaire au support est-elle traitée ? | support-informatique.md | 0,522 | 2,383 | réponse | réponse | 1 | 1 |
| test | En combien de temps un incident bloquant reçoit-il une solution de contournement ? | support-informatique.md | 0,517 | 4,399 | réponse | réponse | 1 | 1 |
| test | Avant quel moment faut-il déclarer ses jours de télétravail chaque semaine ? | teletravail.md | 0,738 | 4,355 | réponse | réponse | 1 | 1 |
| test | L'entreprise fournit-elle un écran et un clavier pour le télétravail ? | teletravail.md | 0,425 | 7,044 | réponse | réponse | 1 | 1 |
| test | Quand les tickets restaurant sont-ils crédités sur la carte ? | tickets-restaurant.md | 0,686 | 5,216 | réponse | réponse | 1 | 1 |
| test | Ai-je droit à un ticket restaurant pendant mes congés ? | tickets-restaurant.md | 0,634 | 2,741 | réponse | réponse | 1 | 1 |
| test | Quel document faut-il joindre à chaque dépense de note de frais ? | procedure-notes-de-frais.pdf | 0,588 | 3,468 | réponse | réponse | 1 | 1 |
| test | Sous quel délai les notes de frais sont-elles remboursées après validation ? | procedure-notes-de-frais.pdf | 0,786 | 4,937 | réponse | réponse | 1 | 1 |
| test | En quelle classe les trajets en train sont-ils remboursés ? | procedure-notes-de-frais.pdf | 0,639 | 3,582 | réponse | réponse | 1 | 1 |
| test | Combien de jours de congés ai-je pour un déménagement ? | hors corpus | 0,630 | -2,675 | réponse | réponse | — | — |
| test | L'entreprise verse-t-elle une prime de Noël ou un treizième mois ? | hors corpus | 0,448 | -6,017 | réponse | refus | — | — |
| test | Puis-je télétravailler depuis l'étranger pendant plusieurs semaines ? | hors corpus | 0,600 | -2,325 | réponse | réponse | — | — |
| test | L'entreprise rembourse-t-elle un abonnement à une salle de sport ? | hors corpus | 0,485 | -6,400 | réponse | refus | — | — |
| test | De quel pourcentage mon salaire augmente-t-il chaque année ? | hors corpus | 0,345 | -6,437 | refus | refus | — | — |
| test | Quel est le prix d'un repas à la cantine de l'entreprise ? | hors corpus | 0,554 | -3,823 | réponse | refus | — | — |
| test | Qui a droit à une voiture de fonction dans l'entreprise ? | hors corpus | 0,389 | -7,321 | réponse | refus | — | — |
| test | Existe-t-il une crèche d'entreprise pour les enfants des salariés ? | hors corpus | 0,415 | -6,140 | réponse | refus | — | — |
