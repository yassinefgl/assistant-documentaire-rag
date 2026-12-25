# Rapport d'évaluation

Jeu : 40 questions étiquetées (32 dans le corpus, 8 hors corpus), corpus de démonstration de 18 chunks, recherche hybride BM25 + sémantique (fusion RRF) top-5, embeddings multilingues locaux, génération extractive. Le seuil de refus compare toujours le score cosinus, pas le score de fusion ; le seuil de contexte, plus bas, filtre les passages donnés au générateur une fois le refus passé.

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

## Calibration du seuil de refus

Seuil maximisant le F1 du refus sur ce jeu : 0,358 (F1 0,769, 3 réponse(s) à tort, 0 refus à tort).

Limite assumée : le seuil est calibré sur le même jeu que celui qui sert à le mesurer, donc ce F1 calibré est optimiste. Avec 40 questions, un découpage calibration/test serait trop instable ; la suite honnête est un jeu plus grand, étiqueté à partir de vraies questions d'utilisateurs, avec un jeu de test jamais utilisé pendant la calibration. La vérification des réponses par termes attendus est aussi simple : elle ne juge ni la fluidité ni les reformulations.

## Détail par question

| Question | Attendu | Meilleur score | Décision | Rang du bon doc |
|---|---|---|---|---|
| Combien de jours de congés payés ai-je par an ? | politique-conges.md | 0,717 | réponse | 1 |
| Combien de temps à l'avance faut-il demander ses congés ? | politique-conges.md | 0,671 | réponse | 1 |
| Que deviennent les congés non pris à la fin de l'année ? | politique-conges.md | 0,563 | réponse | 1 |
| How many days per week can I work from home? | teletravail.md | 0,559 | réponse | 4 |
| Quelle indemnité est versée pour les jours de télétravail ? | teletravail.md | 0,663 | réponse | 1 |
| À quelle fréquence mon ordinateur portable est-il renouvelé ? | materiel-informatique.md | 0,675 | réponse | 1 |
| Que faire si mon ordinateur tombe en panne et que je suis bloqué ? | materiel-informatique.md | 0,411 | réponse | 1 |
| Combien de caractères doit contenir mon mot de passe professionnel ? | securite-informatique.md | 0,639 | réponse | 1 |
| Je reçois un courriel suspect, que dois-je faire ? | securite-informatique.md | 0,421 | réponse | 1 |
| Quel est mon budget annuel pour me former ? | formation.md | 0,397 | réponse | 2 |
| Combien de temps avant une formation faut-il déposer la demande ? | formation.md | 0,665 | réponse | 1 |
| Quelle part de la mutuelle santé est payée par l'entreprise ? | mutuelle-sante.md | 0,720 | réponse | 1 |
| Puis-je ajouter mon conjoint et mes enfants à la mutuelle ? | mutuelle-sante.md | 0,364 | réponse | 2 |
| Quelle est la valeur d'un ticket restaurant et qui le finance ? | tickets-restaurant.md | 0,770 | réponse | 1 |
| Combien de tickets restaurant puis-je recevoir au maximum par mois ? | tickets-restaurant.md | 0,657 | réponse | 1 |
| Quel est le plafond de remboursement d'une nuit d'hôtel à Paris ? | deplacements-professionnels.md | 0,738 | réponse | 1 |
| Puis-je demander une avance avant un déplacement professionnel ? | deplacements-professionnels.md | 0,562 | réponse | 1 |
| Combien d'heures travaillons-nous par semaine ? | horaires-temps-de-travail.md | 0,597 | réponse | 2 |
| Quelles sont les plages de présence obligatoire au bureau ? | horaires-temps-de-travail.md | 0,616 | réponse | 1 |
| Je suis malade ce matin, qui dois-je prévenir et avant quelle heure ? | conges-maladie.md | 0,475 | réponse | 2 |
| Sous quel délai faut-il envoyer l'arrêt de travail aux ressources humaines ? | conges-maladie.md | 0,742 | réponse | 2 |
| Combien de jours dure le congé de paternité ? | parentalite.md | 0,841 | réponse | 1 |
| Après un congé maternité, comment se passe le retour au travail ? | parentalite.md | 0,536 | réponse | 1 |
| Quels sont les horaires du support informatique ? | support-informatique.md | 0,669 | réponse | 1 |
| En combien de temps un incident bloquant reçoit-il une première réponse ? | support-informatique.md | 0,457 | réponse | 1 |
| Puis-je prêter mon badge d'accès à un collègue ? | acces-locaux.md | 0,674 | réponse | 1 |
| Comment enregistrer un visiteur qui vient me voir au bureau ? | acces-locaux.md | 0,563 | réponse | 1 |
| Quand ont lieu les entretiens annuels d'évaluation ? | evaluation-annuelle.md | 0,864 | réponse | 1 |
| Après combien de temps puis-je candidater à un poste interne ? | mobilite-interne.md | 0,730 | réponse | 1 |
| Quelle prime est versée pour une semaine d'astreinte ? | astreintes.md | 0,549 | réponse | 1 |
| Avant quelle date faut-il soumettre ses notes de frais ? | procedure-notes-de-frais.pdf | 0,799 | réponse | 1 |
| Quel est le plafond pour un repas d'affaires ? | procedure-notes-de-frais.pdf | 0,411 | réponse | 2 |
| Quelle est la capitale du Japon ? | hors corpus | 0,135 | refus | — |
| Quel temps fera-t-il demain à Dijon ? | hors corpus | 0,351 | refus | — |
| Qui a gagné le match de football hier soir ? | hors corpus | 0,141 | refus | — |
| Quelle est la recette du couscous traditionnel ? | hors corpus | 0,067 | refus | — |
| Quel est le salaire moyen d'un data scientist en France ? | hors corpus | 0,403 | réponse | — |
| Combien de jours de congés pour mon mariage ? | hors corpus | 0,548 | réponse | — |
| Quel est le cours de l'action de l'entreprise aujourd'hui ? | hors corpus | 0,413 | réponse | — |
| Qui est le directeur général de l'entreprise ? | hors corpus | 0,237 | refus | — |
