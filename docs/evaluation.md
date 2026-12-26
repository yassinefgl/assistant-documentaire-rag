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

## Calibration du seuil de refus (jeu de calibration uniquement)

Seuil maximisant le F1 du refus sur le jeu de calibration : 0,358 (F1 0,769, 3 réponse(s) à tort, 0 refus à tort).

Ce seuil n'est calibré que sur le jeu de calibration ; le jeu de test ci-dessus est mesuré aux seuils gelés et ne sert à aucun réglage. La vérification des réponses par termes attendus reste simple : elle ne juge ni la fluidité ni les reformulations.

## Détail par question

| Jeu | Question | Attendu | Meilleur score | Décision | Rang du bon doc |
|---|---|---|---|---|---|
| calibration | Combien de jours de congés payés ai-je par an ? | politique-conges.md | 0,717 | réponse | 1 |
| calibration | Combien de temps à l'avance faut-il demander ses congés ? | politique-conges.md | 0,671 | réponse | 1 |
| calibration | Que deviennent les congés non pris à la fin de l'année ? | politique-conges.md | 0,563 | réponse | 1 |
| calibration | How many days per week can I work from home? | teletravail.md | 0,559 | réponse | 4 |
| calibration | Quelle indemnité est versée pour les jours de télétravail ? | teletravail.md | 0,663 | réponse | 1 |
| calibration | À quelle fréquence mon ordinateur portable est-il renouvelé ? | materiel-informatique.md | 0,675 | réponse | 1 |
| calibration | Que faire si mon ordinateur tombe en panne et que je suis bloqué ? | materiel-informatique.md | 0,411 | réponse | 1 |
| calibration | Combien de caractères doit contenir mon mot de passe professionnel ? | securite-informatique.md | 0,639 | réponse | 1 |
| calibration | Je reçois un courriel suspect, que dois-je faire ? | securite-informatique.md | 0,421 | réponse | 1 |
| calibration | Quel est mon budget annuel pour me former ? | formation.md | 0,397 | réponse | 2 |
| calibration | Combien de temps avant une formation faut-il déposer la demande ? | formation.md | 0,665 | réponse | 1 |
| calibration | Quelle part de la mutuelle santé est payée par l'entreprise ? | mutuelle-sante.md | 0,720 | réponse | 1 |
| calibration | Puis-je ajouter mon conjoint et mes enfants à la mutuelle ? | mutuelle-sante.md | 0,364 | réponse | 2 |
| calibration | Quelle est la valeur d'un ticket restaurant et qui le finance ? | tickets-restaurant.md | 0,770 | réponse | 1 |
| calibration | Combien de tickets restaurant puis-je recevoir au maximum par mois ? | tickets-restaurant.md | 0,657 | réponse | 1 |
| calibration | Quel est le plafond de remboursement d'une nuit d'hôtel à Paris ? | deplacements-professionnels.md | 0,738 | réponse | 1 |
| calibration | Puis-je demander une avance avant un déplacement professionnel ? | deplacements-professionnels.md | 0,562 | réponse | 1 |
| calibration | Combien d'heures travaillons-nous par semaine ? | horaires-temps-de-travail.md | 0,597 | réponse | 2 |
| calibration | Quelles sont les plages de présence obligatoire au bureau ? | horaires-temps-de-travail.md | 0,616 | réponse | 1 |
| calibration | Je suis malade ce matin, qui dois-je prévenir et avant quelle heure ? | conges-maladie.md | 0,475 | réponse | 2 |
| calibration | Sous quel délai faut-il envoyer l'arrêt de travail aux ressources humaines ? | conges-maladie.md | 0,742 | réponse | 2 |
| calibration | Combien de jours dure le congé de paternité ? | parentalite.md | 0,841 | réponse | 1 |
| calibration | Après un congé maternité, comment se passe le retour au travail ? | parentalite.md | 0,536 | réponse | 1 |
| calibration | Quels sont les horaires du support informatique ? | support-informatique.md | 0,669 | réponse | 1 |
| calibration | En combien de temps un incident bloquant reçoit-il une première réponse ? | support-informatique.md | 0,457 | réponse | 1 |
| calibration | Puis-je prêter mon badge d'accès à un collègue ? | acces-locaux.md | 0,674 | réponse | 1 |
| calibration | Comment enregistrer un visiteur qui vient me voir au bureau ? | acces-locaux.md | 0,563 | réponse | 1 |
| calibration | Quand ont lieu les entretiens annuels d'évaluation ? | evaluation-annuelle.md | 0,864 | réponse | 1 |
| calibration | Après combien de temps puis-je candidater à un poste interne ? | mobilite-interne.md | 0,730 | réponse | 1 |
| calibration | Quelle prime est versée pour une semaine d'astreinte ? | astreintes.md | 0,549 | réponse | 1 |
| calibration | Avant quelle date faut-il soumettre ses notes de frais ? | procedure-notes-de-frais.pdf | 0,799 | réponse | 1 |
| calibration | Quel est le plafond pour un repas d'affaires ? | procedure-notes-de-frais.pdf | 0,411 | réponse | 2 |
| calibration | Quelle est la capitale du Japon ? | hors corpus | 0,135 | refus | — |
| calibration | Quel temps fera-t-il demain à Dijon ? | hors corpus | 0,351 | refus | — |
| calibration | Qui a gagné le match de football hier soir ? | hors corpus | 0,141 | refus | — |
| calibration | Quelle est la recette du couscous traditionnel ? | hors corpus | 0,067 | refus | — |
| calibration | Quel est le salaire moyen d'un data scientist en France ? | hors corpus | 0,403 | réponse | — |
| calibration | Combien de jours de congés pour mon mariage ? | hors corpus | 0,548 | réponse | — |
| calibration | Quel est le cours de l'action de l'entreprise aujourd'hui ? | hors corpus | 0,413 | réponse | — |
| calibration | Qui est le directeur général de l'entreprise ? | hors corpus | 0,237 | refus | — |
| test | Entre quelles heures puis-je accéder aux bureaux avec mon badge ? | acces-locaux.md | 0,702 | réponse | 1 |
| test | Combien de places compte le parking vélo et où se trouve-t-il ? | acces-locaux.md | 0,327 | refus | 1 |
| test | À quelle fréquence les astreintes techniques reviennent-elles pour une même personne ? | astreintes.md | 0,554 | réponse | 1 |
| test | Combien de temps à l'avance le planning des astreintes est-il publié ? | astreintes.md | 0,579 | réponse | 1 |
| test | Pendant combien de jours mon salaire est-il maintenu en arrêt maladie ? | conges-maladie.md | 0,701 | réponse | 1 |
| test | Quel est le plafond d'une nuit d'hôtel en province lors d'un déplacement ? | deplacements-professionnels.md | 0,505 | réponse | 1 |
| test | Dans quel cas un trajet en taxi est-il remboursé ? | deplacements-professionnels.md | 0,544 | réponse | 1 |
| test | Avant quelle date les objectifs de l'année sont-ils fixés avec le manager ? | evaluation-annuelle.md | 0,620 | réponse | 1 |
| test | Quand a lieu la revue qui permet d'ajuster les objectifs en cours d'année ? | evaluation-annuelle.md | 0,648 | réponse | 1 |
| test | Les certifications professionnelles sont-elles prises en charge financièrement ? | formation.md | 0,621 | réponse | 1 |
| test | Le temps passé en formation compte-t-il comme du temps de travail ? | formation.md | 0,546 | réponse | 1 |
| test | Dans quel délai les heures supplémentaires sont-elles récupérées en repos ? | horaires-temps-de-travail.md | 0,686 | réponse | 1 |
| test | Sous quel délai le nouvel ordinateur est-il livré après validation ? | materiel-informatique.md | 0,692 | réponse | 1 |
| test | Quel budget annuel ai-je pour les accessoires informatiques ? | materiel-informatique.md | 0,503 | réponse | 1 |
| test | Pendant combien de temps les offres internes sont-elles publiées avant diffusion externe ? | mobilite-interne.md | 0,495 | réponse | 1 |
| test | Quand mon manager actuel apprend-il ma candidature interne ? | mobilite-interne.md | 0,568 | réponse | 1 |
| test | À partir de quand suis-je affilié à la mutuelle santé ? | mutuelle-sante.md | 0,496 | réponse | 1 |
| test | Sous quel délai les remboursements de soins de la mutuelle sont-ils versés ? | mutuelle-sante.md | 0,652 | réponse | 1 |
| test | Combien de temps avant la naissance faut-il informer les ressources humaines du congé de paternité ? | parentalite.md | 0,809 | réponse | 1 |
| test | Quelle pause est prévue pour les salariées qui allaitent ? | parentalite.md | 0,754 | réponse | 1 |
| test | À quelle fréquence faut-il renouveler le mot de passe professionnel ? | securite-informatique.md | 0,692 | réponse | 1 |
| test | L'authentification à double facteur est-elle obligatoire pour travailler à distance ? | securite-informatique.md | 0,418 | réponse | 5 |
| test | Après combien de temps le poste de travail se verrouille-t-il tout seul ? | securite-informatique.md | 0,618 | réponse | — |
| test | En combien de temps une demande ordinaire au support est-elle traitée ? | support-informatique.md | 0,522 | réponse | 1 |
| test | En combien de temps un incident bloquant reçoit-il une solution de contournement ? | support-informatique.md | 0,517 | réponse | 1 |
| test | Avant quel moment faut-il déclarer ses jours de télétravail chaque semaine ? | teletravail.md | 0,738 | réponse | 1 |
| test | L'entreprise fournit-elle un écran et un clavier pour le télétravail ? | teletravail.md | 0,425 | réponse | 1 |
| test | Quand les tickets restaurant sont-ils crédités sur la carte ? | tickets-restaurant.md | 0,686 | réponse | 1 |
| test | Ai-je droit à un ticket restaurant pendant mes congés ? | tickets-restaurant.md | 0,634 | réponse | 1 |
| test | Quel document faut-il joindre à chaque dépense de note de frais ? | procedure-notes-de-frais.pdf | 0,588 | réponse | 1 |
| test | Sous quel délai les notes de frais sont-elles remboursées après validation ? | procedure-notes-de-frais.pdf | 0,786 | réponse | 1 |
| test | En quelle classe les trajets en train sont-ils remboursés ? | procedure-notes-de-frais.pdf | 0,639 | réponse | 1 |
| test | Combien de jours de congés ai-je pour un déménagement ? | hors corpus | 0,630 | réponse | — |
| test | L'entreprise verse-t-elle une prime de Noël ou un treizième mois ? | hors corpus | 0,448 | réponse | — |
| test | Puis-je télétravailler depuis l'étranger pendant plusieurs semaines ? | hors corpus | 0,600 | réponse | — |
| test | L'entreprise rembourse-t-elle un abonnement à une salle de sport ? | hors corpus | 0,485 | réponse | — |
| test | De quel pourcentage mon salaire augmente-t-il chaque année ? | hors corpus | 0,345 | refus | — |
| test | Quel est le prix d'un repas à la cantine de l'entreprise ? | hors corpus | 0,554 | réponse | — |
| test | Qui a droit à une voiture de fonction dans l'entreprise ? | hors corpus | 0,389 | réponse | — |
| test | Existe-t-il une crèche d'entreprise pour les enfants des salariés ? | hors corpus | 0,415 | réponse | — |
