# Évaluation sur jeu de test vierge v2 (étape 7)

Jeu : 40 questions (32 dans le corpus, 8 hors corpus, toutes des pièges proches du sujet), écrites le 2026-12-31 en reformulations et scénarios (dont 2 en anglais), figées avant la première mesure (SHA-256 du fichier : `d086ed32f26d3f1a33dd03578330309282076ac90b3675de1ecddb1c4f8e793b`). Corpus fictif de 18 chunks. Chaîne par défaut mesurée telle quelle, sans aucun réglage : recherche hybride BM25 + sémantique, candidats top-10 reclassés par le cross-encoder, top-5 final, gate de répondabilité au seuil gelé -3,443, contexte cosinus ≥ 0,20, génération extractive, vérification phrase désactivée (étape 6).

| Jeu | hit@1 | hit@5 | MRR | F1 refus | Réponses à tort | Refus à tort | Réponses exactes | Citations exactes |
|---|---|---|---|---|---|---|---|---|
| **Test v2 vierge** | **96,9 %** | **100,0 %** | **0,984** | **0,435** | 3 | 10 | **50,0 %** | **65,6 %** |

Refus : précision 33,3 %, rappel 62,5 %. Sur 32 questions valides, une question vaut environ 3 points ; sur 8 pièges, une question vaut 12,5 points de rappel du refus. Questions toujours écrites par l'auteur à partir du même corpus fictif, pas par de vrais utilisateurs : c'est une mesure de généralisation à des formulations nouvelles, pas une performance en production.

## Détail par question

| Question | Attendu | Cosinus | Répondabilité | Décision | Rang du bon doc | Réponse exacte |
|---|---|---|---|---|---|---|
| Je n'ai pas pris toutes mes vacances cette année : est-ce que je peux les reporter en janvier, ou je les perds ? | politique-conges.md | 0,409 | -5,313 | refus | 1 | non |
| Mon chef doit valider mes vacances : combien de temps avant de partir je dois faire la demande ? | politique-conges.md | 0,671 | -1,288 | réponse | 1 | non |
| Can I work from my apartment three days a week, or is there a lower limit? | teletravail.md | 0,510 | -4,186 | refus | 1 | non |
| Pour bosser de chez moi, qui paie ma connexion internet à la maison ? | teletravail.md | 0,457 | -2,853 | réponse | 1 | oui |
| Mon PC portable a trois ans, je peux déjà demander à le changer ? | materiel-informatique.md | 0,500 | -4,734 | refus | 1 | non |
| Je veux un casque et une souris : il y a un plafond par an pour ce genre d'achats ? | materiel-informatique.md | 0,397 | -0,923 | réponse | 1 | oui |
| On m'a envoyé un lien bizarre par mail, je clique ou je fais autre chose ? | securite-informatique.md | 0,316 | -5,138 | refus | 1 | non |
| Je pars en pause déjeuner sans fermer ma session : au bout de combien de temps ça se bloque tout seul ? | securite-informatique.md | 0,532 | -8,747 | refus | 1 | non |
| Je veux suivre un cours qui n'est pas dans le catalogue de l'entreprise : c'est possible avec mon budget ? | formation.md | 0,480 | -1,208 | réponse | 1 | oui |
| Si je passe une certification prévue dans mon plan de développement, je paie une partie de ma poche ? | formation.md | 0,540 | -4,688 | refus | 1 | non |
| Je viens d'arriver dans l'entreprise : je dois attendre combien de temps avant d'être couvert par la mutuelle ? | mutuelle-sante.md | 0,561 | -0,504 | réponse | 1 | oui |
| Après un soin, en combien de temps l'argent de la mutuelle arrive sur mon compte ? | mutuelle-sante.md | 0,542 | -3,092 | réponse | 1 | non |
| Sur mes tickets resto, quelle part je paie moi-même ? | tickets-restaurant.md | 0,595 | -2,931 | réponse | 1 | oui |
| Je suis en déplacement et l'entreprise paie déjà mon repas : je reçois quand même un ticket ce jour-là ? | tickets-restaurant.md | 0,571 | -1,960 | réponse | 1 | oui |
| Je dois dormir à Lyon pour le travail : l'hôtel peut coûter jusqu'à combien, petit-déjeuner compris ? | deplacements-professionnels.md | 0,709 | -1,477 | réponse | 1 | oui |
| L'hôtel que je veux dépasse le plafond autorisé : je peux le réserver quand même ? | deplacements-professionnels.md | 0,547 | -2,434 | réponse | 1 | non |
| Je peux arriver au bureau à 10 h si je finis plus tard le soir ? | horaires-temps-de-travail.md | 0,531 | -4,445 | refus | 1 | non |
| Mon manager me demande de rester tard : qui doit valider ces heures en plus, et avant quand ? | horaires-temps-de-travail.md | 0,585 | 2,087 | réponse | 1 | oui |
| Je me réveille malade un lundi : je préviens qui, et avant quelle heure ? | conges-maladie.md | 0,519 | -0,949 | réponse | 1 | oui |
| Ça fait deux ans que je suis là et je tombe malade : mon salaire continue d'être versé en entier combien de temps ? | conges-maladie.md | 0,488 | -4,445 | refus | 1 | non |
| Bébé arrive bientôt : combien de jours je peux prendre, et il y en a des obligatoires juste après la naissance ? | parentalite.md | 0,632 | 2,261 | réponse | 1 | oui |
| Je reprends après mon congé parental : on se voit avec mon manager pour en parler ? | parentalite.md | 0,464 | 1,835 | réponse | 1 | oui |
| Un bug bloque toute mon équipe un matin : en combien de temps le support me répond, et en combien de temps j'ai une solution temporaire ? | support-informatique.md | 0,577 | -0,912 | réponse | 1 | non |
| Je demande l'installation d'un logiciel, rien d'urgent : ça prend combien de temps en général ? | support-informatique.md | 0,491 | -0,805 | réponse | 1 | oui |
| Un client vient me voir demain matin : je dois prévenir l'accueil combien de temps avant ? | acces-locaux.md | 0,529 | -4,661 | refus | 1 | non |
| Mon collègue a oublié son badge, je lui prête le mien pour la journée ? | acces-locaux.md | 0,543 | 0,256 | réponse | 1 | oui |
| En début d'année, on fait le point sur l'année passée avec mon manager : c'est entre quelles dates ? | evaluation-annuelle.md | 0,544 | -0,056 | réponse | 1 | oui |
| Mes objectifs de l'année, ils doivent être écrits dans l'outil RH avant quand ? | evaluation-annuelle.md | 0,581 | 3,431 | réponse | 1 | oui |
| Je veux changer d'équipe en interne : si ça marche, la passation avec mon ancien poste peut durer combien de temps ? | mobilite-interne.md | 0,651 | 0,201 | réponse | 1 | non |
| Je postule en interne, mon chef actuel est prévenu tout de suite ? | mobilite-interne.md | 0,473 | -1,009 | réponse | 1 | non |
| Pendant mon astreinte, on m'appelle la nuit et je travaille deux heures : c'est payé comment ? | astreintes.md | 0,481 | -0,411 | réponse | 1 | oui |
| How much extra money do I get for being on call for a week? | astreintes.md | 0,545 | -4,201 | refus | 2 | non |
| Combien de jours de congés ai-je si un de mes parents décède ? | hors corpus | 0,573 | -1,597 | réponse | — | — |
| Puis-je prendre un congé sans solde de trois mois pour voyager ? | hors corpus | 0,495 | -6,237 | refus | — | — |
| Combien de jours de RTT ai-je en plus de mes congés payés ? | hors corpus | 0,641 | -1,127 | réponse | — | — |
| L'entreprise rembourse-t-elle une chaise ergonomique pour mon bureau à la maison ? | hors corpus | 0,351 | -6,522 | refus | — | — |
| Quel pourcentage de mes lunettes la mutuelle rembourse-t-elle ? | hors corpus | 0,368 | -3,511 | refus | — | — |
| Existe-t-il une prime d'ancienneté après cinq ans dans l'entreprise ? | hors corpus | 0,397 | -3,120 | réponse | — | — |
| L'entreprise paie-t-elle une partie de mon abonnement de téléphone mobile personnel ? | hors corpus | 0,495 | -7,210 | refus | — | — |
| Puis-je réserver une place de parking pour ma voiture au bureau ? | hors corpus | 0,451 | -5,005 | refus | — | — |
