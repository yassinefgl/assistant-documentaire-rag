# Démo

Transcription réelle du 2026-12-23, serveur lancé en local sur le corpus de
démonstration (17 documents fictifs, 18 chunks), seuil de refus calibré à
0,36. Les scores sont ceux renvoyés par l'API ce jour-là.

## Lancer

```bash
docker compose up --build        # ou, sans Docker, voir le README
# puis ouvrir http://127.0.0.1:8000
```

`GET /health` → `{"status": "ok", "chunks": 18}`

## 1. Question dans le corpus : réponse citée

**« Combien de jours de congés payés ai-je par an ? »**

> Politique de congés — Entreprise fictive Chaque salarié dispose de
> 25 jours ouvrés de congés payés par an. [politique-conges.md, p. 1]
>
> Sources : [politique-conges.md, p. 1]

Meilleur score 0,717 (seuil 0,36). L'interface affiche aussi les autres
passages retenus au-dessus du seuil (horaires 0,633, congés maladie 0,580,
astreintes 0,523, mutuelle 0,471) : ils ont été vus par le générateur mais
non cités, ce qui se voit honnêtement.

## 2. Réponse dans un PDF, page 2

**« Quel est le plafond pour un repas d'affaires ? »**

> Ils ne sont pas attribués les jours de congés, de maladie ou de
> déplacement avec repas pris en charge par l'entreprise.
> [tickets-restaurant.md, p. 1]
> Plafonds et regles Les repas d'affaires sont rembourses jusqu'a
> 30 euros par personne. [procedure-notes-de-frais.pdf, p. 2]

Meilleur score 0,411. La bonne phrase est là, citée avec sa page de PDF,
mais une phrase voisine des tickets restaurant s'est glissée devant :
limite connue du générateur extractif, qui classe des phrases sans
comprendre la question comme le ferait un LLM.

## 3. Question hors corpus : refus motivé

**« Quelle est la capitale du Japon ? »**

> Je ne sais pas : je n'ai trouvé aucun passage pertinent dans les
> documents fournis pour répondre à cette question.

`refused: true`, meilleur score 0,135 < seuil 0,36, sources vides. Le
générateur n'est même pas appelé : le refus est décidé avant la
génération, sur le score de recherche.

## 4. Le cas qui échoue encore (assumé)

**« Combien de jours de congés pour mon mariage ? »**

Le corpus ne parle pas des congés pour mariage, mais la question est
proche du sujet : meilleur score 0,548, au-dessus du seuil. L'assistant
répond donc avec les congés payés et le congé de paternité — des passages
réels et cités, mais qui ne répondent pas à la question. C'est la limite
mesurée à l'étape 6 : un seuil sur le score seul ne distingue pas
« proche du sujet » de « la réponse est dans le document ». La suite
serait un contrôle de répondabilité au-delà du score, à mesurer sur un
jeu d'évaluation plus grand (voir `docs/evaluation.md`).

## Questions à essayer

- « Quelle part de la mutuelle santé est payée par l'entreprise ? »
- « How many days per week can I work from home? » (question en anglais,
  documents en français : le modèle d'embeddings est multilingue)
- « Quel temps fera-t-il demain à Dijon ? » (hors corpus)
- « Quel est le salaire moyen d'un data scientist en France ? » (piège
  proche du sujet, voir le cas 4)
