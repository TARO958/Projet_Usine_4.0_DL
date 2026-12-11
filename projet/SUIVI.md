# Suivi du projet Usine 4.0

Fichier de travail du groupe : qui fait quoi, ce qui est fait, ce qu'il reste à décider.
Cochez `[x]` quand une tâche est terminée, mettez votre prénom dans « Qui », et notez les décisions en bas.

**Rendu :** deux semaines après le Jour 6, 23 h 59, dernier commit poussé sur `main`.
**Date limite exacte :** ... (à compléter)

## Groupe

| Membre | Dossier TD | Branche | Partie principale |
|---|---|---|---|
| Charles Delpech | `charles_delpech/` | `charles` | ... |
| ... | ... | ... | ... |
| ... | ... | ... | ... |

---

## 0. Mise en place

| Tâche | Qui | Fait |
|---|---|---|
| Dépôt du groupe créé, relié au cours (`prof`), `uv sync` OK | Charles | [x] |
| `FranklinB13` ajouté en collaborateur | | [ ] |
| Composition du groupe + adresse du dépôt envoyées à l'enseignant | | [ ] |
| Chaque membre : clone, `uv sync`, sa branche | | [ ] |
| Chaque membre : NEU-DET dans `donnees/NEU/` (Kaggle, images + `.xml`) | | [ ] |
| Découpage commun vérifié : `tp.decoupage_neu()` → train 1080 / val 120 / test 600 | Charles | [x] |

## 1. Hypothèses de coût (à décider ensemble, avant les seuils)

Proposition de départ et raisonnement : voir [`HYPOTHESES.md`](HYPOTHESES.md). Reporter ici les valeurs retenues.

| Erreur | Coût retenu | Justification |
|---|---|---|
| Défaut de tôle non détecté (part chez le client) | 1 000 € | réclamation, tôle refusée, retour |
| Fausse alerte sur une tôle (contrôle manuel inutile) | 10 € | 1 à 2 min d'opérateur ; rapport FN/FP ≈ 100 |
| Panne de pompe non anticipée (arrêt, réparation) | 5 000 € | arrêt non planifié, réparation en urgence |
| Fausse alerte pompe (intervention inutile) | 100 € | 1 à 2 h de technicien ; rapport FN/FP ≈ 50 |
| Alerte pompe trop tardive (délai minimal utile) | comptée comme manquée | délai D à fixer après exploration de SKAB |

## 2. Partie 1 : inspection des tôles (type + position)

| Tâche | Qui | Fait |
|---|---|---|
| Choisir le découpage du problème (classifieur + détecteur, détecteur seul, autre) et le justifier | Charles| [✅] |
| Classification, référence sans DL (descripteurs + SVM / régression logistique), réglée sur la validation | Charles| [✅] |
| Classification DL (transfer learning : ResNet, EfficientNet, ViT…), réglée sur la validation | Charles| [✅ ] |
| Localisation, référence sans DL (seuillage par rapport au fond flouté) | Charles| [✅ ] |
| Localisation DL (YOLO fine-tuné, `voc_vers_yolo(..., parties=tp.decoupage_neu())`) | Charles| [✅ ] |
| Métriques type par type (rappel, précision, mAP par classe) | Charles| [✅ ] |
| Seuils issus des hypothèses de coût | Charles| [✅ ] |
| Analyse des cas d'échec (exemples d'images, confusions) | Charles| [X ] |
| Optionnel : robustesse (flou, éclairage, bruit) | Charles| [X] |


## 3. Partie 2 : défauts rares

| Tâche | Qui | Fait |
|---|---|---|
| Choisir la classe rare : `inclusion` | Samuel | [x] |
| La réduire à 15 images dans l'entraînement seulement | Samuel | [x] |
| Mesurer la perte avec la baseline SVM | Samuel | [x] |
| Tester la recherche classique du TD 4 | Samuel | [x] |
| Tester la recherche CLIP du TD 4 | Samuel | [x] |
| Mesurer les résultats sur la validation | Samuel | [x] |
| Mesurer les résultats finaux sur le test | Samuel | [x] |
| Sauvegarder les résultats dans un fichier JSON | Samuel | [x] |
| Intégrer les résultats dans le rapport | À faire | [ ] |
| Intégrer complètement la partie 2 dans le pipeline principal | À faire | [ ] |

## 4. Partie 3 : maintenance des pompes (SKAB)

| Tâche | Qui | Fait |
|---|---|---|
| Charger SKAB (`tp.charger_skab()`) et explorer les expériences | | [ ] |
| Découpage dans le temps, justifié (ce qui sert de « normal », sur quoi on teste) | | [ ] |
| Normalisation et statistiques calculées sur l'entraînement seul | | [ ] |
| Référence sans DL (z-score, résidu d'ACP, Isolation Forest…), réglée | | [ ] |
| Modèle DL (autoencodeur, LSTM, TCN…) | | [ ] |
| Seuil issu des hypothèses de coût | | [ ] |
| Analyse expérience par expérience : anomalies manquées, fausses alertes, délai avant la 1re alerte | | [ ] |

## 5. Pipeline et reproductibilité

| Tâche | Qui | Fait |
|---|---|---|
| Organisation du code dans `projet/` (scripts Python, pas de notebook) | | [ ] |
| Une commande qui relance tout, des données aux résultats sur le test | | [ ] |
| Sauvegardes (poids, calculs longs) dans `projet/` : relance en moins de 15 min | | [ ] |
| Code commenté | | [ ] |
| Mesure finale sur le test, une seule fois, à la fin | | [ ] |

## 6. Rendu

| Tâche | Qui | Fait |
|---|---|---|
| `README.md` du groupe : membres, installation, commande, durée mesurée, résultats, usage de l'IA | | [ ] |
| `projet/rapport.pdf` (10 pages max, pour la direction, recommandation pour chaque besoin) | | [ ] |
| Dernière ligne du rapport sur l'usage des outils d'IA | | [ ] |
| TD de chaque membre dans `prenom_nom/` avec leurs `.html` (ouverts et vérifiés) | | [ ] |
| Toutes les branches fusionnées dans `main` | | [ ] |
| Test final : clone dans un dossier vide + relance en suivant le README | | [ ] |

---

## Décisions prises

| Date | Décision | Pourquoi |
|---|---|---|
| 06/12 | Hypothèses de coût de `HYPOTHESES.md` retenues (tôles ≈ 100, pompes ≈ 50 ; mauvais type 50 €) | point de départ commun pour tous les seuils ; sensibilité à vérifier (÷2, ×2) |
| 06/12 | Fausses alertes comptées par boîte (IoU ≥ 0,3), comme au TD 2 | cohérent avec les TD et mesurable sur NEU (toutes les images ont un défaut) |
| 06/12 | Coût d'une fausse alerte maintenu à 10 € par boîte | seuil stable (0,03) même si le coût d'un oubli est doublé ; le nombre de boîtes en trop sera discuté comme limite |

## Questions à discuter

- Qui prend quelle partie ?
- Découpage du problème d'inspection : classifieur + détecteur, ou détecteur seul ?
- Quelle classe rare ?
- Quelles valeurs pour les hypothèses de coût ?
- Comment on s'organise pour fusionner dans `main` (Pull Requests, fréquence) ?

## Règles à ne pas oublier

- Tous les réglages se font sur la **validation** ; le **test** ne sert qu'une fois, à la fin.
- Un seul découpage NEU pour tout le projet : `tp.decoupage_neu()` (ne pas réutiliser le jeu YOLO du TD 2).
- Une image ne doit jamais être dans l'entraînement d'un modèle et dans le test d'un autre du même système.
- Les méthodes comparées le sont sur les mêmes données, avec la même métrique.
- SKAB : découper dans le temps, jamais au hasard.
- Pas de chiffre qui ne vienne d'une exécution.


## Passation — partie 2

La classe rare choisie est `inclusion`, avec seulement 15 images conservées dans l'entraînement. La validation contient toujours 120 images et le test 600 images.

Résultats finaux sur le test avec la métrique précision@5 :

- Recherche classique, entraînement complet : 46,7 % macro ; 75,0 % sur `inclusion`.
- Recherche classique, 15 images rares : 42,8 % macro ; 20,4 % sur `inclusion`.
- CLIP, entraînement complet : 99,2 % macro ; 98,4 % sur `inclusion`.
- CLIP, 15 images rares : 96,2 % macro ; 79,0 % sur `inclusion`.

La méthode CLIP conserve donc bien mieux ses performances avec peu d'images.

Fichiers concernés :

- `projet/p2_defauts_rares.py`
- `projet/resultats/p2_recherche_test.json`

Il reste à intégrer les résultats dans `README.md`, le rapport et éventuellement `lancer.py`.
