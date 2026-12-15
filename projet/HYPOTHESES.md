# Hypothèses de coût (retenues le 06/12, révisables)

> Brouillon de départ. Chaque chiffre est une **hypothèse**, pas une donnée de l'usine : on le choisit, on
> l'écrit, et les seuils en découlent. À modifier, puis à reformuler avec nos mots dans le rapport.

## Principe : ce qui compte, c'est le rapport des coûts

On ne connaît pas les vrais montants, mais un seuil ne dépend que du **rapport** entre le coût d'une erreur
manquée (faux négatif, FN) et celui d'une fausse alerte (faux positif, FP). Sur la **validation**, on choisit
le seuil qui minimise :

    coût total = C_FN × (nombre de FN) + C_FP × (nombre de FP)

puis on l'applique tel quel au test. On peut ajouter une contrainte de capacité : pas plus de N alertes par
poste, sinon les opérateurs n'en traitent plus aucune.

On vérifiera la sensibilité : le seuil change-t-il beaucoup si le rapport est divisé ou multiplié par 2 ?

## Besoin 1 : inspection des tôles

| Erreur | Coût supposé | Raisonnement |
|---|---|---|
| Défaut **manqué** (FN) : la tôle part chez le client | **1 000 €** | réclamation, tôle refusée, transport retour, image de marque |
| **Fausse alerte** (FP) : un opérateur revérifie une zone saine | **10 €** | une à deux minutes d'opérateur, petit ralentissement |
| **Mauvais type** de défaut (défaut bien vu, mal classé) | **50 €** | mauvais traitement ou mauvais diagnostic de la cause, corrigé en aval |
| Rapport C_FN / C_FP | **≈ 100** | on accepte beaucoup de fausses alertes pour rater peu de défauts |

Conséquences à en tirer :
- Métrique principale de la localisation : le **rappel** par type de défaut, au seuil choisi ; la précision
  (fausses alertes) en second.
- Le seuil de confiance du détecteur se choisit sur la validation avec le rapport ≈ 100.
- Option à discuter : tous les types de défauts ont-ils le même coût ? (par exemple une craquelure plus grave
  qu'une plaque). Si oui, un seul seuil ; sinon, un seuil par type.

**Limite à signaler dans le rapport :** dans NEU-DET, *toutes* les images contiennent un défaut. On ne peut
donc pas mesurer les fausses alertes sur des tôles saines, seulement les fausses boîtes sur des zones sans
défaut des images. Il faudra des images de tôles saines de la ligne avant de déployer.

## Besoin 2 : maintenance des pompes (SKAB)

| Erreur | Coût supposé | Raisonnement |
|---|---|---|
| Anomalie **manquée** (FN) : la pompe s'arrête sans prévenir | **5 000 €** | arrêt non planifié, production perdue, réparation en urgence |
| **Fausse alerte** (FP) : un technicien se déplace pour rien | **100 €** | une à deux heures de technicien |
| Rapport C_FN / C_FP | **≈ 50** | même ordre de grandeur que l'hypothèse du TD 3 |
| Alerte **trop tardive** | compte comme manquée | une alerte n'est utile que si elle arrive dans les **D** premières secondes de l'anomalie (D à fixer après exploration de SKAB) |

Conséquences à en tirer :
- On compte les erreurs **par expérience** (une anomalie vue ou manquée, nombre de fausses alertes en
  fonctionnement normal) plutôt que fenêtre par fenêtre.
- On mesure le **délai avant la première alerte** pour chaque anomalie.
- Seuil choisi sur la partie entraînement / validation (dans le temps), jamais sur le test.

## À décider en groupe

- [ ] Valider ou modifier les montants et les deux rapports (≈ 100 et ≈ 50).
- [ ] Un seuil commun ou un seuil par type de défaut ?
- [ ] Capacité d'alertes par poste (tôles) et par semaine (pompes) ?
- [ ] Valeur de D (délai utile pour les pompes), après avoir regardé la durée des anomalies dans SKAB.

## Compléments — Parties 2B et 3

### Défauts rares (NEU-DET)

Les hypothèses économiques de la partie 1 sont conservées :

- Défaut manqué : 1 000 €.
- Fausse boîte : 10 €.
- Mauvais type de défaut : 50 €.
- IoU minimale pour associer deux boîtes : 0,3.

La classe inclusion est réduite à 15 images nominales
dans l'entraînement. La validation et le test restent
inchangés.

Le seuil YOLO retenu sur la validation est de 0,05,
pour un coût simulé de 19 360 €.

Analyse de sensibilité :

| Facteur du coût FN | Seuil optimal | Coût |
|---|---:|---:|
| 0,5 | 0,05 | 13 360 € |
| 1 | 0,05 | 19 360 € |
| 2 | 0,02 | 25 960 € |

Limite : certaines images NEU-DET contiennent plusieurs
types de défauts dans leurs annotations XML. La réduction
à 15 images nominales ne garantit donc pas que seules
15 images contiennent une boîte de type inclusion.

### Maintenance des pompes (SKAB)

Les coûts retenus sont :

- Anomalie manquée ou détectée trop tard : 5 000 €.
- Fausse alerte : 100 €.

Le délai maximal de détection utile est fixé à D = 30 s
pour nos expérimentations. Les anomalies de validation
durent environ 420 secondes.

Cette valeur constitue une hypothèse opérationnelle,
à confirmer avec le groupe et les responsables industriels.

Une analyse de sensibilité est effectuée pour :

- D = 15, 30 et 60 secondes ;
- un coût FN divisé ou multiplié par deux.

Les alertes sont comptées par déclenchement et non
par fenêtre temporelle. Les anomalies sont évaluées
par épisode.

Tous les paramètres de décision sont déterminés sur
la validation avant l'évaluation finale du test.

Les coûts présentés sont simulés et ne constituent
pas des économies industrielles effectivement mesurées.