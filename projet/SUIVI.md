
# Suivi du projet Usine 4.0

Fichier de travail du groupe : répartition des tâches, suivi des
expérimentations, résultats et décisions prises.

**Rendu :** deux semaines après le Jour 6, à 23 h 59.
Le dernier commit doit être poussé sur `main`.

**Date limite exacte :** à compléter.

## Groupe

| Membre | Dossier TD | Branche | Partie principale |
|---|---|---|---|
| Charles Delpech | `charles_delpech/` | `charles` | Partie 1 : inspection des tôles |
| Samuel Zerrouk | `samuel_zerrouk/` (à ajouter) | À compléter | Partie 2A : recherche de défauts similaires |
| Wendpegre Kaboré | `wendpegre_kabore/` | `wendpegre` | Partie 2B et partie 3 |

---

## 0. Mise en place

| Tâche | Qui | Fait |
|---|---|---|
| Création du dépôt et liaison avec le dépôt du cours | Charles | [x] |
| Ajouter `FranklinB13` en collaborateur | Groupe | [ ] |
| Envoyer la composition du groupe et le lien du dépôt à l'enseignant | Groupe | [ ] |
| Cloner le dépôt et configurer les environnements | Groupe | [ ] |
| Télécharger les données NEU-DET | Groupe | [ ] |
| Télécharger et explorer SKAB | Wendpegre | [x] |
| Vérifier le découpage commun NEU : 1080/120/600 | Charles | [x] |
| Vérifier le découpage chronologique SKAB : 21/7/7 expériences | Wendpegre | [x] |

## 1. Hypothèses économiques

Les hypothèses détaillées sont disponibles dans
[`HYPOTHESES.md`](HYPOTHESES.md).

| Erreur | Coût retenu | Justification |
|---|---|---|
| Défaut de tôle non détecté | 1 000 € | Réclamation, retour, perte de production |
| Fausse boîte de détection | 10 € | Vérification supplémentaire par un opérateur |
| Mauvais type de défaut | 50 € | Mauvais diagnostic ou traitement |
| Anomalie de pompe manquée | 5 000 € | Arrêt non planifié et réparation |
| Fausse alerte de pompe | 100 € | Intervention inutile |
| Alerte de pompe trop tardive | Comptée comme manquée | Délai utile D = 30 s pour les expérimentations |

Le délai de 30 secondes reste une hypothèse opérationnelle
à confirmer en groupe.

Les coûts sont simulés et ne correspondent pas à des
données financières mesurées dans une usine.

Les seuils sont déterminés sur la validation, puis
appliqués au test sans modification.

Une analyse de sensibilité est réalisée en divisant
et en multipliant par deux le coût des faux négatifs.

---

## 2. Partie 1 : inspection des tôles

Responsable : Charles Delpech.

| Tâche | Qui | Fait |
|---|---|---|
| Choisir et justifier l'architecture du système | Charles | [x] |
| Classification classique : descripteurs et SVM | Charles | [x] |
| Classification DL : EfficientNet | Charles | [x] |
| Localisation classique par seuillage | Charles | [x] |
| Localisation DL avec YOLO | Charles | [x] |
| Réglage des modèles sur la validation | Charles | [x] |
| Comparaison des métriques par type de défaut | Charles | [x] |
| Optimisation économique des seuils | Charles | [x] |
| Analyse des cas d'échec | Charles | [x] |

### Fichiers principaux

- `p1_classification.py`
- `p1_localisation.py`
- `p1_systeme.py`

### Résultats

Les résultats de cette partie sont disponibles dans :

- `resultats/p1_resultats.json`
- `resultats/p1_resultats.md`
- `resultats/p1_courbe_nb_images.png`
- `resultats/p1_pires_erreurs_test.png`

Résultats définitifs : exécution unifiée du 17/12, sur NEU-DET
https://www.kaggle.com/datasets/ousmanesangary/neu-det (voir section 7).

---

## 3. Partie 2 : défauts rares

La classe rare choisie est `inclusion`.

Le nombre d'images nominales de cette classe dans
l'entraînement passe de 180 à 15.

Les ensembles de validation et de test restent inchangés.

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement complet | 1080 |
| Entraînement réduit | 915 |
| Validation | 120 |
| Test | 600 |

### 3.1. Partie 2A : recherche de défauts similaires

Responsable : Samuel Zerrouk.

| Tâche | Qui | Fait |
|---|---|---|
| Choisir la classe rare inclusion | Samuel | [x] |
| Réduire la classe rare à 15 images | Samuel | [x] |
| Mesurer la perte avec la baseline SVM | Samuel | [x] |
| Tester la recherche classique du TD 4 | Samuel | [x] |
| Tester la recherche avec CLIP | Samuel | [x] |
| Mesurer les résultats sur la validation | Samuel | [x] |
| Evaluer les méthodes sur le test | Samuel | [x] |
| Sauvegarder les résultats JSON | Samuel | [x] |
| Intégrer la partie dans le pipeline | Groupe | [x] |
| Intégrer les résultats dans le rapport | Samuel | [ ] |

#### Résultats définitifs (test, exécution unifiée du 17/12)

| Méthode | Précision@5 macro | Précision@5 inclusion |
|---|---:|---:|
| Classique, jeu complet | 44,9 % | 76,2 % |
| Classique, jeu réduit | 41,0 % | 18,4 % |
| CLIP, jeu complet | 98,8 % | 98,2 % |
| CLIP, jeu réduit | 96,0 % | 78,4 % |

CLIP conserve de meilleures performances lorsque
le nombre d'images de la classe rare diminue.

#### Fichiers

- `p2_defauts_rares.py`
- `resultats/p2_recherche_val.json`
- `resultats/p2_recherche_test.json`

### 3.2. Partie 2B : inspection des défauts rares

Responsable : Wendpegre Kaboré.

| Tâche | Qui | Fait |
|---|---|---|
| Construire le jeu d'entraînement réduit | Wendpegre | [x] |
| Comparer SVM, EfficientNet et CLIP | Wendpegre | [x] |
| Evaluer la classification avec peu d'images | Wendpegre | [x] |
| Tester la pondération des classes | Wendpegre | [x] |
| Entraîner YOLO sur le jeu réduit | Wendpegre | [x] |
| Construire le système YOLO + CLIP | Wendpegre | [x] |
| Comparer avec le système classique | Wendpegre | [x] |
| Optimiser le seuil de confiance | Wendpegre | [x] |
| Réaliser une analyse de sensibilité | Wendpegre | [x] |
| Evaluer les systèmes sur le test | Wendpegre | [x] |
| Sauvegarder les modèles | Wendpegre | [x] |
| Vérifier la reproductibilité | Wendpegre | [x] |
| Isoler la configuration de localisation | Wendpegre | [x] |
| Générer les graphiques | Wendpegre | [x] |
| Intégrer la partie dans lancer.py | Wendpegre | [x] |
| Finaliser la rédaction du rapport | Wendpegre | [ ] |

#### Méthodes utilisées

Classification classique :

- Descripteurs de texture.
- StandardScaler.
- SVM.

Classification Deep Learning :

- Extraction de caractéristiques EfficientNet.
- Extraction d'embeddings CLIP.
- Régression logistique.
- Pondération des classes.

Localisation :

- Méthode classique par seuillage.
- YOLOv8n entraîné sur le jeu réduit.

Le système final retenu associe YOLO et le
classifieur CLIP.

#### Résultats de validation

| Indicateur | Classique | Deep Learning |
|---|---:|---:|
| Défauts détectés | 133 | 255 |
| Défauts manqués | 130 | 8 |
| Fausses boîtes | 343 | 651 |
| Rappel localisation | 50,57 % | 96,96 % |
| Coût total | 134 230 € | 14 510 € |

Le seuil YOLO retenu sur la validation est de 0,05.

La réduction du coût simulé est de 89,19 %.

#### Résultats finaux sur le test

| Indicateur | Classique | Deep Learning |
|---|---:|---:|
| Accuracy | 84,50 % | 99,83 % |
| F1 macro | 82,75 % | 99,83 % |
| Rappel inclusion | 33 % | 99 % |
| Rappel localisation | 42,77 % | 96,18 % |
| Précision localisation | 25,28 % | 29,70 % |
| Défauts détectés | 615 | 1383 |
| Défauts manqués | 823 | 55 |
| Fausses boîtes | 1818 | 3274 |
| Mauvais types | 93 | 1 |
| Coût total | 845 830 € | 87 790 € |
| Coût par image | 1 409,72 € | 146,32 € |

Le système Deep Learning permet :

- Une réduction de 89,62 % du coût simulé.
- Une réduction de 93,32 % des défauts manqués.
- Une amélioration du rappel de la classe rare
  de 33 % à 99 %.

Par rapport au système complet de la partie 1 (27 défauts manqués,
125,40 € par image), la réduction à 15 inclusions double les défauts
manqués et augmente le coût par image de 17 %.

#### Analyse de sensibilité

| Facteur du coût FN | Seuil optimal | Coût validation |
|---|---:|---:|
| 0,5 | 0,05 | 10 510 € |
| 1 | 0,05 | 14 510 € |
| 2 | 0,02 | 20 960 € |

#### Limites

Le système Deep Learning génère davantage de fausses
boîtes que la référence classique.

Toutes les images NEU-DET comportent des défauts.
Il n'est donc pas possible d'évaluer directement les
fausses alertes sur des tôles entièrement saines.

Certaines images contiennent plusieurs types de défauts
dans leurs annotations XML. La réduction à 15 images
nominales de la classe inclusion ne signifie donc pas
que YOLO ne voit que 15 images contenant une annotation
de ce type.

Cette distinction doit être prise en compte dans
l'interprétation de la rareté des défauts.

Sur le test, 42 images sur 600 (7 %) contiennent plusieurs types de défauts.

#### Fichiers principaux

- `p2b_classification.py`
- `p2b_localisation.py`
- `p2b_systeme.py`
- `p2b_test.py`

#### Modèles et configuration

- `poids/p2b_classifieur_clip.joblib`
- `poids/p2b_svm.joblib`
- `poids/p2b_yolo_rare.pt`
- `poids/p2b_localisation_reference.json`

La configuration classique de la partie 2B est figée
indépendamment de la partie 1 afin d'assurer la
reproductibilité des résultats.

#### Résultats et figures

- `resultats/p2b_systeme_validation.json`
- `resultats/p2b_resultats_test.json`
- `resultats/p2b_classification_test.png`
- `resultats/p2b_optimisation_seuil.png`
- `resultats/p2b_comparaison_couts.png`

---

## 4. Partie 3 : maintenance des pompes (SKAB)

Responsable : Wendpegre Kaboré.

| Tâche | Qui | Fait |
|---|---|---|
| Charger et explorer les données SKAB | Wendpegre | [x] |
| Réaliser un découpage chronologique | Wendpegre | [x] |
| Normaliser sur l'entraînement seul | Wendpegre | [x] |
| Construire les fenêtres temporelles | Wendpegre | [x] |
| Réutiliser les méthodes du TD 3 | Wendpegre | [x] |
| Tester PCA et Isolation Forest | Wendpegre | [x] |
| Entraîner un autoencodeur convolutif | Wendpegre | [x] |
| Comparer trois protocoles d'entraînement | Wendpegre | [x] |
| Optimiser les seuils et règles d'alerte | Wendpegre | [x] |
| Calculer les anomalies manquées et délais | Wendpegre | [x] |
| Analyser la sensibilité économique | Wendpegre | [x] |
| Réaliser le diagnostic des capteurs | Wendpegre | [x] |
| Evaluer les systèmes sur le test | Wendpegre | [x] |
| Sauvegarder les modèles et scalers | Wendpegre | [x] |
| Vérifier la reproductibilité | Wendpegre | [x] |
| Générer les graphiques | Wendpegre | [x] |
| Intégrer la partie dans lancer.py | Wendpegre | [x] |
| Approfondir l'analyse des échecs par expérience | Wendpegre | [ ] |
| Finaliser le rapport | Wendpegre | [ ] |

### 4.1. Prétraitement des données

Le jeu SKAB contient 35 fichiers d'expériences,
pour un total de 46 806 observations brutes.

Le découpage est réalisé chronologiquement.

| Ensemble | Fichiers | Observations brutes |
|---|---:|---:|
| Entraînement | 21 | 31 098 |
| Validation | 7 | 7 967 |
| Test | 7 | 7 741 |

Le prétraitement comprend :

- Tri chronologique.
- Contrôle des valeurs non finies.
- Gestion des observations normales dupliquées
  dans les données d'entraînement.
- Normalisation StandardScaler sur les données
  normales d'entraînement uniquement.
- Fenêtres de 32 observations.
- Pas de déplacement de 4 observations.
- Rejet des fenêtres présentant une rupture
  temporelle supérieure à 2 secondes.
- Utilisation de 8 capteurs.

Aucune normalisation n'est ajustée sur le test.

### 4.2. Protocoles d'entraînement

| Protocole | Description |
|---|---|
| A | Utilisation du fichier anomaly-free |
| B | Utilisation des 400 premières observations des expériences d'entraînement, avec filtrage des anomalies |
| C | Utilisation de toutes les observations normales de l'entraînement |

### 4.3. Modèles étudiés

Méthodes classiques :

- Analyse en composantes principales (PCA).
- Isolation Forest.
- Comparaison de différentes valeurs de max_samples.

Deep Learning :

- Autoencodeur convolutif 1D.
- Réutilisation de l'architecture du TD 3.
- Entraînement sur les fenêtres normales.
- Optimiseur Adam.
- 30 époques.
- Erreur de reconstruction comme score d'anomalie.

### 4.4. Performances statistiques sur la validation

Average Precision :

| Protocole | PCA | Isolation Forest standard | Autoencodeur |
|---|---:|---:|---:|
| A | 46,34 % | 36,11 % | 93,22 % |
| B | 33,08 % | 75,84 % | 35,00 % |
| C | 35,88 % | 80,82 % | 33,76 % |

Les performances statistiques ne suffisent pas
à sélectionner le meilleur système industriel.

Le choix final tient compte du coût des anomalies
manquées, des fausses alertes et du délai de détection.

### 4.5. Evaluation économique

Le coût total est calculé par :

    Coût = 5000 × FN + 100 × FP

Une anomalie détectée après 30 secondes est
comptabilisée comme manquée.

Les règles de confirmation et de réarmement évitent
de compter chaque fenêtre anormale comme une
nouvelle alerte.

Les configurations retenues sur la validation sont :

| Paramètre | Isolation Forest | Autoencodeur |
|---|---|---|
| Protocole | A | C |
| Seuil | 0,683803 | 0,061679 |
| Confirmation | 2 | 1 |
| Réarmement | 3 | 1 |

### 4.6. Résultats de validation

| Indicateur | Isolation Forest | Autoencodeur |
|---|---:|---:|
| Anomalies détectées à temps | 7 | 6 |
| Anomalies manquées ou tardives | 0 | 1 |
| Fausses alertes | 59 | 142 |
| Coût total | 5 900 € | 19 200 € |

### 4.7. Résultats finaux sur le test

| Indicateur | Isolation Forest | Autoencodeur |
|---|---:|---:|
| Anomalies détectées à temps | 3 | 3 |
| Anomalies manquées ou tardives | 4 | 4 |
| Fausses alertes | 57 | 117 |
| Détections tardives | 4 | 2 |
| Average Precision | 36,85 % | 38,95 % |
| Coût total | 25 700 € | 31 700 € |

Isolation Forest présente un coût inférieur de 18,93 %
à celui de l'autoencodeur.

En l'absence de toute détection, les sept anomalies
du test représenteraient un coût simulé de 35 000 €.

### 4.8. Analyse de sensibilité

Les configurations sélectionnées sont étudiées avec :

- Un coût FN divisé par deux.
- Le coût FN de référence.
- Un coût FN multiplié par deux.
- Un délai maximal de 15 secondes.
- Un délai maximal de 30 secondes.
- Un délai maximal de 60 secondes.

Les résultats sont disponibles dans :

- `resultats/p3_sensibilite.json`

### 4.9. Diagnostic des capteurs

Le diagnostic repose sur le rapport entre les erreurs
moyennes de reconstruction des fenêtres anormales
et normales sur la validation.

| Capteur | Ratio |
|---|---:|
| Accelerometer2RMS | 1,3126 |
| Accelerometer1RMS | 1,2371 |
| Current | 1,0128 |
| Voltage | 0,9988 |
| Thermocouple | 0,9531 |
| Temperature | 0,9105 |
| Pressure | 0,8958 |
| Volume Flow RateRMS | 0,5796 |

Les deux accéléromètres présentent les ratios les
plus élevés.

Ce résultat indique une différence de reconstruction,
mais ne permet pas d'établir la cause physique
des anomalies.

### 4.10. Recommandation et limites

Isolation Forest est préférable parmi les configurations
retenues au regard des hypothèses économiques.

Cependant, les deux systèmes ne détectent à temps
que trois anomalies sur sept sur le test.

Un déploiement autonome n'est donc pas recommandé
en l'état.

Une expérimentation industrielle avec supervision humaine,
davantage de données représentatives et une analyse
des anomalies manquées reste nécessaire.

### 4.11. Fichiers principaux

- `p3_donnees.py`
- `p3_pretraitement.py`
- `p3_autoencodeur.py`
- `p3_evaluation.py`
- `p3_test.py`

### 4.12. Modèles sauvegardés

- `poids/p3_autoencodeur.pt`
- `poids/p3_autoencodeur_A.pt`
- `poids/p3_autoencodeur_B.pt`
- `poids/p3_isolation_forest.joblib`
- `poids/p3_scaler_A.joblib`
- `poids/p3_scaler_C.joblib`

### 4.13. Résultats et figures

- `resultats/p3_validation.json`
- `resultats/p3_test.json`
- `resultats/p3_sensibilite.json`
- `resultats/p3_diagnostic.json`
- `resultats/p3_comparaison_couts.png`
- `resultats/p3_comparaison_alertes.png`
- `resultats/p3_diagnostic_capteurs.png`

---

## 5. Pipeline et reproductibilité

| Tâche | Qui | Fait |
|---|---|---|
| Organisation du code en scripts Python | Groupe | [x] |
| Réutilisation des fonctions des TD | Groupe | [x] |
| Intégration des trois parties dans lancer.py | Groupe | [x] |
| Sauvegarde des modèles des parties 2B et 3 | Wendpegre | [x] |
| Reproduction des résultats de la partie 2B | Wendpegre | [x] |
| Reproduction des résultats de la partie 3 | Wendpegre | [x] |
| Configuration indépendante de la partie 2B | Wendpegre | [x] |
| Génération automatique des six figures | Wendpegre | [x] |
| Première exécution complète en moins de 15 min | Wendpegre | [x] |
| Vérification du pipeline après les dernières corrections | Samuel | [x] |
| Vérification du mode réentraînement | Charles | [x] |
| Unification sur une seule version de NEU-DET et relance complète | Charles | [x] |
| Téléchargement automatique de SKAB dans le pipeline | Charles | [x] |
| Seuil de la partie 2B relu depuis la validation | Charles | [x] |
| Vérification depuis un nouveau clone | Samuel | [x] |

### Temps d'exécution mesurés

Les mesures ont été réalisées sur un ordinateur
HP ENVY x360 équipé d'un Intel Core i7-1250U,
sous Ubuntu, sans GPU CUDA.

| Traitement | Temps |
|---|---:|
| Evaluation finale de la partie 2B | 51,44 s |
| Evaluation finale de la partie 3 | 2,19 s |
| Première exécution du pipeline complet | 5 min 56 s |
| Temps maximal demandé | 15 min |
| Pipeline complet (MacBook Pro M4 Pro, CPU), 17/12 | 1 min 36 s |

La première exécution complète précède l'isolation
de la configuration de la partie 2B et l'intégration
des graphiques.

La dernière exécution globale a été réalisée le 17/12 : tous les résultats du dépôt en sont issus.

---

## 6. Rendu final

| Tâche | Qui | Fait |
|---|---|---|
| Compléter le README du projet | Groupe | [x] |
| Compléter les hypothèses économiques | Groupe | [ ] |
| Finaliser le rapport de 10 pages maximum | Groupe | [ ] |
| Présenter une recommandation pour chaque besoin | Groupe | [ ] |
| Documenter les limites des méthodes | Groupe | [ ] |
| Déclarer l'utilisation des outils d'IA | Groupe | [ ] |
| Vérifier les TD et exports HTML | Groupe | [ ] |
| Pousser les contributions individuelles | Groupe | [ ] |
| Fusionner les branches dans main | Groupe | [ ] |
| Vérifier la reproductibilité depuis un clone propre | Groupe | [ ] |
| Vérifier le dernier commit sur main | Groupe | [ ] |

---

## 7. Décisions prises

| Date | Décision | Justification |
|---|---|---|
| 06/12 | Hypothèses économiques communes | Comparer les modèles selon leur coût |
| 06/12 | IoU minimale de 0,3 | Convention commune avec le TD 2 |
| 06/12 | Coût de 10 € par fausse boîte | Privilégier la détection des défauts |
| 15/12 | CLIP pour la classification rare | Performances sur la validation |
| 15/12 | YOLO + CLIP pour la partie 2B | Coût minimal parmi les systèmes étudiés |
| 15/12 | Configuration classique indépendante pour la partie 2B | Reproductibilité |
| 15/12 | Découpage chronologique SKAB | Eviter les fuites temporelles |
| 15/12 | Délai expérimental D = 30 s | Hypothèse à confirmer en groupe |
| 15/12 | Isolation Forest retenu pour les pompes | Coût inférieur sur la validation |
| 15/12 | Sauvegarde des modèles et scalers | Réduire le temps d'exécution |
| 15/12 | Génération automatique des graphiques | Reproductibilité des figures |
| 17/12 | Une seule version de NEU-DET : ousmanesangary/neu-det | Les versions différaient entre membres ; mêmes données pour toutes les comparaisons |
| 17/12 | Partie 2B réentraînée sur cette version, puis relance complète unique | Tous les chiffres viennent d'une seule exécution |
| 17/12 | Résultats figés : plus de commit dans `poids/` ni `resultats/` sans accord du groupe | Cohérence entre dépôt, README et rapport |
---

## 8. Questions restantes

- Confirmer les résultats définitifs des parties 1 et 2A.
- Confirmer le délai utile de 30 secondes pour les pompes.
- Déterminer la capacité acceptable de traitement des alertes.
- Finaliser les recommandations industrielles.
- Confirmer la date limite exacte du rendu.
- Vérifier les informations de tous les membres.
- Organiser la fusion des branches.
- Tester le dépôt final sur un nouveau clone.

---

## 9. Règles à respecter

- Utiliser les mêmes données pour comparer les méthodes.
- Respecter le découpage commun de NEU-DET.
- Effectuer les choix de modèles et de seuils sur la validation.
- Ne pas ajuster les paramètres à partir des résultats du test.
- Respecter le découpage chronologique pour SKAB.
- Ajuster la normalisation sur l'entraînement uniquement.
- Conserver les résultats réellement obtenus.
- Distinguer les hypothèses économiques des données réelles.
- Documenter les limites et les erreurs des systèmes.
- Ne pas modifier le travail d'un autre membre sans concertation.
- Respecter les consignes relatives à l'utilisation de l'IA.
