
# Projet Usine 4.0

## Applications des modèles d'intelligence artificielle

CY Tech — Cycle ingénieur — Année universitaire 2026-2027

## 1. Présentation du projet

Le projet Usine 4.0 consiste à étudier différentes
méthodes classiques et de Deep Learning pour répondre
à des problématiques industrielles.

Il s'articule autour de trois parties :

1. Inspection visuelle des tôles.
2. Identification et localisation des défauts rares.
3. Détection des anomalies de fonctionnement des pompes.

L'objectif est de comparer les méthodes sur leurs
performances statistiques, mais également sur leur
intérêt économique dans un contexte industriel.

Le sujet et les consignes sont disponibles dans
[`SUJET.md`](SUJET.md).

## 2. Membres du groupe

| Membre | Contribution |
|---|---|
| Charles Delpech | Inspection des tôles |
| Samuel Zerrouk | Recherche de défauts similaires |
| Wendpegre Kaboré | Inspection des défauts rares et maintenance des pompes |

## 3. Architecture du projet

    projet/
    ├── README.md
    ├── SUJET.md
    ├── HYPOTHESES.md
    ├── SUIVI.md
    ├── commun.py
    ├── lancer.py
    ├── p1_classification.py
    ├── p1_localisation.py
    ├── p1_systeme.py
    ├── p2_defauts_rares.py
    ├── p2b_classification.py
    ├── p2b_localisation.py
    ├── p2b_systeme.py
    ├── p2b_test.py
    ├── p3_donnees.py
    ├── p3_pretraitement.py
    ├── p3_autoencodeur.py
    ├── p3_evaluation.py
    ├── p3_test.py
    ├── graphiques.py
    ├── poids/
    └── resultats/

Le fichier `lancer.py` constitue le point d'entrée
principal du pipeline.

Les modèles, scalers et configurations sont conservés
dans le dossier `poids/`.

Les résultats expérimentaux et les graphiques sont
conservés dans le dossier `resultats/`.

## 4. Technologies utilisées

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Torchvision
- Ultralytics YOLO
- OpenCLIP
- Matplotlib
- Joblib
- Git et GitHub
- uv

Le projet réutilise également les fonctions et
architectures étudiées dans les travaux dirigés du cours.

## 5. Installation

### 5.1. Cloner le dépôt

    git clone https://github.com/TARO958/Projet_Usine_4.0_DL.git
    cd Projet_Usine_4.0_DL

Le dépôt étant privé, il est nécessaire de disposer
des droits d'accès.

### 5.2. Installer les dépendances

Depuis la racine du dépôt :

    uv sync

Les dépendances sont définies dans `pyproject.toml`
et `uv.lock`.

### 5.3. Préparer les données

Les données doivent être installées dans les
répertoires suivants :

    donnees/
    ├── NEU/
    └── skab/

NEU-DET doit contenir les images ainsi que les
annotations XML nécessaires à la localisation.

SKAB doit contenir les fichiers CSV des expériences.

Consulter également le README à la racine du dépôt
pour les instructions de préparation des données.

### 5.4. Préparer les modèles

Les poids et configurations du projet doivent être
disponibles dans :

    projet/poids/

Les modèles préentraînés utilisés par les fonctions
des TD doivent également être disponibles.

Pour les expérimentations de la partie 2B, les fichiers
préentraînés utilisés comprennent notamment :

    modeles/
    ├── clip_vitb32_laion400m.pt
    └── yolov8n.pt

Les instructions de téléchargement des modèles du cours
doivent être suivies si ces fichiers sont absents.

## 6. Exécution du projet

### 6.1. Pipeline complet

Depuis la racine du dépôt :

    uv run python projet/lancer.py

Le mode normal réutilise les poids sauvegardés
afin d'éviter les entraînements longs.

Les traitements d'inférence, certains calculs classiques
et les évaluations sont exécutés normalement.

Le pipeline réalise successivement :

1. Classification des défauts.
2. Localisation des défauts.
3. Evaluation du système d'inspection.
4. Recherche de défauts similaires.
5. Evaluation du système d'inspection des défauts rares.
6. Evaluation de la maintenance des pompes.
7. Génération automatique des graphiques.

### 6.2. Mode réentraînement

    uv run python projet/lancer.py --reentrainer

Cette option demande de réentraîner les modèles
pris en charge par le pipeline.

Elle ne relance pas nécessairement toutes les
expérimentations exploratoires et toutes les
recherches d'hyperparamètres.

Ce mode peut dépasser la limite de 15 minutes.
Sa reproductibilité complète reste à vérifier.

### 6.3. Exécuter uniquement la partie 2B

Evaluation des modèles sauvegardés :

    uv run python projet/p2b_test.py

Comparaison économique sur la validation :

    uv run python projet/p2b_systeme.py

### 6.4. Exécuter uniquement la partie 3

Evaluation des modèles sauvegardés :

    uv run python projet/p3_test.py

Comparaison des configurations sur la validation :

    uv run python projet/p3_evaluation.py

### 6.5. Générer les graphiques

    uv run python projet/graphiques.py

Les graphiques sont produits directement à partir
des résultats JSON sauvegardés.

Aucun nouvel entraînement n'est nécessaire pour
générer les figures.

## 7. Méthodologie expérimentale

### 7.1. Inspection des tôles : NEU-DET

Le jeu NEU-DET comporte six classes de défauts :

- Crazing.
- Inclusion.
- Patches.
- Pitted surface.
- Rolled-in scale.
- Scratches.

Le découpage commun est le suivant :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 1080 |
| Validation | 120 |
| Test | 600 |

Les méthodes sont comparées sur les mêmes ensembles.

Les hyperparamètres et seuils sont déterminés
sur la validation.

### 7.2. Défauts rares

La classe inclusion est réduite de 180 à 15 images
nominales dans l'entraînement.

Le nombre total d'images d'entraînement passe
de 1080 à 915.

Les ensembles de validation et de test ne sont
pas modifiés.

Certaines images contiennent plusieurs types de
défauts dans leurs annotations XML. La réduction
nominale ne correspond donc pas nécessairement
à une réduction à 15 images annotées inclusion.

### 7.3. Maintenance des pompes : SKAB

Le découpage des fichiers d'expériences est
strictement chronologique.

| Ensemble | Fichiers | Observations brutes |
|---|---:|---:|
| Entraînement | 21 | 31 098 |
| Validation | 7 | 7 967 |
| Test | 7 | 7 741 |

Les fenêtres temporelles contiennent 32 observations
avec un pas de déplacement de 4 observations.

Huit capteurs sont utilisés.

La normalisation est ajustée uniquement sur
les observations normales de l'entraînement.

Trois protocoles sont comparés :

- A : données anomaly-free.
- B : début des expériences d'entraînement.
- C : ensemble des observations normales
  disponibles dans l'entraînement.

## 8. Méthodes utilisées

### Partie 1 : inspection des tôles

Méthodes classiques :

- Descripteurs de texture et de couleur.
- SVM.
- Seuillage pour la localisation.

Deep Learning :

- EfficientNet.
- Transfer learning.
- YOLOv8.

### Partie 2A : recherche de défauts similaires

- Descripteurs classiques.
- Similarité cosinus.
- Embeddings CLIP.
- Recherche des cinq images les plus similaires.
- Evaluation avec la précision@5.

### Partie 2B : inspection des défauts rares

- SVM.
- EfficientNet.
- CLIP et régression logistique.
- Pondération des classes.
- YOLOv8n entraîné sur le jeu réduit.
- Optimisation économique du seuil de confiance.

### Partie 3 : maintenance des pompes

- Analyse en composantes principales (PCA).
- Isolation Forest.
- Autoencodeur convolutif 1D.
- Erreur de reconstruction.
- Confirmation et réarmement des alertes.
- Optimisation économique.
- Analyse de sensibilité.

## 9. Evaluation économique

Les coûts utilisés sont des hypothèses définies
pour le projet.

### Inspection des tôles

| Type d'erreur | Coût |
|---|---:|
| Défaut manqué | 1 000 € |
| Fausse boîte | 10 € |
| Mauvais type | 50 € |

Le coût total est donné par :

    Coût = 1000 × FN + 10 × FP + 50 × erreurs_type

### Maintenance des pompes

| Type d'erreur | Coût |
|---|---:|
| Anomalie manquée ou tardive | 5 000 € |
| Fausse alerte | 100 € |

Le coût total est donné par :

    Coût = 5000 × FN + 100 × FP

Le délai maximal de détection utile est fixé
à 30 secondes pour les expérimentations.

Les montants et le délai retenus ne sont pas
des mesures issues d'une usine réelle.

Les hypothèses détaillées sont disponibles dans
[`HYPOTHESES.md`](HYPOTHESES.md).

## 10. Résultats expérimentaux

### 10.1. Partie 1

Les résultats sont disponibles dans :

- [Résultats JSON](resultats/p1_resultats.json)
- [Synthèse des résultats](resultats/p1_resultats.md)

Les résultats définitifs sont à confirmer après
concertation avec le responsable de cette partie,
suite aux différences observées pendant la relance
du pipeline complet.

### 10.2. Partie 2A

Résultats de la passation initiale sur le test :

| Méthode | Précision@5 macro | Précision@5 inclusion |
|---|---:|---:|
| Classique, jeu complet | 46,7 % | 75,0 % |
| Classique, jeu réduit | 42,8 % | 20,4 % |
| CLIP, jeu complet | 99,2 % | 98,4 % |
| CLIP, jeu réduit | 96,2 % | 79,0 % |

CLIP conserve de meilleures performances lorsque
le nombre d'exemples disponibles diminue.

Les résultats actualisés doivent être confirmés
avec le responsable de cette partie.

### 10.3. Partie 2B

Résultats finaux sur le test :

| Indicateur | Classique | Deep Learning |
|---|---:|---:|
| Accuracy | 84,83 % | 99,33 % |
| F1 macro | 82,96 % | 99,33 % |
| Rappel inclusion | 32 % | 98 % |
| Rappel localisation | 43,17 % | 95,73 % |
| Défauts manqués | 811 | 61 |
| Fausses boîtes | 1786 | 3653 |
| Coût total | 833 410 € | 97 730 € |

Le système YOLO + CLIP réduit le coût simulé
de 88,27 % par rapport au système classique.

Le seuil optimal de confiance YOLO est de 0,05.

Ce seuil a été choisi sur la validation avant
l'évaluation finale du test.

#### Classification

![Classification des défauts rares](resultats/p2b_classification_test.png)

#### Optimisation du seuil

![Optimisation économique](resultats/p2b_optimisation_seuil.png)

#### Comparaison économique

![Comparaison des coûts](resultats/p2b_comparaison_couts.png)

### 10.4. Partie 3

Résultats finaux sur le test :

| Indicateur | Isolation Forest | Autoencodeur |
|---|---:|---:|
| Anomalies détectées à temps | 3 | 3 |
| Anomalies manquées ou tardives | 4 | 4 |
| Fausses alertes | 57 | 117 |
| Average Precision | 36,85 % | 38,95 % |
| Coût validation | 5 900 € | 19 200 € |
| Coût test | 25 700 € | 31 700 € |

Isolation Forest présente un coût inférieur
de 18,93 % à celui de l'autoencodeur sur le test.

Les deux systèmes présentent cependant des limites
importantes concernant la détection à temps.

#### Comparaison économique

![Coûts de maintenance](resultats/p3_comparaison_couts.png)

#### Comparaison des alertes

![Comparaison des alertes](resultats/p3_comparaison_alertes.png)

#### Diagnostic des capteurs

![Diagnostic des capteurs](resultats/p3_diagnostic_capteurs.png)

Les accéléromètres présentent les ratios d'erreur
de reconstruction anormale/normale les plus élevés
sur la validation.

Ce diagnostic ne constitue pas une preuve de
causalité physique.

## 11. Recommandations industrielles

### Inspection des tôles

Les systèmes Deep Learning étudiés sont intéressants
pour améliorer le rappel de localisation et limiter
les défauts non détectés.

Une validation sur des tôles entièrement saines
reste indispensable avant un déploiement industriel.

### Défauts rares

Le système YOLO + CLIP est recommandé pour une
expérimentation pilote avec supervision humaine.

Il conserve de bonnes performances de classification
malgré le faible nombre d'images nominales rares.

Il est toutefois nécessaire de réduire le nombre
de fausses boîtes et de vérifier la capacité
des opérateurs à traiter les alertes.

### Maintenance des pompes

Isolation Forest est économiquement préférable
parmi les configurations retenues.

Toutefois, avec seulement trois anomalies détectées
à temps sur sept sur le test, le système ne présente
pas une fiabilité suffisante pour un déploiement
autonome.

Une étude complémentaire sur des données industrielles
représentatives est recommandée.

## 12. Reproductibilité et temps d'exécution

Les expérimentations ont été exécutées sur un
ordinateur HP ENVY x360 équipé d'un processeur
Intel Core i7-1250U, sous Ubuntu, sans GPU CUDA.

| Traitement | Temps mesuré |
|---|---:|
| Evaluation finale partie 2B | 51,44 s |
| Evaluation finale partie 3 | 2,19 s |
| Première exécution complète | 5 min 56 s |
| Limite demandée | 15 min |

La première exécution complète a été réalisée avant
les dernières corrections de configuration et
l'intégration automatique des graphiques.

Les résultats des parties 2B et 3 ont été reproduits
individuellement en chargeant les modèles sauvegardés.

La version finale du pipeline doit encore être
vérifiée depuis un nouveau clone.

## 13. Limites du projet

- Les coûts économiques sont hypothétiques.
- NEU-DET ne contient pas de tôles entièrement saines.
- Certaines annotations NEU-DET sont multiclasses.
- Le nombre de fausses boîtes reste important.
- La classification globale d'une image ne garantit
  pas l'identification correcte de chaque boîte.
- SKAB contient un nombre limité d'expériences.
- Les performances SKAB diminuent sur les
  expériences de test.
- Les modèles doivent être validés sur des données
  industrielles réelles.
- Le temps d'exécution dépend du matériel.
- Le mode réentraînement complet reste à vérifier.

## 14. Documentation

- [Sujet du projet](SUJET.md)
- [Hypothèses économiques](HYPOTHESES.md)
- [Suivi du projet](SUIVI.md)
- Rapport final : `rapport.pdf` — à ajouter.

## 15. Utilisation des outils d'intelligence artificielle

Pour les contributions de Wendpegre, ChatGPT a été
utilisé comme outil d'assistance pour la compréhension
des méthodes, la proposition et la correction de code,
le débogage, l'interprétation des résultats et la
préparation de la documentation.

Les scripts ont été exécutés localement et les
résultats numériques présentés proviennent des
expérimentations effectivement réalisées.

La déclaration collective devra être complétée par
chaque membre et adaptée aux consignes de l'enseignant.

## 16. Etat du projet

Le développement des parties 2B et 3 est terminé.

Les modèles sont sauvegardés, les résultats individuels
sont reproductibles et les graphiques sont générés.

La finalisation collective du rapport, la vérification
du dépôt et la fusion des branches restent à réaliser.
