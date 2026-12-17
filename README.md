
# Projet Usine 4.0 — Applications du Deep Learning

**CY Tech — ING3 Intelligence Artificielle**

Année universitaire 2026-2027

## 1. Présentation du projet

Ce projet porte sur l'application des méthodes
d'intelligence artificielle à deux besoins industriels
d'une aciérie :

- L'inspection automatique des tôles.
- La maintenance prédictive des pompes.

L'étude est organisée en trois parties :

1. Classification et localisation des défauts sur les tôles.
2. Identification et localisation des défauts rares.
3. Détection des anomalies de fonctionnement des pompes.

Les méthodes classiques sont comparées aux méthodes
de Deep Learning à partir de critères statistiques
et économiques.

Le sujet complet est disponible dans
[projet/SUJET.md](projet/SUJET.md).

## 2. Membres du groupe

| Membre | Dossier des TD | Partie principale |
|---|---|---|
| Charles Delpech | [charles_delpech/](charles_delpech/) | Partie 1 : inspection des tôles |
| Samuel Zerrouk | `samuel_zerrouk/` (à vérifier) | Partie 2A : recherche de défauts similaires |
| Kaboré Wendpêgré Hugues Anselme | [wendpegre_kabore/](wendpegre_kabore/) | Partie 2B : inspection des défauts rares et partie 3 : maintenance des pompes |

## 3. Organisation du dépôt

    Projet_Usine_4.0_DL/
    |
    |-- README.md
    |
    |-- charles_delpech/
    |-- wendpegre_kabore/
    |
    |-- outils/
    |-- modeles/
    |-- donnees/
    |
    |-- projet/
    |   |-- README.md
    |   |-- SUJET.md
    |   |-- HYPOTHESES.md
    |   |-- SUIVI.md
    |   |
    |   |-- commun.py
    |   |-- lancer.py
    |   |
    |   |-- p1_classification.py
    |   |-- p1_localisation.py
    |   |-- p1_systeme.py
    |   |
    |   |-- p2_defauts_rares.py
    |   |-- p2b_classification.py
    |   |-- p2b_localisation.py
    |   |-- p2b_systeme.py
    |   |-- p2b_test.py
    |   |
    |   |-- p3_donnees.py
    |   |-- p3_pretraitement.py
    |   |-- p3_baseline.py
    |   |-- p3_autoencodeur.py
    |   |-- p3_evaluation.py
    |   |-- p3_test.py
    |   |
    |   |-- graphiques.py
    |   |-- poids/
    |   |-- resultats/
    |
    |-- pyproject.toml
    |-- uv.lock

Les dossiers individuels contiennent les travaux
dirigés au format Python et leurs exports HTML.

Le dossier `projet/` contient le pipeline collectif.

Les dossiers locaux de données et de modèles
préentraînés doivent être préparés avant l'exécution.

## 4. Installation

### Cloner le dépôt

```bash
git clone https://github.com/TARO958/Projet_Usine_4.0_DL.git
cd Projet_Usine_4.0_DL
```

Le dépôt étant privé, les droits d'accès sont nécessaires.

### Installer les dépendances

```bash
uv sync
```

Les dépendances sont définies dans `pyproject.toml`
et `uv.lock`.

### Préparer les données

Deux jeux de données sont utilisés :

| Jeu de données | Application | Répertoire |
|---|---|---|
| NEU-DET | Inspection des défauts de surface | `donnees/NEU/` |
| SKAB | Détection des anomalies des pompes | `donnees/skab/` |

NEU-DET doit contenir les images et leurs annotations XML.

SKAB doit contenir les fichiers CSV des expériences.

Les modèles préentraînés nécessaires aux fonctions
des TD doivent également être disponibles dans
le dossier `modeles/`.

Les modèles entraînés pour le projet, les scalers
et les configurations sont sauvegardés dans
[projet/poids/](projet/poids/).

## 5. Exécution du pipeline

Depuis la racine du dépôt :

```bash
uv run python projet/lancer.py
```

Cette commande permet d'exécuter successivement
les trois parties et de générer les résultats
ainsi que les graphiques.

Les poids sauvegardés sont réutilisés afin
d'éviter les entraînements longs.

### Réentraînement

```bash
uv run python projet/lancer.py --reentrainer
```

Cette option relance les entraînements pris
en charge par le pipeline.

Elle peut dépasser la limite de 15 minutes.
Sa reproductibilité complète reste à vérifier.

### Exécution individuelle

Partie 2B :

```bash
uv run python projet/p2b_test.py
```

Partie 3 :

```bash
uv run python projet/p3_test.py
```

Génération des graphiques :

```bash
uv run python projet/graphiques.py
```

## 6. Technologies utilisées

- Python
- NumPy et Pandas
- Scikit-learn
- PyTorch et Torchvision
- Ultralytics YOLO
- OpenCLIP
- Matplotlib
- Joblib
- Git et GitHub
- uv

Le projet réutilise les fonctions et les architectures
étudiées dans les travaux dirigés du cours.

## 7. Méthodologie expérimentale

### Inspection des tôles

Le jeu NEU-DET contient six classes de défauts :

- Crazing
- Inclusion
- Patches
- Pitted surface
- Rolled-in scale
- Scratches

Le découpage commun est le suivant :

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 1 080 |
| Validation | 120 |
| Test | 600 |

### Défauts rares

La classe `inclusion` est réduite de 180 à
15 images nominales dans l'entraînement.

Le nombre total d'images d'entraînement passe
de 1 080 à 915.

Les ensembles de validation et de test
restent inchangés.

### Maintenance des pompes

Le jeu SKAB contient 35 fichiers d'expériences,
répartis chronologiquement.

| Ensemble | Expériences | Observations brutes |
|---|---:|---:|
| Entraînement | 21 | 31 098 |
| Validation | 7 | 7 967 |
| Test | 7 | 7 741 |
| Total | 35 | 46 806 |

Les séries temporelles sont représentées par
des fenêtres de 32 observations, avec un pas de 4.

Huit capteurs sont utilisés.

La normalisation est ajustée uniquement
sur les données normales d'entraînement.

Les choix de modèles et de seuils sont réalisés
sur la validation, sans ajustement à partir du test.

## 8. Partie 1 — Inspection des tôles

### Méthodes

Méthodes classiques :

- Descripteurs de texture et de couleur.
- SVM.
- Localisation par seuillage.

Méthodes Deep Learning :

- EfficientNet-B0.
- Transfer learning.
- YOLOv8.
- Association d'un détecteur et d'un classifieur.

### Résultats

Lors de la première relance complète du 15 décembre,
les résultats suivants ont été obtenus sur le test :

| Indicateur | Classique | Deep Learning |
|---|---:|---:|
| Accuracy de classification | 92,8 % | 99,0 % |
| Rappel de localisation | 44,4 % | 97,6 % |
| Défauts manqués | 794 | 34 |
| Fausses boîtes | 3 451 | 3 098 |
| Coût simulé | 830 660 € | 65 280 € |

Ces résultats sont à confirmer avec Charles,
car des différences ont été observées entre
plusieurs exécutions.

### Graphiques

![Performance selon le nombre d'images](projet/resultats/p1_courbe_nb_images.png)

![Analyse des erreurs](projet/resultats/p1_pires_erreurs_test.png)

Les résultats sauvegardés sont disponibles dans
[projet/resultats/p1_resultats.md](projet/resultats/p1_resultats.md).

## 9. Partie 2 — Défauts rares

### Partie 2A : recherche de défauts similaires

Cette partie compare une méthode classique et une méthode fondée
sur CLIP pour retrouver les images les plus similaires à une image
de validation ou de test.

La classe `inclusion` est réduite de 180 à 15 images dans
l'entraînement. La validation contient toujours 120 images et le
test 600 images.

Pour chaque image requête, les cinq images d'entraînement les plus
proches sont recherchées avec la similarité cosinus. Les performances
sont évaluées avec la précision@5.

| Méthode | Jeu | Validation macro | Validation inclusion | Test macro | Test inclusion |
|---|---|---:|---:|---:|---:|
| Classique | Complet | 45,0 % | 72,0 % | 46,7 % | 75,0 % |
| Classique | Réduit | 42,33 % | 25,0 % | 42,8 % | 20,4 % |
| CLIP | Complet | 99,17 % | 97,0 % | 99,2 % | 98,4 % |
| CLIP | Réduit | 94,67 % | 69,0 % | 96,23 % | 79,0 % |

CLIP obtient de meilleures performances que la méthode classique,
notamment lorsque la classe inclusion est réduite à seulement
15 images d'entraînement.

Ces résultats correspondent à la dernière exécution validée
du pipeline.

### Partie 2B : classification et localisation

Les modèles étudiés sont :

- SVM.
- EfficientNet.
- CLIP et régression logistique.
- YOLOv8n.
- Pondération des classes.

Le système final retenu associe YOLO pour
la localisation et CLIP pour la classification.

#### Résultats sur le test

| Indicateur | Classique | Deep Learning |
|---|---:|---:|
| Accuracy | 84,83 % | 99,33 % |
| F1 macro | 82,96 % | 99,33 % |
| Rappel inclusion | 32 % | 98 % |
| Rappel localisation | 43,17 % | 95,73 % |
| Défauts manqués | 811 | 61 |
| Fausses boîtes | 1 786 | 3 653 |
| Coût total | 833 410 € | 97 730 € |
| Coût par image | 1 389,02 € | 162,88 € |

Le système Deep Learning permet :

- Une réduction de 88,27 % du coût simulé.
- Une réduction de 92,48 % des défauts manqués.
- Une amélioration du rappel de la classe rare
  de 32 % à 98 %.

#### Performances de classification

![Classification des défauts rares](projet/resultats/p2b_classification_test.png)

#### Optimisation économique du seuil

Le seuil YOLO retenu sur la validation est de 0,05.

![Optimisation du seuil](projet/resultats/p2b_optimisation_seuil.png)

#### Comparaison économique

![Comparaison des coûts](projet/resultats/p2b_comparaison_couts.png)

## 10. Partie 3 — Maintenance des pompes

### Méthodes étudiées

- Analyse en composantes principales (PCA).
- Isolation Forest.
- Autoencodeur convolutif 1D.
- Erreur de reconstruction.
- Confirmation et réarmement des alertes.

Trois protocoles d'entraînement sont comparés :

| Protocole | Description |
|---|---|
| A | Données anomaly-free |
| B | Début des expériences d'entraînement, avec filtrage des anomalies |
| C | Observations normales disponibles dans l'entraînement |

### Résultats

| Indicateur | Isolation Forest | Autoencodeur |
|---|---:|---:|
| Protocole retenu | A | C |
| Anomalies détectées à temps (test) | 3 | 3 |
| Anomalies manquées ou tardives (test) | 4 | 4 |
| Fausses alertes (test) | 57 | 117 |
| Average Precision (test) | 36,85 % | 38,95 % |
| Coût validation | 5 900 € | 19 200 € |
| Coût test | 25 700 € | 31 700 € |

Isolation Forest présente un coût simulé inférieur
de 18,93 % à celui de l'autoencodeur sur le test.

Cependant, les deux systèmes ne détectent à temps
que trois anomalies sur sept.

#### Comparaison économique

![Comparaison des coûts SKAB](projet/resultats/p3_comparaison_couts.png)

#### Analyse des alertes

![Analyse des alertes](projet/resultats/p3_comparaison_alertes.png)

#### Diagnostic des capteurs

![Diagnostic des capteurs](projet/resultats/p3_diagnostic_capteurs.png)

Les deux accéléromètres présentent les ratios
d'erreur de reconstruction les plus élevés
sur la validation.

Ce résultat ne constitue pas une preuve
de causalité physique.

## 11. Evaluation économique

Les coûts utilisés sont des hypothèses
définies dans le cadre du projet.

### Inspection des tôles

| Type d'erreur | Coût supposé |
|---|---:|
| Défaut manqué | 1 000 € |
| Fausse boîte | 10 € |
| Mauvais type de défaut | 50 € |

    Coût = 1000 × FN + 10 × FP + 50 × erreurs_type

### Maintenance des pompes

| Type d'erreur | Coût supposé |
|---|---:|
| Anomalie manquée ou tardive | 5 000 € |
| Fausse alerte | 100 € |

    Coût = 5000 × FN + 100 × FP

Le délai maximal de détection utile est fixé
à 30 secondes pour les expérimentations.

Des analyses de sensibilité sont réalisées
sur les coûts et les délais.

Les hypothèses détaillées sont disponibles dans
[HYPOTHESES.md](projet/HYPOTHESES.md).

Ces coûts sont simulés et ne représentent pas
des économies industrielles effectivement mesurées.

## 12. Recommandations industrielles

### Inspection des tôles

Les méthodes Deep Learning permettent d'améliorer
la détection des défauts et de réduire le nombre
de défauts manqués.

Une expérimentation sur des données industrielles
représentatives reste nécessaire.

### Défauts rares

Le système YOLO + CLIP présente un intérêt
pour une expérimentation pilote avec supervision
humaine.

Il convient cependant de réduire le nombre
de fausses boîtes et de vérifier la capacité
des opérateurs à traiter les alertes.

### Maintenance des pompes

Isolation Forest est économiquement préférable
parmi les configurations retenues.

Toutefois, les performances de détection à temps
sont insuffisantes pour recommander un déploiement
autonome en l'état.

Une validation industrielle supplémentaire
est nécessaire.

## 13. Reproductibilité et temps d'exécution

Les expérimentations ont été exécutées sur
un ordinateur HP ENVY x360 équipé d'un
Intel Core i7-1250U, sous Ubuntu, sans GPU CUDA.

| Traitement | Temps mesuré |
|---|---:|
| Evaluation individuelle partie 2B | 51,44 s |
| Evaluation individuelle partie 3 | 2,19 s |
| Première exécution complète | 5 min 56 s |
| Dernière exécution complète | 6 min 24 s |
| Limite demandée | 15 min |

La dernière exécution complète inclut la génération
automatique des six graphiques des parties 2B et 3.

La contrainte temporelle est respectée
sur la machine utilisée.

La reproductibilité depuis un nouveau clone
et sur une machine de l'école reste à vérifier.

## 14. Limites

- Les coûts économiques sont hypothétiques.
- NEU-DET ne contient pas de tôles entièrement saines.
- Certaines images NEU-DET possèdent plusieurs
  types de défauts dans leurs annotations.
- La réduction à 15 images nominales ne garantit pas
  que seules 15 images contiennent une boîte inclusion.
- Le nombre de fausses boîtes reste important.
- La classification globale d'une image ne permet
  pas de garantir le type de chaque boîte.
- Les performances SKAB diminuent sur le test.
- Les modèles doivent être validés sur des données
  industrielles réelles.

## 15. Documentation et résultats

- [Sujet du projet](projet/SUJET.md)
- [Documentation technique détaillée](projet/README.md)
- [Suivi du projet](projet/SUIVI.md)
- [Hypothèses économiques](projet/HYPOTHESES.md)
- [Modèles entraînés](projet/poids/)
- [Résultats et graphiques](projet/resultats/)

Le rapport final sera disponible dans :

    projet/rapport.pdf

## 16. Utilisation de l'intelligence artificielle

Pour les contributions de Kaboré Wendpêgré,
ChatGPT a été utilisé pour la compréhension
des méthodes, la proposition et la correction
du code, le débogage, l'analyse des résultats
et la préparation de la documentation.

Les scripts ont été exécutés localement et
les résultats présentés proviennent des
expérimentations effectivement réalisées.

La déclaration collective reste à compléter
avec les autres membres.

## 17. Etat d'avancement

- [x] Inspection des tôles.
- [x] Recherche de défauts similaires.
- [x] Classification et localisation des défauts rares.
- [x] Détection des anomalies des pompes.
- [x] Analyse économique.
- [x] Analyse de sensibilité des parties 2B et 3.
- [x] Sauvegarde des modèles des parties 2B et 3.
- [x] Génération automatique des graphiques.
- [x] Intégration des contributions de Wendpêgré dans main.
- [x] Exécution du pipeline en moins de 15 minutes sur CPU.
- [ ] Confirmation collective des résultats.
- [ ] Vérification depuis un nouveau clone.
- [ ] Finalisation du rapport collectif.
- [ ] Vérification finale du rendu.
