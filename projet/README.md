# Projet Usine 4.0 — Applications du Deep Learning

**CY Tech — ING3 Intelligence Artificielle** — Année universitaire 2026-2027

Étude, pour une aciérie, de deux besoins industriels : l'inspection automatique des tôles (jeu NEU-DET) et la
maintenance prédictive des pompes (jeu SKAB). Pour chaque besoin, une méthode classique sert de référence et le
deep learning doit montrer ce qu'il apporte, sur des critères statistiques et économiques.

Le sujet complet est dans [`projet/SUJET.md`](projet/SUJET.md). Le rapport final sera dans `projet/rapport.pdf`.

## 1. Membres du groupe

| Membre | Dossier des TD | Partie principale |
|---|---|---|
| Charles Delpech | [`charles_delpech/`](charles_delpech/) | Partie 1 : inspection des tôles |
| Samuel Zerrouk | `samuel_zerrouk/` (à ajouter) | Partie 2A : recherche de défauts similaires |
| Kaboré Wendpêgré Hugues Anselme | [`wendpegre_kabore/`](wendpegre_kabore/) | Partie 2B : défauts rares ; partie 3 : pompes |

## 2. Organisation du dépôt

```
Projet_Usine_4.0_DL/
├── README.md                 ce fichier
├── charles_delpech/          TD de chaque membre (.py complétés + sorties .html dans __marimo__/)
├── wendpegre_kabore/
├── projet/
│   ├── SUJET.md              sujet du projet
│   ├── HYPOTHESES.md         hypothèses de coût, dont découlent tous les seuils
│   ├── SUIVI.md              suivi du travail et décisions du groupe
│   ├── lancer.py             la commande unique qui relance tout
│   ├── commun.py             chemins, découpage commun de NEU-DET, coûts, fonctions reprises des TD
│   ├── p1_*.py               partie 1 : classification, localisation, système complet
│   ├── p2_defauts_rares.py   partie 2A : recherche de défauts similaires
│   ├── p2b_*.py              partie 2B : classification et localisation avec 15 inclusions
│   ├── p3_*.py               partie 3 : données, prétraitement, modèles, évaluation SKAB
│   ├── graphiques.py         figures des parties 2B et 3
│   ├── poids/                modèles retenus (le pipeline se relance sans réentraîner)
│   └── resultats/            tableaux et figures produits par le pipeline
├── outils/, modeles/         fournis par le cours (ne pas modifier)
└── pyproject.toml, uv.lock   environnement Python géré par uv (ne pas modifier)
```

Les dossiers `donnees/`, `cache/` et `sorties/` sont locaux et ne sont pas versionnés.

## 3. Installation

1. Installer [uv](https://docs.astral.sh/uv/), une fois par ordinateur :
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh                                     # macOS / Linux
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
   ```
2. Cloner le dépôt (privé : un accès collaborateur est nécessaire) et créer l'environnement :
   ```bash
   git clone https://github.com/TARO958/Projet_Usine_4.0_DL.git
   cd Projet_Usine_4.0_DL
   uv sync
   ```
3. Télécharger **NEU-DET** sur Kaggle : https://www.kaggle.com/datasets/ousmanesangary/neu-det (version ...),
   et le décompresser dans `donnees/NEU/`. On doit obtenir `donnees/NEU/NEU-DET/IMAGES/` (1 800 images) et
   `donnees/NEU/NEU-DET/ANNOTATIONS/` (1 800 fichiers `.xml`). **Tous les résultats ont été obtenus avec cette
   version** : une autre version de NEU-DET donne un autre découpage et d'autres chiffres.

SKAB est téléchargé automatiquement au premier lancement, dans `donnees/skab/`.

## 4. Lancer le pipeline

Depuis la racine du dépôt :

```bash
uv run python projet/lancer.py
```

La commande enchaîne les trois parties, à partir des modèles sauvegardés dans `projet/poids/`, puis écrit les
résultats et les figures dans `projet/resultats/`.

| Exécution | Machine | Durée mesurée |
|---|---|---:|
| Pipeline complet, poids sauvegardés | MacBook Pro M4 Pro, CPU | 1 min 36 s |
| Pipeline complet, poids sauvegardés | HP ENVY x360, Intel Core i7-1250U, Ubuntu, CPU | 6 min 24 s |

Pour refaire aussi les entraînements longs (plus de 15 minutes : environ 20 min pour le YOLO de la partie 1 et
17 min pour celui de la partie 2B sur CPU) :

```bash
uv run python projet/lancer.py --reentrainer
```

Les étapes de choix sur la validation de la partie 2B et de la partie 3 se relancent séparément :

```bash
uv run python projet/p2b_systeme.py      # seuil YOLO de la partie 2B
uv run python projet/p3_evaluation.py    # modèles, protocoles et seuils de la partie 3
```

## 5. Démarche commune

- **Un seul découpage de NEU-DET** pour tout le projet (`tp.decoupage_neu()`) : 1 080 images d'entraînement,
  120 de validation, 600 de test (180 / 20 / 100 par type). Classifieur et détecteur sont testés sur les mêmes images.
- **Tous les choix** (modèles, réglages, seuils) **se font sur la validation** ; le test n'est mesuré qu'une fois.
- **Une référence sans deep learning**, réglée sur la validation, pour chaque partie.
- **Des seuils issus des coûts** ([`HYPOTHESES.md`](projet/HYPOTHESES.md)) plutôt que du meilleur F1.

| Inspection des tôles | Coût supposé | Pompes | Coût supposé |
|---|---:|---|---:|
| Défaut manqué | 1 000 € | Anomalie manquée ou tardive | 5 000 € |
| Boîte en trop (fausse alerte) | 10 € | Fausse alerte | 100 € |
| Mauvais type de défaut | 50 € | Délai maximal de détection utile | 30 s |

Ces coûts sont des hypothèses du projet, pas des montants mesurés à l'usine. Des analyses de sensibilité
(coût d'un oubli divisé ou multiplié par 2) vérifient que les seuils retenus en dépendent peu.

## 6. Résultats sur le test

### Partie 1 — Inspection des tôles (600 images)

Référence : localisation par écart au fond local + SVM sur descripteurs HOG et LBP.
Deep learning : YOLOv8n pour la localisation + EfficientNet-B0 (extraction de caractéristiques et régression
logistique) pour le type, retenu sur la validation face à YOLO seul. Seuil de confiance : 0,03.

| Indicateur | Référence | Deep learning |
|---|---:|---:|
| Accuracy du type de défaut | 94,2 % | 99,7 % |
| Rappel de localisation | 42,8 % | 98,1 % |
| Défauts manqués | 823 | 27 |
| Boîtes en trop | 1 818 | 4 815 |
| Coût total | 842 930 € | 75 250 € |
| Coût par image | 1 404,9 € | 125,4 € |

Détail type par type : [`projet/resultats/p1_resultats.md`](projet/resultats/p1_resultats.md).

![Accuracy selon le nombre d'images](projet/resultats/p1_courbe_nb_images.png)

### Partie 2A — Recherche de défauts similaires (`inclusion` réduite à 15 images)

Pour chaque image requête, les 5 images d'entraînement les plus proches (similarité cosinus) ; métrique :
précision@5.

| Méthode | Entraînement | Test, macro | Test, `inclusion` |
|---|---|---:|---:|
| Classique (pixels + histogrammes) | complet | 44,9 % | 76,2 % |
| Classique (pixels + histogrammes) | 15 inclusions | 41,0 % | 18,4 % |
| CLIP | complet | 98,8 % | 98,2 % |
| CLIP | 15 inclusions | 96,0 % | 78,4 % |

### Partie 2B — Inspection avec 15 inclusions seulement

Référence : localisation par écart au fond + SVM. Deep learning : YOLOv8n réentraîné avec 15 inclusions + CLIP et
régression logistique pour le type. Seuil de confiance choisi sur la validation : 0,05.

| Indicateur | Référence | Deep learning |
|---|---:|---:|
| Accuracy du type | 84,50 % | 99,83 % |
| Rappel sur `inclusion` (type) | 33 % | 99 % |
| Rappel de localisation | 42,77 % | 96,18 % |
| Défauts manqués | 823 | 55 |
| Boîtes en trop | 1 818 | 3 274 |
| Coût total | 845 830 € | 87 790 € |
| Coût par image | 1 409,72 € | 146,32 € |

Par rapport au système complet de la partie 1, ne garder que 15 inclusions fait passer les défauts manqués de 27 à
55 et le coût par image de 125,4 € à 146,3 € (+17 %). Le type, lui, reste bien reconnu grâce à CLIP.

![Comparaison des coûts, partie 2B](projet/resultats/p2b_comparaison_couts.png)

### Partie 3 — Maintenance des pompes (SKAB)

35 expériences découpées dans le temps (21 entraînement, 7 validation, 7 test) ; fenêtres de 32 mesures, pas de 4,
8 capteurs ; normalisation ajustée sur les données normales d'entraînement seulement. Trois protocoles
d'entraînement comparés sur la validation (A : `anomaly-free` seul ; B : début des expériences ; C : toutes les
observations normales).

| Indicateur | Isolation Forest (protocole A) | Autoencodeur convolutif (protocole C) |
|---|---:|---:|
| Anomalies détectées à temps | 3 / 7 | 3 / 7 |
| Anomalies manquées ou tardives | 4 | 4 |
| Fausses alertes | 57 | 117 |
| Average Precision | 36,8 % | 38,9 % |
| Coût en validation | 5 900 € | 19 200 € |
| Coût en test | 25 700 € | 31 700 € |

![Comparaison des coûts, partie 3](projet/resultats/p3_comparaison_couts.png)

## 7. Principales limites

- Les coûts sont des hypothèses, et NEU-DET ne contient aucune tôle saine : les fausses alertes sur tôle saine ne
  sont pas mesurables.
- Les systèmes d'inspection produisent beaucoup de boîtes en trop (environ 8 par image dans la partie 1).
- 42 images de test sur 600 contiennent plusieurs types de défauts ; le « type réel » retenu est celui de la
  première boîte annotée, ce qui peut fausser au plus 2 100 € du coût de la partie 1. Pour la même raison, réduire
  `inclusion` à 15 images ne garantit pas qu'il ne reste que 15 boîtes `inclusion` dans l'entraînement.
- La validation est petite (20 images par type) : elle ne départage plus les classifieurs deep learning, tous
  proches de 100 %.
- Pompes : le coût passe de 5 900 € en validation à 25 700 € en test ; les deux systèmes ne détectent à temps
  que 3 anomalies sur 7.

## 8. Recommandations (résumé)

- **Inspection des tôles** : déployer sous conditions, en aide à l'opérateur, après validation sur des images de la
  ligne (dont des tôles saines) et une réduction du nombre de boîtes en trop.
- **Défauts rares** : YOLO + CLIP reste exploitable avec 15 exemples, pour un pilote supervisé.
- **Pompes** : ne pas déployer en l'état ; Isolation Forest est le moins coûteux, mais la détection à temps est
  insuffisante.

L'argumentation complète est dans le rapport.

## 9. Usage des outils d'IA

- **Charles Delpech** : Claude (Anthropic) a écrit le pipeline de la partie 1 (organisation en scripts, sélection
  sur la validation, choix des seuils par le coût, comparaison des systèmes) à partir des fonctions de nos TD, et a
  aidé à la gestion du dépôt Git, à l'unification des données et à la rédaction de ce README.
- **Kaboré Wendpêgré** : ChatGPT a été utilisé pour la compréhension des méthodes, la proposition et la correction
  du code, le débogage, l'analyse des résultats et la préparation de la documentation.
- **Samuel Zerrouk** : ... (à compléter)

Tous les résultats présentés proviennent d'exécutions réelles du pipeline.