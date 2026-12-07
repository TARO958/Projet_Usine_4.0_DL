# Projet Usine 4.0 — Application au deep learning (ING3 IA, CY Tech)

Étude pour une aciérie de deux besoins : l'inspection automatique des tôles (type et position des défauts,
jeu NEU-DET) et la surveillance des pompes (jeu SKAB). Sujet complet : [`projet/SUJET.md`](projet/SUJET.md).

## Groupe

| Membre | Dossier des TD | Partie principale |
|---|---|---|
| Charles Delpech | [`charles_delpech/`](charles_delpech/) | Partie 1 : inspection des tôles |
| Samuel Zerrouk| [`samuel_zerrouk/`](samuel_zerrouk/) | à voir |
| Kaboré Wendpêgré | [`kabore_wendpegre/`](kabore_wendpregre/)| à voir|

## Organisation du dépôt

```
projet/              le projet : code du pipeline, poids des modèles retenus, résultats (et rapport.pdf à venir)
  commun.py          chemins, découpage commun de NEU-DET, hypothèses de coût, fonctions reprises des TD
  lancer.py          la commande unique qui relance tout le projet
  p1_*.py            partie 1 : classification, localisation, système complet
  poids/             modèles entraînés (relance sans réentraîner)
  resultats/         tableaux et figures produits par le pipeline
  HYPOTHESES.md      hypothèses de coût, dont découlent les seuils
  SUIVI.md           suivi du travail du groupe et décisions prises
prenom_nom/          les TD de chaque membre (.py complétés + sorties .html dans __marimo__/)
outils/, modeles/    fournis par le cours (ne pas modifier)
pyproject.toml, uv.lock, .python-version   environnement Python, géré par uv (ne pas modifier)
```

## Installation

1. Installer [uv](https://docs.astral.sh/uv/) (une fois par ordinateur) :
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh          # macOS / Linux
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # Windows
   ```
2. Cloner le dépôt et créer l'environnement :
   ```bash
   git clone https://github.com/TARO958/Projet_Usine_4.0_DL.git
   cd Projet_Usine_4.0_DL
   uv sync
   ```
3. Télécharger **NEU-DET** sur Kaggle (une version avec les images **et** les annotations `.xml`) et le
   décompresser dans `donnees/NEU/`. On doit obtenir `donnees/NEU/NEU-DET/IMAGES/` (1 800 images) et
   `donnees/NEU/NEU-DET/ANNOTATIONS/` (1 800 fichiers `.xml`). Les données ne sont pas versionnées.

## Lancer le pipeline

```bash
uv run python projet/lancer.py
```

- **Durée mesurée : 0,8 min** (MacBook Pro M4 Pro, CPU), à partir des poids sauvegardés dans `projet/poids/`.
- Pour refaire aussi les entraînements : `uv run python projet/lancer.py --reentrainer`
  (environ 22 min sur la même machine, dont 20 min pour YOLOv8n).

## Résultats

Tous les résultats sont écrits dans [`projet/resultats/`](projet/resultats/).

**Partie 1 — inspection des tôles** (test : 600 images, mesuré une seule fois, après tous les choix faits sur la validation)

| Système | Rappel localisation | Défauts manqués | Boîtes en trop | Mauvais type | Coût / image |
|---|---|---|---|---|---|
| Référence sans deep learning (écart au fond + SVM HOG/LBP) | 42,8 % | 823 | 1 818 | 35 | 1 404,9 € |
| YOLOv8n + EfficientNet-B0 | 98,1 % | 27 | 4 815 | 2 | 125,4 € |

Détail type par type : [`projet/resultats/p1_resultats.md`](projet/resultats/p1_resultats.md).

**Partie 2 — défauts rares** : à venir.
**Partie 3 — maintenance des pompes** : à venir.

## Usage des outils d'IA

Claude (Anthropic) a été utilisé pour GitHub et débugging.
