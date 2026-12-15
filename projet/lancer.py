"""Relance tout le projet Usine 4.0.

Mode rapide :
    uv run python projet/lancer.py

Avec réentraînement :
    uv run python projet/lancer.py --reentrainer

Prérequis :
    - NEU-DET dans donnees/NEU/
    - SKAB dans donnees/skab/
    - Modèles sauvegardés dans projet/poids/
"""

import argparse

import commun as c
from commun import tp

import p1_classification
import p1_localisation
import p1_systeme

import p2_defauts_rares
import p2b_localisation
import p2b_test

import p3_test
import graphiques


def main():

    parser = argparse.ArgumentParser(
        description="Pipeline du projet Usine 4.0"
    )

    parser.add_argument(
        "--reentrainer",
        action="store_true",
        help="Refaire les entraînements longs"
    )

    args = parser.parse_args()

    # Mesurer le temps total d'exécution
    with tp.Chrono() as chrono:

        # Partie 1 : inspection des tôles
        p1_classification.main(args.reentrainer)
        p1_localisation.main(args.reentrainer)
        p1_systeme.main()

        # Partie 2A : recherche de défauts similaires
        p2_defauts_rares.executer()

        # Partie 2B : inspection des défauts rares
        config_rare = p2b_localisation.preparer_jeu_yolo_rare()

        if args.reentrainer:
            p2b_localisation.entrainer_yolo_rare(config_rare)

        p2b_test.main(args.reentrainer)

        # Partie 3 : maintenance des pompes
        p3_test.main(args.reentrainer)

        # Génération automatique des graphiques
        graphiques.main()

    # Afficher le temps total d'exécution
    c.titre(
        f"Terminé en {chrono.secondes / 60:.1f} min. "
        f"Résultats dans {c.RESULTATS}"
    )


if __name__ == "__main__":
    main()