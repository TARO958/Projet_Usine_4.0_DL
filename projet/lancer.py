"""Relance tout le projet, des données jusqu'aux résultats sur le test.

    uv run python projet/lancer.py                 # avec les poids sauvegardés dans projet/poids/ (rapide)
    uv run python projet/lancer.py --reentrainer   # refait aussi les entraînements longs

Prérequis : NEU-DET dans donnees/NEU/ (voir le README à la racine).
"""

import argparse

import p2_defauts_rares
import commun as c
import p1_classification
import p1_localisation
import p1_systeme
from commun import tp


def main():
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--reentrainer", action="store_true", help="refaire les entraînements longs")
    args = parser.parse_args()

    with tp.Chrono() as chrono:
        # Partie 1 : inspection des tôles
        p1_classification.main(args.reentrainer)
        p1_localisation.main(args.reentrainer)
        p1_systeme.main()
        # Partie 2 (défauts rares) et partie 3 (pompes) : à ajouter ici
        p2_defauts_rares.executer()

    c.titre(f"Terminé en {chrono.secondes / 60:.1f} min. Résultats dans {c.RESULTATS}")


if __name__ == "__main__":
    main()
