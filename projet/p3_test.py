"""Partie 3 — Evaluation finale des modèles retenus."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from p3_donnees import decouper_experiences, CAPTEURS

from p3_pretraitement import (
    preparer_donnees,
    charger_ensemble,
    construire_fenetres
)

from p3_autoencodeur import (
    AutoencodeurConv,
    erreur_reconstruction
)

from p3_evaluation import evaluer_systeme
from commun import tp


# Chemins vers les modèles et les résultats sauvegardés
DOSSIER = Path(__file__).parent
POIDS = DOSSIER / "poids"
RESULTATS = DOSSIER / "resultats"


def diagnostic_capteurs(modele, validation):
    """Analyser les erreurs de reconstruction par capteur."""

    # Regrouper les fenêtres de validation
    X = np.concatenate([
        exp["X"] for exp in validation
    ]).reshape(-1, 32, 8)

    # Récupérer les étiquettes réelles
    y = np.concatenate([
        exp["y"] for exp in validation
    ])

    modele.eval()

    # Reconstruction sans calcul de gradients
    with torch.no_grad():

        entree = torch.as_tensor(
            X, dtype=torch.float32
        )

        reconstruction = modele(entree)

        # Erreur moyenne sur la dimension temporelle
        erreurs = (
            (entree - reconstruction) ** 2
        ).numpy().mean(axis=1)

    # Erreur moyenne par capteur en fonctionnement normal
    normal = erreurs[y == 0].mean(axis=0)

    # Erreur moyenne par capteur en fonctionnement anormal
    anormal = erreurs[y == 1].mean(axis=0)

    diagnostic = []

    for i, capteur in enumerate(CAPTEURS):

        diagnostic.append({
            "capteur": capteur,
            "erreur_normale": float(normal[i]),
            "erreur_anormale": float(anormal[i]),

            # Comparaison des erreurs normales et anormales
            "ratio": float(
                anormal[i] / max(normal[i], 1e-8)
            )
        })

    # Classer les capteurs par ratio décroissant
    return sorted(
        diagnostic,
        key=lambda r: r["ratio"],
        reverse=True
    )


def main(reentrainer=False):
    """Evaluer les modèles retenus sur le jeu de test."""

    POIDS.mkdir(exist_ok=True)
    RESULTATS.mkdir(exist_ok=True)

    # Charger les configurations choisies sur la validation
    with open(RESULTATS / "p3_validation.json") as f:
        choix = json.load(f)

    # Sélection des deux meilleures configurations économiques
    # Une méthode classique et une méthode Deep Learning
    configurations = [
        r for r in choix
        if (
            r["modele"] == "Isolation Forest (classique)"
            and r["protocole"] == "A"
        ) or (
            r["modele"] == "Autoencodeur"
            and r["protocole"] == "C"
        )
    ]

    assert len(configurations) == 2

    systemes = []

    # 1. Préparation et vérification des modèles
    

    for config in configurations:

        protocole = config["protocole"]

        print(
            "\n===== PREPARATION :",
            config["modele"],
            "====="
        )

        # Préparer les données d'entraînement uniquement
        # lorsque le réentraînement est demandé
        if reentrainer:

            X_train, validation, scaler = preparer_donnees(
                protocole
            )

        else:

            # Charger le scaler déjà ajusté sur le train
            scaler = joblib.load(
                POIDS / f"p3_scaler_{protocole}.joblib"
            )

            # Reconstruire uniquement les fenêtres de validation
            _, val, _ = decouper_experiences()

            validation = [
                construire_fenetres(exp, scaler)
                for exp in charger_ensemble(val)
            ]

        X_val = np.concatenate([
            exp["X"] for exp in validation
        ])


        # 2. Méthode classique : Isolation Forest


        if protocole == "A":

            if reentrainer:

                print("Entrainement d'Isolation Forest...")

                modele = IsolationForest(
                    n_estimators=200,
                    max_samples="auto",
                    random_state=0
                )

                modele.fit(X_train)

            else:

                print("Chargement d'Isolation Forest...")

                modele = joblib.load(
                    POIDS / "p3_isolation_forest.joblib"
                )

            # Un score élevé correspond à une anomalie
            # Le signe négatif inverse le score de sklearn
            def calculer_scores(X, m=modele):
                return -m.score_samples(X)

   
        # 3. Deep Learning : Autoencodeur convolutif du TP3
  

        else:

            if reentrainer:

                print("Entrainement de l'autoencodeur...")

                tp.fixer_graine(0)

                modele = AutoencodeurConv(8)

                # Réutilisation de la fonction du TP3
                modele, pertes = tp.entrainer_autoencodeur(
                    modele,
                    X_train.reshape(-1, 32, 8),
                    epoques=30
                )

                modele = modele.cpu()

            else:

                print("Chargement de l'autoencodeur...")

                modele = AutoencodeurConv(8)

                sauvegarde = torch.load(
                    POIDS / "p3_autoencodeur.pt",
                    map_location="cpu"
                )

                modele.load_state_dict(
                    sauvegarde["etat"]
                )

            modele.eval()

            # Réutilisation du calcul d'erreur de mon TP3
            def calculer_scores(X, m=modele):

                return erreur_reconstruction(
                    m,
                    X.reshape(-1, 32, 8)
                )

            # Diagnostic des capteurs sur la validation
            diagnostic = diagnostic_capteurs(
                modele, validation
            )

            print("\n===== DIAGNOSTIC CAPTEURS =====")

            for r in diagnostic:

                print(
                    r["capteur"],
                    "| Ratio :",
                    round(r["ratio"], 4)
                )

     
        # 4. Vérification de la reproductibilité


        # Vérifier que les modèles reproduisent les coûts
        # obtenus précédemment sur la validation
        bilan = evaluer_systeme(
            validation,
            calculer_scores(X_val),
            config["seuil"],
            confirmation=config["confirmation"],
            rearmement=config["rearmement"]
        )

        assert bilan["cout"] == config["cout"], (
            "Le resultat de validation ne correspond pas : "
            f"{bilan['cout']} au lieu de {config['cout']}"
        )

        print(
            "\nValidation reproduite :",
            config["modele"],
            bilan["cout"],
            "euros"
        )

        # Sauvegarder les modèles seulement si un nouvel
        # entraînement a été effectué et vérifié
        if reentrainer:

            if protocole == "A":

                joblib.dump(
                    modele,
                    POIDS / "p3_isolation_forest.joblib"
                )

            else:

                torch.save(
                    {
                        "etat": modele.state_dict(),
                        "pertes": pertes
                    },
                    POIDS / "p3_autoencodeur.pt"
                )

            joblib.dump(
                scaler,
                POIDS / f"p3_scaler_{protocole}.joblib"
            )

        # Sauvegarder le diagnostic de l'autoencodeur
        if protocole == "C":

            with open(
                RESULTATS / "p3_diagnostic.json", "w"
            ) as f:

                json.dump(diagnostic, f, indent=4)

        # Conserver le système pour l'évaluation finale
        systemes.append(
            (config, scaler, calculer_scores)
        )


    # 5. Evaluation finale sur le jeu de test


    # Le test n'intervient ni dans l'entraînement
    # ni dans le choix des seuils
    _, _, test = decouper_experiences()

    experiences_test = charger_ensemble(test)

    resultats = []

    for config, scaler, calculer_scores in systemes:

        # Construire les fenêtres de test avec le scaler
        # précédemment ajusté sur l'entraînement
        fenetres = [
            construire_fenetres(exp, scaler)
            for exp in experiences_test
        ]

        X_test = np.concatenate([
            exp["X"] for exp in fenetres
        ])

        y_test = np.concatenate([
            exp["y"] for exp in fenetres
        ])

        # Calcul des scores d'anomalie
        scores = calculer_scores(X_test)

        # Evaluation économique avec les paramètres
        # fixés précédemment sur la validation
        bilan = evaluer_systeme(
            fenetres,
            scores,
            config["seuil"],
            confirmation=config["confirmation"],
            rearmement=config["rearmement"]
        )

        bilan["modele"] = config["modele"]
        bilan["protocole"] = config["protocole"]

        # Evaluation statistique
        bilan["average_precision"] = float(
            average_precision_score(y_test, scores)
        )

        resultats.append(bilan)

        print("\n===== TEST FINAL =====")

        for cle, valeur in bilan.items():
            print(cle, ":", valeur)

    # 6. Sauvegarde des résultats finaux


    with open(RESULTATS / "p3_test.json", "w") as f:

        json.dump(resultats, f, indent=4)

    print("\nResultats du test sauvegardes.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluation finale SKAB"
    )

    parser.add_argument(
        "--reentrainer",
        action="store_true",
        help="Reentrainer les modèles avant evaluation"
    )

    args = parser.parse_args()

    main(args.reentrainer)