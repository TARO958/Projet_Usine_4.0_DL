"""Partie 3 — Evaluation économique et temporelle."""

import numpy as np
import json
from p3_pretraitement import PAS

COUT_FN = 5000
COUT_FP = 100
DELAI_MAX = 30

def extraire_alertes(indices, actif, confirmation=1,
                     rearmement=1):

    alertes = []

    compteur_haut = 0
    compteur_bas = 0
    alarme = False

    precedent = None

    for indice, anomalie in zip(indices, actif):

        # Interruption des fenêtres disponibles
        if precedent is not None and indice - precedent != PAS:
            compteur_haut = 0
            compteur_bas = 0
            alarme = False

        if anomalie:

            compteur_haut += 1
            compteur_bas = 0

            if not alarme and compteur_haut >= confirmation:

                alertes.append(indice)
                alarme = True

        else:

            compteur_haut = 0
            compteur_bas += 1

            if compteur_bas >= rearmement:
                alarme = False

        precedent = indice

    return np.asarray(alertes, dtype=int)

def evaluer_experience(
    exp, scores, seuil,
    delai_max=DELAI_MAX,
    confirmation=1,
    rearmement=1
):
    """Evaluer les alertes sur une expérience complète."""

    df = exp["df"]
    indices = exp["indices_fin"]

    dates = df["datetime"].to_numpy()
    y = df["anomaly"].to_numpy(dtype=int)

    # Détection des véritables épisodes d'anomalie
    transitions = np.diff(np.r_[0, y, 0])

    debuts = np.where(transitions == 1)[0]
    fins = np.where(transitions == -1)[0] - 1

    # Fenêtres signalées par le modèle
    actif = np.asarray(scores) >= seuil

    # Compter les débuts d'alertes, pas chaque fenêtre
    alertes = extraire_alertes(
    indices, actif, confirmation, rearmement
)

    fp = int(np.sum(y[alertes] == 0))
    tp = 0
    fn = 0
    retards = 0
    delais = []

    for debut, fin in zip(debuts, fins):

        detections = alertes[
            (alertes >= debut) & (alertes <= fin)
        ]

        if len(detections) == 0:
            fn += 1
            continue

        delai = float(
            (dates[detections[0]] - dates[debut])
            / np.timedelta64(1, "s")
        )

        delais.append(delai)

        if delai <= delai_max:
            tp += 1
        else:
            fn += 1
            retards += 1

    return {
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "retards": retards,
        "delais": delais
    }


def evaluer_systeme(
    validation, scores, seuil,
    delai_max=DELAI_MAX, facteur_fn=1,
    confirmation=1, rearmement=1
):

    total = {
        "tp": 0,
        "fn": 0,
        "fp": 0,
        "retards": 0,
        "delais": []
    }

    position = 0

    for exp in validation:

        n = len(exp["X"])

        resultat = evaluer_experience(
            exp,
            scores[position:position + n],
            seuil,
            delai_max,
            confirmation,
            rearmement
        )

        for cle in ["tp", "fn", "fp", "retards"]:
            total[cle] += resultat[cle]

        total["delais"].extend(resultat["delais"])

        position += n

    assert position == len(scores)

    total["cout"] = (
        COUT_FN * facteur_fn * total["fn"]
        + COUT_FP * total["fp"]
    )

    total["seuil"] = float(seuil)

    total["confirmation"] = confirmation
    total["rearmement"] = rearmement

    return total


def optimiser_seuil(validation, scores,
                     delai_max=DELAI_MAX, facteur_fn=1):

    scores = np.asarray(scores, dtype=float)

    # Grille de 201 quantiles
    seuils = np.unique(np.r_[
        np.quantile(scores, np.linspace(0, 1, 201)),
        np.nextafter(scores.max(), np.inf)
    ])

    politiques = [
        (1, 1),
        (2, 3),
        (3, 5)
    ]

    resultats = [
        evaluer_systeme(
            validation, scores, seuil,
            delai_max, facteur_fn,
            confirmation, rearmement
        )
        for confirmation, rearmement in politiques
        for seuil in seuils
    ]

    return min(
        resultats,
        key=lambda r: (r["cout"], r["fn"], r["fp"])
    )

def analyser_sensibilite(validation, scores, bilan):

    scenarios = [
        ("Reference", 30, 1),
        ("Cout FN divise par 2", 30, 0.5),
        ("Cout FN multiplie par 2", 30, 2),
        ("Delai de 15 secondes", 15, 1),
        ("Delai de 60 secondes", 60, 1)
    ]

    resultats = []

    for nom, delai, facteur in scenarios:

        # Performance de la configuration deja retenue
        fixe = evaluer_systeme(
            validation,
            scores,
            bilan["seuil"],
            delai,
            facteur,
            bilan["confirmation"],
            bilan["rearmement"]
        )

        # Performance apres recalibrage du seuil
        optimal = optimiser_seuil(
            validation, scores, delai, facteur
        )

        resultats.append({
            "scenario": nom,
            "delai_max": delai,
            "facteur_fn": facteur,
            "configuration_fixe": fixe,
            "configuration_optimisee": optimal
        })

        print(
            nom,
            "| Cout fixe :", fixe["cout"],
            "| Cout optimise :", optimal["cout"],
            "| Seuil optimise :", optimal["seuil"]
        )

    return resultats

def main():

    from pathlib import Path
    import torch

    from commun import tp
    from p3_pretraitement import preparer_donnees
    from p3_autoencodeur import (
        AutoencodeurConv,
        erreur_reconstruction
    )

    dossier = Path(__file__).parent / "poids"

    fichiers = {
        "A": "p3_autoencodeur_A.pt",
        "B": "p3_autoencodeur_B.pt",
        "C": "p3_autoencodeur.pt"
    }

    resultats = []
    sensibilites = []

    for protocole in ["A", "B", "C"]:

        print(f"\n===== PROTOCOLE {protocole} =====")

        X_train, validation, scaler = preparer_donnees(
            protocole
        )

        X_val = np.concatenate([
            exp["X"] for exp in validation
        ])

        X_train = X_train.reshape(-1, 32, 8)
        X_val = X_val.reshape(-1, 32, 8)

        # Méthodes classiques du TP3
        scores = tp.scores_classiques(
            X_train, X_val, graine=0
        )

        # Chargement de l'autoencodeur déjà entraîné
        modele = AutoencodeurConv(8)

        sauvegarde = torch.load(
            dossier / fichiers[protocole],
            map_location="cpu"
        )

        modele.load_state_dict(sauvegarde["etat"])
        modele.eval()

        scores["Autoencodeur"] = erreur_reconstruction(
            modele, X_val
        )


        from sklearn.ensemble import IsolationForest

        a = X_train.reshape(len(X_train), -1)
        b = X_val.reshape(len(X_val), -1)

        for taille in [128, 512, 1024]:

            foret = IsolationForest(
                n_estimators=200,
                max_samples=taille,
                random_state=0,
                n_jobs=-1
            )

            foret.fit(a)

            nom = f"Isolation Forest (samples={taille})"

            scores[nom] = -foret.score_samples(b)

        # Optimisation économique
        for nom, valeurs in scores.items():

            bilan = optimiser_seuil(
                validation, valeurs
            )

            bilan["modele"] = nom
            bilan["protocole"] = protocole

            resultats.append(bilan)
            if (
                protocole == "A"
                and nom == "Isolation Forest (classique)"
            ) or (
                protocole == "C"
                and nom == "Autoencodeur"
            ):

                print("\n===== ANALYSE DE SENSIBILITE =====")

                sensibilites.append({
                    "modele": nom,
                    "protocole": protocole,
                    "resultats": analyser_sensibilite(
                        validation, valeurs, bilan
                    )
                })

            print(f"\n{nom}")
            print("Seuil :", bilan["seuil"])
            print("Confirmation :", bilan["confirmation"])
            print("Rearmement :", bilan["rearmement"])
            print("Détections à temps :", bilan["tp"])
            print("Anomalies manquées :", bilan["fn"])
            print("Fausses alertes :", bilan["fp"])
            print("Retards :", bilan["retards"])
            print("Délais :", bilan["delais"])
            print("Coût :", bilan["cout"], "euros")

    print("\n===== CLASSEMENT ECONOMIQUE =====")

    for r in sorted(resultats, key=lambda x: x["cout"]):

        print(
            r["modele"],
            "| Protocole", r["protocole"],
            "| Coût :", r["cout"], "euros"
        )
    

    destination = Path(__file__).parent / "resultats"
    destination.mkdir(exist_ok=True)

    with open(
        destination / "p3_validation.json", "w"
    ) as f:
        json.dump(resultats, f, indent=4)

    with open(
        destination / "p3_sensibilite.json", "w"
    ) as f:
        json.dump(sensibilites, f, indent=4)

    print("\nResultats sauvegardes.")
   
if __name__ == "__main__":
    main()