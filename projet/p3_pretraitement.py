"""Partie 3 — Normalisation et fenêtrage temporel."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from p3_donnees import (
    DOSSIER_SKAB,
    CAPTEURS,
    charger_fichier,
    decouper_experiences
)

TAILLE_FENETRE = 32
PAS = 4


def charger_ensemble(resume):
    """Charger les fichiers d'un ensemble séparément."""

    experiences = []

    for ligne in resume.itertuples(index=False):

        chemin = DOSSIER_SKAB / ligne.groupe / ligne.fichier

        experiences.append({
            "nom": f"{ligne.groupe}/{ligne.fichier}",
            "df": charger_fichier(chemin)
        })

    return experiences


def preparer_train(experiences):
    """Identifier les observations normales sans doublons."""

    dates_anormales = set()
    dates_vues = set()
    observations = []

    for exp in experiences:
        df = exp["df"]
        dates_anormales.update(
            df.loc[df["anomaly"] == 1, "datetime"]
        )

    for exp in experiences:

        df = exp["df"]
        X = df[CAPTEURS].to_numpy(dtype=float, copy=True)

        masque = np.zeros(len(df), dtype=bool)

        for i, date in enumerate(df["datetime"]):

            if (
                df["anomaly"].iloc[i] == 0
                and date not in dates_anormales
                and date not in dates_vues
                and np.isfinite(X[i]).all()
            ):
                masque[i] = True
                dates_vues.add(date)

        exp["masque"] = masque
        observations.append(X[masque])

    X_normal = np.concatenate(observations)

    scaler = StandardScaler()
    scaler.fit(X_normal)

    print("Observations normales uniques :", len(X_normal))

    return scaler


def construire_fenetres(exp, scaler, train=False):
    """Construire les fenêtres sans mélanger les expériences."""

    df = exp["df"]

    X = df[CAPTEURS].to_numpy(dtype=float, copy=True)

    # Identifier les mesures invalides
    valides = np.isfinite(X).all(axis=1)
    X[~valides] = np.nan

    X = scaler.transform(X)

    anomalies = df["anomaly"].to_numpy()

    intervalles = (
        df["datetime"].diff().dt.total_seconds().to_numpy()
    )

    fenetres = []
    etiquettes = []
    indices_fin = []

    for fin in range(TAILLE_FENETRE - 1, len(df), PAS):

        debut = fin - TAILLE_FENETRE + 1

        # Refuser les fenêtres avec mesures invalides
        if not valides[debut:fin + 1].all():
            continue

        # Refuser les grandes interruptions temporelles
        ecarts = intervalles[debut + 1:fin + 1]

        if not ((ecarts > 0) & (ecarts <= 2)).all():
            continue

        # Entraînement uniquement sur les périodes normales
        if train:
            if not exp["masque"][debut:fin + 1].all():
                continue

        fenetre = X[debut:fin + 1]

        fenetres.append(fenetre.flatten())
        etiquettes.append(anomalies[fin])
        indices_fin.append(fin)

    dimension = TAILLE_FENETRE * len(CAPTEURS)

    return {
        "nom": exp["nom"],
        "X": np.asarray(
            fenetres, dtype=np.float32
        ).reshape(-1, dimension),
        "y": np.asarray(etiquettes, dtype=int),
        "indices_fin": np.asarray(indices_fin, dtype=int),
        "df": df
    }


def preparer_donnees(protocole="C"):
    train, val, _ = decouper_experiences()

    experiences_train = charger_ensemble(train)
    if protocole == "A":

        experiences_train = [
            exp for exp in experiences_train
            if exp["nom"].startswith("anomaly-free/")
        ]

    elif protocole == "B":

        experiences_train = [
            exp for exp in experiences_train
            if not exp["nom"].startswith("anomaly-free/")
        ]

        for exp in experiences_train:
            exp["df"] = exp["df"].iloc[:400].copy()

    elif protocole != "C":
        raise ValueError("Protocole inconnu")
    experiences_val = charger_ensemble(val)

    scaler = preparer_train(experiences_train)

    fenetres_train = [
        construire_fenetres(exp, scaler, train=True)
        for exp in experiences_train
    ]

    fenetres_val = [
        construire_fenetres(exp, scaler)
        for exp in experiences_val
    ]

    X_train = np.concatenate([
        exp["X"] for exp in fenetres_train
    ])

    return X_train, fenetres_val, scaler


def main():

    X_train, validation, scaler = preparer_donnees()

    print("\n===== ENTRAINEMENT =====")
    print("Dimensions :", X_train.shape)
    print("Valeurs invalides :", (~np.isfinite(X_train)).sum())

    print("\n===== VALIDATION =====")

    for exp in validation:

        print(
            exp["nom"],
            "| Dimensions :", exp["X"].shape,
            "| Anomalies :", exp["y"].sum()
        )

    print(
        "\nNombre total de fenêtres de validation :",
        sum(len(exp["X"]) for exp in validation)
    )


if __name__ == "__main__":
    main()