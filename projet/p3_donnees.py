"""Partie 3 — Exploration et préparation des données SKAB."""

from pathlib import Path

import pandas as pd


DOSSIER_SKAB = (
    Path(__file__).resolve().parents[1]
    / "donnees" / "skab"
)

CAPTEURS = [
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS"
]


def charger_fichier(chemin):
    """Charger une expérience SKAB."""

    df = pd.read_csv(chemin, sep=";")

    df["datetime"] = pd.to_datetime(df["datetime"])

    # Le fichier anomaly-free représente le fonctionnement normal
    if chemin.parent.name == "anomaly-free":
        df["anomaly"] = 0
        df["changepoint"] = 0

    df = df.sort_values("datetime").reset_index(drop=True)

    return df


def explorer_experiences():
    """Inventorier les expériences par ordre chronologique."""
    from commun import tp
    tp.charger_skab()

    experiences = []

    for chemin in sorted(DOSSIER_SKAB.rglob("*.csv")):

        dates = pd.read_csv(
            chemin,
            sep=";",
            usecols=["datetime"],
            parse_dates=["datetime"]
        )["datetime"]

        experiences.append({
            "groupe": chemin.parent.name,
            "fichier": chemin.name,
            "debut": dates.min(),
            "fin": dates.max(),
            "observations": len(dates)
        })

    resume = pd.DataFrame(experiences)

    return resume.sort_values("debut").reset_index(drop=True)

def decouper_experiences():
    """Découpage chronologique des expériences SKAB."""

    resume = explorer_experiences()

    assert len(resume) == 35

    n = len(resume)

    fin_train = int(0.6 * n)
    fin_val = int(0.8 * n)

    train = resume.iloc[:fin_train].copy()
    val = resume.iloc[fin_train:fin_val].copy()
    test = resume.iloc[fin_val:].copy()

    # Vérifier l'absence de chevauchement entre ensembles
    assert train["fin"].max() < val["debut"].min()
    assert val["fin"].max() < test["debut"].min()

    return train, val, test

def afficher_decoupage():

    train, val, test = decouper_experiences()

    ensembles = {
        "train": train,
        "val": val,
        "test": test
    }

    for nom, donnees in ensembles.items():

        print(f"\n===== {nom.upper()} =====")

        print("Nombre de fichiers :", len(donnees))
        print("Observations :", donnees["observations"].sum())
        print("Début :", donnees["debut"].min())
        print("Fin :", donnees["fin"].max())

        print(
            donnees[["groupe", "fichier"]]
            .to_string(index=False)
        )

    print("\nDécoupage chronologique vérifié.")



def main():

    resume = explorer_experiences()

    print("===== EXPERIENCES SKAB =====")
    print(resume.to_string(index=False))

    print("\nNombre de fichiers :", len(resume))

    print(
        "Nombre total d'observations :",
        resume["observations"].sum()
    )

    print("\n===== FONCTIONNEMENT NORMAL =====")

    normal = charger_fichier(
        DOSSIER_SKAB / "anomaly-free" / "anomaly-free.csv"
    )

    print("Dimensions :", normal.shape)

    print("\nValeurs manquantes :")
    print(normal.isna().sum())

    print("\nStatistiques des capteurs :")
    print(normal[CAPTEURS].describe().round(4))

    print("\nIntervalles entre les mesures :")
    print(
        normal["datetime"].diff()
        .dt.total_seconds()
        .value_counts()
        .head(10)
    )


if __name__ == "__main__":
    main()
    afficher_decoupage()
