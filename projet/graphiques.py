"""Génération des graphiques des parties 2B et 3."""

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# Dossier contenant les résultats des expérimentations
RESULTATS = Path(__file__).parent / "resultats"

# Couleurs communes aux graphiques
CLASSIQUE = "#64748b"
DEEP = "#2563eb"


def lire_json(nom):
    """Charger un fichier de résultats JSON."""

    with open(RESULTATS / nom, encoding="utf-8") as f:
        return json.load(f)


def sauvegarder(fig, nom):
    """Sauvegarder une figure en haute résolution."""

    fig.tight_layout()

    fig.savefig(
        RESULTATS / nom,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Graphique sauvegardé :", nom)


# =========================================================
# PARTIE 2B : DEFAUTS RARES
# =========================================================

def graphique_p2b_classification():
    """Comparer les performances de classification."""

    resultats = lire_json("p2b_resultats_test.json")

    reference = resultats["reference"]
    deep = resultats["deep"]

    metriques = [
        "accuracy",
        "f1_macro",
        "rappel_rare"
    ]

    noms = [
        "Accuracy",
        "F1 macro",
        "Rappel inclusion"
    ]

    valeurs_ref = [
        100 * reference[m] for m in metriques
    ]

    valeurs_deep = [
        100 * deep[m] for m in metriques
    ]

    x = np.arange(len(noms))
    largeur = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    b1 = ax.bar(
        x - largeur / 2,
        valeurs_ref,
        largeur,
        label="SVM",
        color=CLASSIQUE
    )

    b2 = ax.bar(
        x + largeur / 2,
        valeurs_deep,
        largeur,
        label="CLIP + régression logistique",
        color=DEEP
    )

    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)

    ax.set_xticks(x, noms)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Performance (%)")
    ax.set_title("Classification des défauts rares — Test")
    ax.legend(loc="lower center")
    ax.grid(axis="y", alpha=0.2)

    sauvegarder(fig, "p2b_classification_test.png")


def graphique_p2b_seuil():
    """Visualiser le choix économique du seuil YOLO."""

    resultats = lire_json(
        "p2b_systeme_validation.json"
    )

    essais = resultats["essais"]
    meilleur = resultats["meilleur"]

    seuils = [r["seuil"] for r in essais]
    couts = [r["cout"] for r in essais]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        seuils,
        couts,
        marker="o",
        markersize=4,
        color=DEEP,
        label="Coût total"
    )

    # Identifier le seuil optimal sur la validation
    ax.scatter(
        meilleur["seuil"],
        meilleur["cout"],
        color="red",
        s=80,
        zorder=5,
        label=f"Minimum : {meilleur['cout']:,.0f} €"
    )

    ax.axvline(
        meilleur["seuil"],
        color="red",
        linestyle="--",
        alpha=0.5
    )

    ax.set_xlabel("Seuil de confiance YOLO")
    ax.set_ylabel("Coût total (€)")
    ax.set_title("Optimisation du seuil — Validation")
    ax.legend()
    ax.grid(alpha=0.2)

    sauvegarder(fig, "p2b_optimisation_seuil.png")


def graphique_p2b_couts():
    """Comparer les coûts des systèmes sur le test."""

    resultats = lire_json("p2b_resultats_test.json")

    couts = [
        resultats["reference"]["cout"],
        resultats["deep"]["cout"]
    ]

    noms = [
        "Méthode classique",
        "YOLO + CLIP"
    ]

    reduction = 100 * (1 - couts[1] / couts[0])

    fig, ax = plt.subplots(figsize=(7, 5))

    barres = ax.bar(
        noms,
        couts,
        color=[CLASSIQUE, DEEP],
        width=0.5
    )

    ax.bar_label(
        barres,
        labels=[f"{v:,.0f} €" for v in couts],
        padding=5
    )

    ax.set_ylim(0, max(couts) * 1.2)
    ax.set_ylabel("Coût total (€)")

    ax.set_title(
        f"Inspection des défauts rares — Test\n"
        f"Réduction du coût : {reduction:.2f} %"
    )

    ax.grid(axis="y", alpha=0.2)

    sauvegarder(fig, "p2b_comparaison_couts.png")


# =========================================================
# PARTIE 3 : MAINTENANCE DES POMPES
# =========================================================

def graphique_p3_couts():
    """Comparer Isolation Forest et l'autoencodeur."""

    validation = lire_json("p3_validation.json")
    test = lire_json("p3_test.json")

    # Récupérer uniquement les configurations retenues
    def trouver(resultats, modele, protocole):

        return next(
            r for r in resultats
            if r["modele"] == modele
            and r["protocole"] == protocole
        )

    nom_if = "Isolation Forest (classique)"
    nom_ae = "Autoencodeur"

    couts_if = [
        trouver(validation, nom_if, "A")["cout"],
        trouver(test, nom_if, "A")["cout"]
    ]

    couts_ae = [
        trouver(validation, nom_ae, "C")["cout"],
        trouver(test, nom_ae, "C")["cout"]
    ]

    x = np.arange(2)
    largeur = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    b1 = ax.bar(
        x - largeur / 2,
        couts_if,
        largeur,
        color=CLASSIQUE,
        label="Isolation Forest"
    )

    b2 = ax.bar(
        x + largeur / 2,
        couts_ae,
        largeur,
        color=DEEP,
        label="Autoencodeur"
    )

    ax.bar_label(b1, fmt="%.0f €", padding=3)
    ax.bar_label(b2, fmt="%.0f €", padding=3)

    ax.set_xticks(x, ["Validation", "Test"])

    ax.set_ylim(
        0,
        max(couts_if + couts_ae) * 1.25
    )

    ax.set_ylabel("Coût total (€)")
    ax.set_title("Maintenance prédictive des pompes")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    sauvegarder(fig, "p3_comparaison_couts.png")


def graphique_p3_alertes():
    """Comparer les alertes obtenues sur le test."""

    test = lire_json("p3_test.json")

    reference = next(
        r for r in test
        if r["modele"] == "Isolation Forest (classique)"
    )

    deep = next(
        r for r in test
        if r["modele"] == "Autoencodeur"
    )

    metriques = ["tp", "fn", "fp"]

    noms = [
        "Détections à temps",
        "Anomalies manquées\nou tardives",
        "Fausses alertes"
    ]

    x = np.arange(len(noms))
    largeur = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    b1 = ax.bar(
        x - largeur / 2,
        [reference[m] for m in metriques],
        largeur,
        color=CLASSIQUE,
        label="Isolation Forest"
    )

    b2 = ax.bar(
        x + largeur / 2,
        [deep[m] for m in metriques],
        largeur,
        color=DEEP,
        label="Autoencodeur"
    )

    ax.bar_label(b1, padding=3)
    ax.bar_label(b2, padding=3)

    ax.set_xticks(x, noms)
    ax.set_ylabel("Nombre d'événements ou d'alertes")
    ax.set_title("Détection des anomalies SKAB — Test")
    ax.set_ylim(0, max(reference["fp"], deep["fp"]) * 1.2)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    sauvegarder(fig, "p3_comparaison_alertes.png")


def graphique_p3_capteurs():
    """Visualiser les erreurs de reconstruction par capteur."""

    diagnostic = lire_json("p3_diagnostic.json")

    diagnostic = sorted(
        diagnostic,
        key=lambda r: r["ratio"]
    )

    capteurs = [r["capteur"] for r in diagnostic]
    ratios = [r["ratio"] for r in diagnostic]

    fig, ax = plt.subplots(figsize=(9, 5))

    barres = ax.barh(
        capteurs,
        ratios,
        color=DEEP
    )

    ax.bar_label(barres, fmt="%.3f", padding=4)

    # Ratio égal à 1 : erreurs moyennes identiques
    # en fonctionnement normal et anormal
    ax.axvline(
        1,
        color="red",
        linestyle="--",
        label="Ratio = 1"
    )

    ax.set_xlim(0, max(max(ratios), 1) * 1.2)
    ax.set_xlabel("Erreur anormale / erreur normale")
    ax.set_title("Diagnostic des capteurs — Validation")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    sauvegarder(fig, "p3_diagnostic_capteurs.png")


# =========================================================
# EXECUTION PRINCIPALE
# =========================================================

def main():
    """Générer toutes les figures des parties 2B et 3."""

    RESULTATS.mkdir(exist_ok=True)

    print("\n===== GRAPHIQUES PARTIE 2B =====")

    graphique_p2b_classification()
    graphique_p2b_seuil()
    graphique_p2b_couts()

    print("\n===== GRAPHIQUES PARTIE 3 =====")

    graphique_p3_couts()
    graphique_p3_alertes()
    graphique_p3_capteurs()

    print("\nToutes les figures ont été sauvegardées.")


if __name__ == "__main__":
    main()