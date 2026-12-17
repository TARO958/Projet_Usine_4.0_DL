from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np


RESULTATS = Path(__file__).parent / "resultats"

with open(RESULTATS / "p2_recherche_val.json", encoding="utf-8") as fichier:
    validation = json.load(fichier)

with open(RESULTATS / "p2_recherche_test.json", encoding="utf-8") as fichier:
    test = json.load(fichier)


configurations = [
    ("Classique\ncomplet", "classique_complet"),
    ("Classique\nréduit", "classique_15_rares"),
    ("CLIP\ncomplet", "clip_complet"),
    ("CLIP\nréduit", "clip_15_rares"),
]

x = np.arange(len(configurations))
largeur = 0.36

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

metriques = [
    ("precision@5_macro", "Précision@5 macro"),
    ("precision@5_inclusion", "Précision@5 — classe inclusion"),
]

for axe, (metrique, titre) in zip(axes, metriques):
    valeurs_validation = [
        validation[cle][metrique] * 100
        for _, cle in configurations
    ]

    valeurs_test = [
        test[cle][metrique] * 100
        for _, cle in configurations
    ]

    barres_validation = axe.bar(
        x - largeur / 2,
        valeurs_validation,
        largeur,
        label="Validation",
        color="#4C78A8",
    )

    barres_test = axe.bar(
        x + largeur / 2,
        valeurs_test,
        largeur,
        label="Test",
        color="#F58518",
    )

    axe.set_title(titre)
    axe.set_ylabel("Performance (%)")
    axe.set_xticks(
        x,
        [nom for nom, _ in configurations],
    )
    axe.set_ylim(0, 110)
    axe.grid(axis="y", alpha=0.25)
    axe.legend()

    axe.bar_label(
        barres_validation,
        fmt="%.1f%%",
        padding=2,
        fontsize=8,
    )

    axe.bar_label(
        barres_test,
        fmt="%.1f%%",
        padding=2,
        fontsize=8,
    )

fig.suptitle(
    "Recherche de défauts similaires — comparaison des méthodes",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout()

sortie = RESULTATS / "p2a_precision_at5.png"
fig.savefig(sortie, dpi=300, bbox_inches="tight")
plt.close(fig)

print(f"Graphique sauvegardé : {sortie}")