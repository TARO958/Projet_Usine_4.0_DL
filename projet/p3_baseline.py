"""Partie 3 — Détection d'anomalies par ACP."""

import numpy as np

from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from p3_pretraitement import preparer_donnees


COMPOSANTES = [4, 8, 16, 32, 64]


def entrainer_acp(X_train):
    """Apprendre le sous-espace des données normales."""

    modele = PCA(
        n_components=max(COMPOSANTES),
        svd_solver="full"
    )

    modele.fit(X_train)

    return modele


def score_anomalie(modele, X, k):
    """Calculer l'erreur de reconstruction avec k composantes."""

    # Centrage des observations
    X_centre = X - modele.mean_

    # Sélection des k premières composantes
    U = modele.components_[:k]

    # Projection dans le sous-espace réduit
    Z = X_centre @ U.T

    # Reconstruction dans l'espace initial
    X_reconstruit = Z @ U + modele.mean_

    # Erreur quadratique moyenne par fenêtre
    scores = np.mean(
        (X - X_reconstruit) ** 2,
        axis=1
    )

    return scores


def main():

    X_train, validation, scaler = preparer_donnees()

    print("\n===== ENTRAINEMENT ACP =====")

    modele = entrainer_acp(X_train)

    y_val = np.concatenate([
        exp["y"] for exp in validation
    ])

    print("\n===== RESULTATS VALIDATION =====")

    for k in COMPOSANTES:

        scores = np.concatenate([
            score_anomalie(modele, exp["X"], k)
            for exp in validation
        ])

        variance = (
            modele.explained_variance_ratio_[:k].sum()
        )

        ap = average_precision_score(y_val, scores)

        print(
            f"k={k:3d} | "
            f"Variance expliquee={variance:.2%} | "
            f"Average Precision={ap:.2%}"
        )

        print(
            "  Score moyen normal :",
            round(scores[y_val == 0].mean(), 4)
        )

        print(
            "  Score moyen anormal :",
            round(scores[y_val == 1].mean(), 4)
        )


if __name__ == "__main__":
    main()