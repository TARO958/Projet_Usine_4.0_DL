"""Partie 2B — Classification des défauts rares."""

import numpy as np
import argparse
from commun import tp
from p2_defauts_rares import charger_experiences
from p1_classification import embeddings_efficientnet
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
)

def evaluer_modele(
    modele, X_val, y_val, indice_rare
):
    """Évaluer les performances sur la validation."""

    predictions = modele.predict(X_val)

    resultats = {
        "accuracy": accuracy_score(y_val, predictions),

        "f1_macro": f1_score(
            y_val, predictions, average="macro"
        ),

        "rappel_rare": recall_score(
            y_val,
            predictions,
            labels=[indice_rare],
            average="macro",
            zero_division=0
        ),

        "precision_rare": precision_score(
            y_val,
            predictions,
            labels=[indice_rare],
            average="macro",
            zero_division=0
        ),
    }

    return resultats
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--extracteur",
        choices=["efficientnet", "clip"],
        default="efficientnet"
    )

    args = parser.parse_args()

    complet, rare = charger_experiences("inclusion", 15)

    indice_rare = complet.noms_classes.index("inclusion")

    # Extraire les embeddings une seule fois
    print(f"Extracteur utilisé : {args.extracteur}")

    if args.extracteur == "efficientnet":

        X_complet = embeddings_efficientnet(
            complet.images_train
        )

        X_val = embeddings_efficientnet(
            complet.images_val
        )

    else:

        # Charger le modèle CLIP préentraîné
        modele_clip, pretraitement, _ = tp.charger_clip()

        # Extraire les embeddings d'entraînement
        print("Extraction CLIP - entraînement...")

        X_complet = tp.encoder_images(
            modele_clip,
            pretraitement,
            complet.images_train
        )

        # Extraire les embeddings de validation
        print("Extraction CLIP - validation...")

        X_val = tp.encoder_images(
            modele_clip,
            pretraitement,
            complet.images_val
        )

    print("X_complet :", X_complet.shape)
    print("X_val :", X_val.shape)

    y_complet = np.asarray(complet.y_train)
    y_val = np.asarray(complet.y_val)

    # Retrouver les images du dataset réduit
    indices_images = {
        chemin: i
        for i, chemin in enumerate(complet.images_train)
    }

    indices_rares = [
        indices_images[chemin]
        for chemin in rare.images_train
    ]

    X_rare = X_complet[indices_rares]
    y_rare = np.asarray(rare.y_train)

    # Définir les expériences
    experiences = [
        ("Complet", X_complet, y_complet, None),
        ("Rare", X_rare, y_rare, None),
        ("Rare pondere", X_rare, y_rare, "balanced"),
    ]

    valeurs_c = [0.01, 0.1, 1, 10, 100]

    for nom, X_train, y_train, ponderation in experiences:

        print(f"\n===== {nom} =====")

        essais = []

        for C in valeurs_c:

            modele = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=C,
                    class_weight=ponderation,
                    max_iter=2000
                )
            )

            modele.fit(X_train, y_train)

            resultats = evaluer_modele(
                modele,
                X_val,
                y_val,
                indice_rare
            )

            resultats["C"] = C
            essais.append(resultats)

            print(
                f"C={C:6.2f} | "
                f"Accuracy={resultats['accuracy']:.2%} | "
                f"F1={resultats['f1_macro']:.2%} | "
                f"Rappel rare={resultats['rappel_rare']:.2%}"
            )

        # Sélection selon le F1 macro sur la validation
        meilleur = max(
            essais,
            key=lambda r: r["f1_macro"]
        )

        print("\nMeilleur résultat :")

        for metrique, valeur in meilleur.items():

            if metrique == "C":
                print(f"C : {valeur}")

            else:
                print(f"{metrique:20s} : {valeur:.2%}")



if __name__ == "__main__":
    main()