"""Partie 2B — Système d'inspection des défauts rares."""

import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from p2_defauts_rares import descripteurs
from ultralytics import YOLO

import commun as c
from commun import tp

import p1_localisation as loc
from p1_systeme import SEUILS

from p2_defauts_rares import charger_experiences
from p2b_localisation import DOSSIER_YOLO_RARE


def classifier_clip(rare, images_evaluation=None):

    if images_evaluation is None:
        images_evaluation = rare.images_val
    """Entraîner CLIP + LR pondérée et prédire la validation."""

    modele, pretraitement, _ = tp.charger_clip()

    X_train = tp.encoder_images(
        modele, pretraitement, rare.images_train
    )

    X_val = tp.encoder_images(
    modele, pretraitement, images_evaluation
    )

    classifieur = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.01,
            class_weight="balanced",
            max_iter=2000
        )
    )

    classifieur.fit(X_train, rare.y_train)

    predictions = classifieur.predict(X_val)

    return classifieur, predictions


def evaluer_cout(brutes, predictions, verites, y_reel, seuil):
    """Calculer le coût industriel pour un seuil donné."""

    boites = loc.garder(brutes, seuil)

    _, totaux = loc.compter(boites, verites)

    mauvais_types = sum(
        len(b) > 0 and int(p) != int(y)
        for b, p, y in zip(boites, predictions, y_reel)
    )

    cout = c.cout_inspection(
        totaux["fn"],
        totaux["fp"],
        mauvais_types
    )

    return {
        **totaux,
        "seuil": seuil,
        "mauvais_types": int(mauvais_types),
        "cout": cout
    }

def main():

    _, rare = charger_experiences("inclusion", 15)

    # Classification CLIP
    classifieur, predictions = classifier_clip(rare)

    # Images et annotations YOLO
    chemins = tp.lister_images(DOSSIER_YOLO_RARE, "val")
    verites = [tp.lire_annotations(p) for p in chemins]

    # Aligner les images YOLO et CLIP
    indices = {
        p.stem: i
        for i, p in enumerate(rare.images_val)
    }

    assert len(chemins) == len(indices) == 120
    assert {p.stem for p in chemins} == set(indices)

    ordre = [indices[p.stem] for p in chemins]

    predictions = np.asarray(predictions)[ordre]
    y_reel = np.asarray(rare.y_val)[ordre]

    # Charger notre YOLO réduit
    yolo = YOLO(str(c.POIDS / "p2b_yolo_rare.pt"))

    brutes = loc.predictions_yolo_brutes(yolo, chemins)

    # Tester les différents seuils
    resultats = []

    for seuil in SEUILS:

        res = evaluer_cout(
            brutes, predictions, verites, y_reel, seuil
        )

        resultats.append(res)

        print(
            f"Seuil={seuil:.3f} | "
            f"Rappel={res['rappel']:.2%} | "
            f"Precision={res['precision']:.2%} | "
            f"FN={res['fn']} | "
            f"FP={res['fp']} | "
            f"Cout={res['cout']:.0f} EUR"
        )

    meilleur = min(resultats, key=lambda r: r["cout"])

    print("\n===== MEILLEUR SEUIL =====")

    for cle, valeur in meilleur.items():
        print(cle, ":", valeur)

    # Analyse de sensibilité au coût des défauts manqués
    sensibilite = {}

    for facteur in (0.5, 1.0, 2.0):

        essais = []

        for res in resultats:

            cout = c.cout_inspection(
                res["fn"],
                res["fp"],
                res["mauvais_types"],
                facteur
            )

            essais.append({
                "seuil": res["seuil"],
                "cout": cout
            })

        meilleur_s = min(
            essais, key=lambda r: r["cout"]
        )

        sensibilite[str(facteur)] = meilleur_s

        print(
            f"Facteur={facteur} | "
            f"Seuil={meilleur_s['seuil']} | "
            f"Cout={meilleur_s['cout']} EUR"
        )

    # Référence classique : SVM entraîné sur le jeu réduit
    svm = make_pipeline(
        StandardScaler(),
        SVC(C=10)
    )

    svm.fit(
        descripteurs(rare.images_train),
        rare.y_train
    )

    predictions_svm = svm.predict(
        descripteurs(rare.images_val)
    )[ordre]

    # Localisation classique réglée sur la validation
    choix_ref = c.lire_json(c.POIDS / "p2b_localisation_reference.json")["reference"]

    boites_ref = c.baseline_localisation(
        chemins,
        choix_ref["sigma"],
        choix_ref["k"],
        choix_ref["aire"]
    )

    _, reference = loc.compter(boites_ref, verites)

    mauvais_types = sum(
        len(b) > 0 and int(p) != int(y)
        for b, p, y in zip(
            boites_ref, predictions_svm, y_reel
        )
    )

    reference["mauvais_types"] = int(mauvais_types)

    reference["cout"] = c.cout_inspection(
        reference["fn"],
        reference["fp"],
        mauvais_types
    )

    print("\n===== REFERENCE CLASSIQUE =====")

    for cle, valeur in reference.items():
        print(cle, ":", valeur)

    gain = 100 * (
        reference["cout"] - meilleur["cout"]
    ) / reference["cout"]

    print(f"Reduction du cout : {gain:.2f}%")

    c.sauver_json(
        {
            "meilleur": meilleur,
            "essais": resultats,
            "sensibilite": sensibilite,
            "reference_classique": reference
        },
        c.RESULTATS / "p2b_systeme_validation.json"
    )


if __name__ == "__main__":
    main()