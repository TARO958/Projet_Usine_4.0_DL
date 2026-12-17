"""Partie 2B — Evaluation finale sur le test."""

import numpy as np
import joblib
import argparse
from sklearn.metrics import accuracy_score, f1_score, recall_score

from p2b_systeme import (
    classifier_clip,
    evaluer_cout,
    charger_experiences,
    descripteurs,
    DOSSIER_YOLO_RARE,
    make_pipeline,
    StandardScaler,
    SVC,
    YOLO,
    c,
    tp,
    loc
)


def main(reentrainer=False):

    _, rare = charger_experiences("inclusion", 15)

    # Chemins des classifieurs sauvegardés
    chemin_clip = c.POIDS / "p2b_classifieur_clip.joblib"
    chemin_svm = c.POIDS / "p2b_svm.joblib"

    if reentrainer:

        print("Entrainement du classifieur CLIP...")

        classifieur, pred_clip = classifier_clip(
            rare, rare.images_test
        )

        print("Entrainement du SVM...")

        svm = make_pipeline(
            StandardScaler(),
            SVC(C=10)
        )

        svm.fit(
            descripteurs(rare.images_train),
            rare.y_train
        )

    else:

        # Charger les classifieurs déjà entraînés
        print("Chargement des classifieurs sauvegardes...")

        classifieur = joblib.load(chemin_clip)
        svm = joblib.load(chemin_svm)

        # Extraire uniquement les embeddings des images de test
        modele, pretraitement, _ = tp.charger_clip()

        embeddings_test = tp.encoder_images(
            modele,
            pretraitement,
            rare.images_test
        )

        # Prédiction sans réentraînement
        pred_clip = classifieur.predict(embeddings_test)

    # Prédiction avec la méthode classique
    pred_svm = svm.predict(
        descripteurs(rare.images_test)
    )

    
    # Aligner les images et les annotations
    chemins = tp.lister_images(
        DOSSIER_YOLO_RARE, "test"
    )

    verites = [
        tp.lire_annotations(p) for p in chemins
    ]

    indices = {
        p.stem: i
        for i, p in enumerate(rare.images_test)
    }

    assert len(chemins) == len(indices) == 600
    assert {p.stem for p in chemins} == set(indices)

    ordre = [indices[p.stem] for p in chemins]

    y_reel = np.asarray(rare.y_test)[ordre]
    pred_clip = np.asarray(pred_clip)[ordre]
    pred_svm = np.asarray(pred_svm)[ordre]

    # Evaluation YOLO + CLIP
    yolo = YOLO(
        str(c.POIDS / "p2b_yolo_rare.pt")
    )

    brutes = loc.predictions_yolo_brutes(
        yolo, chemins
    )

    # Seuil choisi sur la validation par p2b_systeme.py
    seuil = c.lire_json(c.RESULTATS / "p2b_systeme_validation.json")["meilleur"]["seuil"]
    deep = evaluer_cout(
        brutes, pred_clip, verites, y_reel, seuil
    )

    # Evaluation du système classique
    choix = c.lire_json(
        c.POIDS / "p2b_localisation_reference.json"
    )["reference"]

    boites_ref = c.baseline_localisation(
        chemins,
        choix["sigma"],
        choix["k"],
        choix["aire"]
    )

    _, reference = loc.compter(
        boites_ref, verites
    )

    erreurs = sum(
        len(b) > 0 and int(p) != int(y)
        for b, p, y in zip(
            boites_ref, pred_svm, y_reel
        )
    )

    reference["mauvais_types"] = int(erreurs)

    reference["cout"] = c.cout_inspection(
        reference["fn"],
        reference["fp"],
        erreurs
    )

    # Performances de classification
    indice_rare = rare.noms_classes.index("inclusion")

    for res, pred in [
        (reference, pred_svm),
        (deep, pred_clip)
    ]:

        res["accuracy"] = float(
            accuracy_score(y_reel, pred)
        )

        res["f1_macro"] = float(
            f1_score(y_reel, pred, average="macro")
        )

        res["rappel_rare"] = float(
            recall_score(
                y_reel,
                pred,
                labels=[indice_rare],
                average="macro",
                zero_division=0
            )
        )

        res["cout_par_image"] = res["cout"] / len(chemins)

    resultats = {
        "reference": reference,
        "deep": deep
    }

    for nom, res in resultats.items():

        print(f"\n===== {nom.upper()} =====")

        for cle, valeur in res.items():
            print(cle, ":", valeur)

    c.sauver_json(
        resultats,
        c.RESULTATS / "p2b_resultats_test.json"
    )

        # Sauvegarder uniquement après un réentraînement
    if reentrainer:

        joblib.dump(classifieur, chemin_clip)
        joblib.dump(svm, chemin_svm)

        print("Classifieurs sauvegardes.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluation des defauts rares"
    )

    parser.add_argument(
        "--reentrainer",
        action="store_true",
        help="Reentrainer les classifieurs"
    )

    args = parser.parse_args()

    main(args.reentrainer)