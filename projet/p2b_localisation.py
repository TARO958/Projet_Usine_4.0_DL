"""Partie 2B — Localisation des défauts rares."""

import commun as c
from commun import tp
import argparse
import shutil

from ultralytics import YOLO
from p2_defauts_rares import charger_experiences


DOSSIER_YOLO_RARE = tp.DONNEES / "neu-yolo-rare"


def preparer_jeu_yolo_rare():
    """Construire le jeu YOLO avec 15 images inclusion."""

    complet, rare = charger_experiences("inclusion", 15)

    # Récupérer le découpage commun du projet
    parties = c.decoupage_projet()

    # Identifier les images retirées de l'entraînement
    images_conservees = {
        chemin.stem for chemin in rare.images_train
    }

    parties_rares = {
        nom: partie
        for nom, partie in parties.items()
        if partie != "train" or nom in images_conservees
    }

    # Construire un nouveau dataset YOLO
    if not DOSSIER_YOLO_RARE.exists():
        tp.voc_vers_yolo(
            tp.DONNEES / "NEU",
            DOSSIER_YOLO_RARE,
            tp.NEU_CLASSES,
            parties=parties_rares
        )

    # Vérifier les images réellement présentes
    ensembles = {
        "train": rare.images_train,
        "val": rare.images_val,
        "test": rare.images_test
    }

    for partie, chemins in ensembles.items():

        images = tp.lister_images(
            DOSSIER_YOLO_RARE, partie
        )

        attendus = {p.stem for p in chemins}
        obtenus = {p.stem for p in images}

        assert obtenus == attendus, (
            f"Découpage incorrect : {partie}"
        )

        print(f"{partie}: {len(images)} images")

    print("Protocole YOLO rare vérifié.")

    return DOSSIER_YOLO_RARE / "config.yaml"


def entrainer_yolo_rare(config, epoques=60, device="cpu"):
    """Entraîner YOLOv8n sur le dataset réduit."""

    modele = YOLO(str(tp.MODELES / "yolov8n.pt"))

    # Séparer les essais courts de l'entraînement final
    nom = "neu_rare_final" if epoques == 60 else "neu_rare_essai"

    with tp.Chrono() as chrono:

        modele.train(
            data=str(config),
            epochs=epoques,
            patience=15,
            imgsz=320,
            batch=16,
            workers=0,
            seed=c.GRAINE,
            deterministic=True,
            device=device,
            plots=False,
            amp=False,
            project=str(tp.SORTIES / "yolo"),
            name=nom,
            exist_ok=True,
            verbose=False
        )

    print("Durée :", round(chrono.secondes), "secondes")

    # Sauvegarder uniquement le modèle de l'expérience complète
    if epoques == 60:

        meilleurs = (
            tp.SORTIES / "yolo" / nom
            / "weights" / "best.pt"
        )

        destination = c.POIDS / "p2b_yolo_rare.pt"

        shutil.copy(meilleurs, destination)

        print("Modèle sauvegardé :", destination)

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--entrainer", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    config = preparer_jeu_yolo_rare()

    print("Configuration :", config)

    if args.entrainer:

        entrainer_yolo_rare(
            config,
            epoques=args.epochs,
            device=args.device
        )