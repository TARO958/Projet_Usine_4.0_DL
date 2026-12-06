"""Partie 1 — Inspection des tôles : LOCALISER les défauts (boîtes) sur NEU-DET.

Reprend l'étape 11 du TD 2 et ses pistes, avec deux corrections demandées par le sujet :
- le jeu YOLO est construit avec le découpage commun du projet (decoupage_neu), pas au hasard comme au TD 2 :
  le détecteur et le classifieur sont ainsi testés sur les mêmes images ;
- les réglages sont choisis par le COÛT (1 000 € par défaut manqué, 10 € par fausse alerte), et non au meilleur F1.

Deux méthodes :
- référence sans deep learning : écart au fond local de la tôle (image très floutée), seuil, fermeture
  morphologique ; le flou, le seuil et l'aire minimale sont réglés sur la validation ;
- deep learning : YOLOv8n pré-entraîné sur COCO, fine-tuné plus longtemps qu'au TD 2 (entraînement long,
  à lancer une fois : les poids sont ensuite sauvegardés dans poids/).

Le seuil de confiance de YOLO n'est pas choisi ici mais dans p1_systeme.py, avec le coût complet (il dépend
aussi de la façon dont on nomme le type de défaut). Le test n'est pas utilisé ici.

Sorties :
- poids/p1_yolo_neu.pt          : YOLOv8n fine-tuné ;
- poids/p1_localisation.json    : réglage de la référence, scores de validation, durée d'entraînement.
"""

import argparse
import shutil

import numpy as np

import commun as c
from commun import tp

DOSSIER_YOLO = tp.DONNEES / "neu-yolo-projet"   # dossier neuf, distinct du neu-yolo (découpage au hasard) du TD 2
FICHIER_YOLO = c.POIDS / "p1_yolo_neu.pt"
FICHIER_CHOIX = c.POIDS / "p1_localisation.json"

# Entraînement YOLO : plus long qu'au TD 2 (3 époques). Sur CPU, compter de l'ordre d'une heure : à lancer le soir.
EPOQUES_YOLO = 60
TAILLE_YOLO = 320       # les images font 200 x 200 px
PATIENCE_YOLO = 15      # arrêt anticipé si la validation ne progresse plus pendant 15 époques

GRILLE_REFERENCE = [(s, k, a) for s in (5, 10, 25) for k in (1.0, 1.5, 2.0, 2.5, 3.0) for a in (50, 150, 400)]


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
def preparer_jeu_yolo():
    """Construit le jeu YOLO avec le découpage commun (une fois). Renvoie le fichier de configuration."""
    config = DOSSIER_YOLO / "config.yaml"
    attendu = {"train": 6 * c.N_TRAIN_MAX_PAR_CLASSE, "val": 6 * c.N_VAL_PAR_CLASSE, "test": 6 * c.N_TEST_PAR_CLASSE}
    if config.exists() and all(len(tp.lister_images(DOSSIER_YOLO, p)) == n for p, n in attendu.items()):
        return tp._ecrire_config_yolo(config, DOSSIER_YOLO, tp.NEU_CLASSES)
    if DOSSIER_YOLO.exists():
        shutil.rmtree(DOSSIER_YOLO)  # le sujet conseille un dossier cible vide, pour ne rien mélanger
    config = tp.voc_vers_yolo(tp.DONNEES / "NEU", DOSSIER_YOLO, tp.NEU_CLASSES, parties=c.decoupage_projet())
    for partie, n in attendu.items():
        assert len(tp.lister_images(DOSSIER_YOLO, partie)) == n, f"{partie} : nombre d'images inattendu"
    return config


def images_et_verites(partie):
    """Chemins des images d'une partie, avec pour chacune ses boîtes annotées (n, 4) et ses classes (n,)."""
    chemins = tp.lister_images(DOSSIER_YOLO, partie)
    return chemins, [tp.lire_annotations(p) for p in chemins]


# --------------------------------------------------------------------------
# Évaluation commune aux deux méthodes
# --------------------------------------------------------------------------
def compter(predictions, verites):
    """predictions : par image, une liste de (boîte, score) ; verites : par image, (boîtes, classes).
    Une boîte est correcte si son IoU avec un défaut annoté atteint 0,3, quel que soit le type (la référence ne
    sait pas nommer le type). Renvoie le détail par image et les totaux."""
    par_image = [c.evaluer_detections(p, list(v[0]), seuil_iou=c.SEUIL_IOU) for p, v in zip(predictions, verites)]
    totaux = {k: int(sum(r[k] for r in par_image)) for k in ("tp", "fp", "fn")}
    totaux["precision"] = totaux["tp"] / max(1, totaux["tp"] + totaux["fp"])
    totaux["rappel"] = totaux["tp"] / max(1, totaux["tp"] + totaux["fn"])
    totaux["cout_localisation"] = c.cout_inspection(totaux["fn"], totaux["fp"], 0)
    return par_image, totaux


def predictions_yolo_brutes(modele, chemins):
    """Toutes les boîtes de YOLO avec un score >= 0,01 ; le seuil réel est appliqué ensuite. NMS agnostique :
    sur NEU une image ne contient qu'un type, deux boîtes de types différents sur le même défaut seraient sinon
    comptées comme une fausse alerte."""
    return tp.predictions_yolo(modele, chemins, conf=0.01, taille=TAILLE_YOLO, agnostique=True)


def garder(brutes, seuil):
    """Ne garde que les boîtes dont le score atteint le seuil. Renvoie, par image, une liste de (boîte, score)."""
    return [[(b, s) for b, s in zip(boites, scores) if s >= seuil] for boites, scores, _ in brutes]


# --------------------------------------------------------------------------
# Référence sans deep learning
# --------------------------------------------------------------------------
def regler_reference(chemins_val, verites_val):
    """Choisit (flou, seuil, aire minimale) qui minimise le coût de localisation sur la validation."""
    essais = []
    for sigma, k, aire in GRILLE_REFERENCE:
        _, totaux = compter(c.baseline_localisation(chemins_val, sigma, k, aire), verites_val)
        essais.append({"sigma": sigma, "k": k, "aire": aire, **totaux})
    meilleur = min(essais, key=lambda e: e["cout_localisation"])
    print(f"  référence retenue : flou {meilleur['sigma']}, seuil {meilleur['k']} écarts-types, aire {meilleur['aire']} px"
          f" -> rappel {meilleur['rappel']:.1%}, précision {meilleur['precision']:.1%} (validation)")
    return meilleur, essais


# --------------------------------------------------------------------------
# Deep learning : YOLOv8n
# --------------------------------------------------------------------------
def entrainer_yolo(config):
    """Fine-tuning de YOLOv8n sur NEU (long). Copie les meilleurs poids (choisis sur la validation) dans poids/."""
    modele = tp.charger_yolo("yolov8n.pt")
    with tp.Chrono() as chrono:
        modele.train(data=str(config), epochs=EPOQUES_YOLO, patience=PATIENCE_YOLO, imgsz=TAILLE_YOLO, batch=16,
                     workers=0, seed=c.GRAINE, deterministic=True, plots=False, amp=False,
                     project=str(tp.SORTIES / "yolo"), name="neu_projet", exist_ok=True, verbose=False)
    meilleurs = tp.SORTIES / "yolo" / "neu_projet" / "weights" / "best.pt"
    shutil.copy(meilleurs, FICHIER_YOLO)
    return round(chrono.secondes)


def charger_yolo_projet():
    from ultralytics import YOLO

    return YOLO(str(FICHIER_YOLO))


# --------------------------------------------------------------------------
def main(reentrainer=False):
    c.titre("Partie 1 — localisation des défauts")
    config = preparer_jeu_yolo()
    chemins_val, verites_val = images_et_verites("val")
    print(f"Jeu YOLO prêt ({DOSSIER_YOLO}) : {len(chemins_val)} images de validation")

    print("\nRéférence sans deep learning (réglée sur la validation, par le coût)")
    reglage_ref, essais_ref = regler_reference(chemins_val, verites_val)

    print("\nYOLOv8n")
    ancien = c.lire_json(FICHIER_CHOIX) if FICHIER_CHOIX.exists() else {}
    if reentrainer or not FICHIER_YOLO.exists():
        print(f"  entraînement : jusqu'à {EPOQUES_YOLO} époques, {TAILLE_YOLO} px (long sur CPU)", flush=True)
        duree = entrainer_yolo(config)
    else:
        duree = ancien.get("duree_entrainement_yolo_s")
        print(f"  poids déjà entraînés : {FICHIER_YOLO.name} (option --reentrainer pour refaire)")
    modele = charger_yolo_projet()

    # mAP par type de défaut sur la validation (piste 1 du TD 2 : quels défauts sont les plus durs à localiser ?)
    r = modele.val(data=str(config), split="val", imgsz=TAILLE_YOLO, workers=0, plots=False, verbose=False)
    map50_par_type = {tp.NEU_CLASSES[int(k)]: float(v) for k, v in zip(r.box.ap_class_index, r.box.ap50)}
    print(f"  mAP@0.5 validation : {r.box.map50:.3f} ; par type : "
          + ", ".join(f"{k} {v:.2f}" for k, v in map50_par_type.items()))

    # Rappel / précision de YOLO à quelques seuils, pour information (le seuil est choisi dans p1_systeme.py)
    brutes_val = predictions_yolo_brutes(modele, chemins_val)
    for seuil in (0.05, 0.25, 0.5):
        _, totaux = compter(garder(brutes_val, seuil), verites_val)
        print(f"  seuil {seuil:.2f} : rappel {totaux['rappel']:.1%}, précision {totaux['precision']:.1%} (validation)")

    c.sauver_json({"reference": reglage_ref, "essais_reference": essais_ref,
                   "duree_entrainement_yolo_s": duree, "epoques_max": EPOQUES_YOLO, "taille": TAILLE_YOLO,
                   "map50_val": float(r.box.map50), "map50_val_par_type": map50_par_type}, FICHIER_CHOIX)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reentrainer", action="store_true", help="refaire l'entraînement YOLO même si les poids existent")
    main(parser.parse_args().reentrainer)
