"""Partie 1 — Inspection des tôles : reconnaître le TYPE de défaut (6 classes NEU-DET).

Reprend l'étape 11 du TD 1 et ses pistes :
- référence sans deep learning : descripteurs classiques + SVM, réglés sur la validation (C, et deux jeux de
  descripteurs : celui du TD 1, puis HOG + LBP, plus adapté à des images en niveaux de gris) ;
- deep learning : EfficientNet-B0 pré-entraîné (1) en extracteur de caractéristiques + régression logistique,
  (2) fine-tuné en dégelant 0, 1 ou 2 étages ;
- courbe « nombre d'images par type » (10, 30, 100, 180) pour la référence et pour l'extraction de caractéristiques.

Tous les choix se font sur la VALIDATION (20 images par type). Le test n'est pas utilisé ici : il est mesuré une
seule fois, dans p1_systeme.py. Le coût d'une erreur de type étant le même pour tous les types (50 €), minimiser le
coût revient à maximiser l'accuracy : c'est donc le critère de choix.

Sorties :
- poids/p1_classifieur_ft.pt       : poids du meilleur fine-tuning (relance sans réentraîner) ;
- poids/p1_classification.json     : réglages retenus et scores de validation ;
- resultats/p1_courbe_nb_images.png
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from torch import nn  # noqa: E402

import commun as c  # noqa: E402
from commun import tp  # noqa: E402

FICHIER_CHOIX = c.POIDS / "p1_classification.json"
FICHIER_FT = c.POIDS / "p1_classifieur_ft.pt"

# Réglages du fine-tuning (ceux du TD 1) ; seuls les étages dégelés et l'époque sont choisis sur la validation.
TAILLE_FT = 160
EPOQUES_FT = 8
LR_TETE, LR_BACKBONE = 1e-3, 1e-4
ETAGES_A_ESSAYER = (0, 1, 2)
VALEURS_C = (0.1, 1, 10, 100)


# --------------------------------------------------------------------------
# Caractéristiques
# --------------------------------------------------------------------------
def caracteristiques(chemins, fonction):
    """Applique un descripteur classique à chaque image (PIL)."""
    return np.stack([fonction(tp.Image.open(p)) for p in chemins])


def embeddings_efficientnet(chemins):
    """Sortie de l'avant-dernière couche d'EfficientNet-B0 (ImageNet), sans entraînement."""
    modele = c.retirer_tete(tp.charger_modele("efficientnet_b0"))
    ds = tp.DatasetImages(chemins, [0] * len(chemins), tp.transformation(224))
    return tp.extraire_embeddings(modele, ds)


def rappels_par_classe(y_vrai, y_pred, n_classes):
    y_vrai, y_pred = np.asarray(y_vrai), np.asarray(y_pred)
    return [float(np.mean(y_pred[y_vrai == k] == k)) for k in range(n_classes)]


# --------------------------------------------------------------------------
# Référence sans deep learning
# --------------------------------------------------------------------------
def regler_baseline(im_tr, y_tr, im_va, y_va):
    """Choisit le descripteur et C sur la validation. Renvoie (réglage retenu, tableau de tous les essais)."""
    essais = []
    for nom, fonction in (("hog_couleur_td1", c.descripteurs_classiques), ("hog_lbp", c.descripteurs_texture)):
        f_tr, f_va = caracteristiques(im_tr, fonction), caracteristiques(im_va, fonction)
        for valeur_c in VALEURS_C:
            modele = make_pipeline(StandardScaler(), SVC(C=valeur_c)).fit(f_tr, y_tr)
            acc = float(np.mean(modele.predict(f_va) == np.asarray(y_va)))
            essais.append({"descripteur": nom, "C": valeur_c, "accuracy_val": acc})
            print(f"  SVM {nom:16s} C={valeur_c:<5} accuracy val = {acc:.1%}")
    meilleur = max(essais, key=lambda e: e["accuracy_val"])  # en cas d'égalité, le premier (le plus simple)
    return meilleur, essais


def baseline_entrainee(reglage, im_tr, y_tr):
    """SVM de référence entraîné avec le réglage retenu. Renvoie une fonction chemins -> (classes, probas)."""
    fonction = c.descripteurs_classiques if reglage["descripteur"] == "hog_couleur_td1" else c.descripteurs_texture
    modele = make_pipeline(StandardScaler(), SVC(C=reglage["C"]))
    modele.fit(caracteristiques(im_tr, fonction), y_tr)

    def predire(chemins):
        return modele.predict(caracteristiques(chemins, fonction)),None

    return predire


# --------------------------------------------------------------------------
# Deep learning
# --------------------------------------------------------------------------
def regler_extraction(e_tr, y_tr, e_va, y_va):
    essais = []
    for valeur_c in VALEURS_C:
        modele = make_pipeline(StandardScaler(), LogisticRegression(C=valeur_c, max_iter=3000)).fit(e_tr, y_tr)
        acc = float(np.mean(modele.predict(e_va) == np.asarray(y_va)))
        essais.append({"C": valeur_c, "accuracy_val": acc})
        print(f"  EfficientNet (extraction) + régression logistique C={valeur_c:<5} accuracy val = {acc:.1%}")
    return max(essais, key=lambda e: e["accuracy_val"]), essais


def fine_tuner(n_etages, im_tr, y_tr, im_va, y_va, n_classes):
    """Fine-tuning d'EfficientNet-B0 (boucle du TD 1). Garde l'époque la meilleure sur la validation."""
    tp.fixer_graine(c.GRAINE)
    dev = tp.appareil()
    ds_tr = tp.DatasetImages(im_tr, y_tr, tp.transformation(TAILLE_FT, augmentation=True), pre_redim=184)
    ds_va = tp.DatasetImages(im_va, y_va, tp.transformation(TAILLE_FT), pre_redim=184)
    chargeur = torch.utils.data.DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    modele = c.geler_backbone(c.construire_efficientnet(n_classes), n_etages).to(dev)
    optimiseur = c.creer_optimiseur(modele, LR_TETE, LR_BACKBONE)
    critere = nn.CrossEntropyLoss(label_smoothing=0.1)
    historique, meilleur = [], {"accuracy_val": -1.0}
    with tp.Chrono() as chrono:
        for epoque in range(EPOQUES_FT):
            perte = c.entrainer_une_epoque(modele, chargeur, optimiseur, critere, dev)
            pred, _ = tp.predire(modele, ds_va)
            acc = float(np.mean(pred == np.asarray(y_va)))
            historique.append({"epoque": epoque + 1, "perte": perte, "accuracy_val": acc})
            print(f"  fine-tuning {n_etages} étage(s) dégelé(s), époque {epoque + 1}/{EPOQUES_FT} : "
                  f"perte {perte:.3f}, accuracy val {acc:.1%}", flush=True)
            if acc > meilleur["accuracy_val"]:
                meilleur = {"accuracy_val": acc, "epoque": epoque + 1,
                            "etat": {k: v.detach().cpu().clone() for k, v in modele.state_dict().items()}}
    meilleur["duree_s"] = round(chrono.secondes)
    meilleur["historique"] = historique
    return meilleur


def charger_classifieur_ft(n_classes):
    sauvegarde = torch.load(FICHIER_FT, map_location="cpu")
    modele = c.construire_efficientnet(n_classes)
    modele.load_state_dict(sauvegarde["etat"])
    return modele.eval()


def classifieur_deep(choix, im_tr, y_tr, n_classes):
    """Le classifieur deep learning retenu. Renvoie une fonction chemins -> (classes, probas)."""
    if choix["methode"] == "fine_tuning":
        modele = charger_classifieur_ft(n_classes)

        def predire(chemins):
            ds = tp.DatasetImages(chemins, [0] * len(chemins), tp.transformation(TAILLE_FT), pre_redim=184)
            return tp.predire(modele, ds)

        return predire
    # extraction de caractéristiques + régression logistique : rapide, on la réentraîne
    modele = make_pipeline(StandardScaler(), LogisticRegression(C=choix["C"], max_iter=3000))
    modele.fit(embeddings_efficientnet(im_tr), y_tr)

    def predire(chemins):
        probas = modele.predict_proba(embeddings_efficientnet(chemins))
        return probas.argmax(1), probas

    return predire


def classifieurs_retenus():
    """Pour p1_systeme.py : {"reference": fonction, "deep": fonction}, chaque fonction chemins -> (classes, probas)."""
    choix = c.lire_json(FICHIER_CHOIX)
    im_tr, y_tr, _, _, _, _, noms = c.charger_neu_projet()
    return {"reference": baseline_entrainee(choix["reference"], im_tr, y_tr),
            "deep": classifieur_deep(choix["deep"], im_tr, y_tr, len(noms))}


# --------------------------------------------------------------------------
# Courbe : accuracy de validation selon le nombre d'images d'entraînement par type
# --------------------------------------------------------------------------
def courbe_nb_images(reglage_ref, reglage_extr, chemin_figure):
    tailles = (10, 30, 100, c.N_TRAIN_MAX_PAR_CLASSE)
    im_tout, _, im_va, y_va, _, _, _ = c.charger_neu_projet()
    fonction = c.descripteurs_classiques if reglage_ref["descripteur"] == "hog_couleur_td1" else c.descripteurs_texture
    index = {p: i for i, p in enumerate(im_tout)}
    f_tout, f_va = caracteristiques(im_tout, fonction), caracteristiques(im_va, fonction)
    e_tout, e_va = embeddings_efficientnet(im_tout), embeddings_efficientnet(im_va)
    lignes = []
    for n in tailles:
        im_n, y_n = c.charger_neu_projet(n)[:2]  # l'entraînement à 10 images est inclus dans celui à 30, etc.
        idx = [index[p] for p in im_n]
        ref = make_pipeline(StandardScaler(), SVC(C=reglage_ref["C"])).fit(f_tout[idx], y_n)
        extr = make_pipeline(StandardScaler(), LogisticRegression(C=reglage_extr["C"], max_iter=3000)).fit(e_tout[idx], y_n)
        lignes.append({"images_par_type": n,
                       "reference": float(np.mean(ref.predict(f_va) == np.asarray(y_va))),
                       "efficientnet_extraction": float(np.mean(extr.predict(e_va) == np.asarray(y_va)))})
        print(f"  {n:>3} images par type : référence {lignes[-1]['reference']:.1%}, "
              f"EfficientNet {lignes[-1]['efficientnet_extraction']:.1%}")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(tailles, [l["reference"] for l in lignes], "o-", label="Référence (SVM)")
    ax.plot(tailles, [l["efficientnet_extraction"] for l in lignes], "o-", label="EfficientNet-B0 + rég. logistique")
    ax.set_xscale("log")
    ax.set_xticks(tailles, [str(t) for t in tailles])
    ax.set_xlabel("images d'entraînement par type")
    ax.set_ylabel("accuracy de validation")
    ax.set_title("Type de défaut : effet du nombre d'images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin_figure, dpi=120)
    plt.close(fig)
    return lignes


# --------------------------------------------------------------------------
def main(reentrainer=False):
    c.titre("Partie 1 — classification du type de défaut")
    im_tr, y_tr, im_va, y_va, _im_te, _y_te, noms = c.charger_neu_projet()  # le test n'est pas utilisé ici
    print(f"{len(im_tr)} images d'entraînement, {len(im_va)} de validation ({len(noms)} types)")

    print("\nRéférence sans deep learning (réglée sur la validation)")
    reglage_ref, essais_ref = regler_baseline(im_tr, y_tr, im_va, y_va)

    print("\nEfficientNet-B0 en extraction de caractéristiques")
    reglage_extr, essais_extr = regler_extraction(embeddings_efficientnet(im_tr), y_tr,
                                                  embeddings_efficientnet(im_va), y_va)

    print("\nEfficientNet-B0 fine-tuné")
    if reentrainer or not FICHIER_FT.exists() or not FICHIER_CHOIX.exists():
        resultats_ft = {n: fine_tuner(n, im_tr, y_tr, im_va, y_va, len(noms)) for n in ETAGES_A_ESSAYER}
        meilleur_n = max(resultats_ft, key=lambda n: resultats_ft[n]["accuracy_val"])
        torch.save({"etat": resultats_ft[meilleur_n]["etat"], "n_classes": len(noms)}, FICHIER_FT)
        essais_ft = [{"etages_degeles": n, "accuracy_val": r["accuracy_val"], "epoque": r["epoque"],
                      "duree_s": r["duree_s"], "historique": r["historique"]} for n, r in resultats_ft.items()]
    else:
        essais_ft = c.lire_json(FICHIER_CHOIX)["essais_fine_tuning"]
        print(f"  poids déjà entraînés : {FICHIER_FT.name} (option --reentrainer pour refaire)")
    meilleur_ft = max(essais_ft, key=lambda e: e["accuracy_val"])

    # Choix du classifieur deep learning sur la validation (à égalité, l'extraction, plus simple et plus rapide)
    if meilleur_ft["accuracy_val"] > reglage_extr["accuracy_val"]:
        choix_deep = {"methode": "fine_tuning", **{k: meilleur_ft[k] for k in ("etages_degeles", "epoque", "accuracy_val")}}
    else:
        choix_deep = {"methode": "extraction", **reglage_extr}

    # Rappel par type sur la validation, pour voir si un type est mal reconnu
    rappels = {}
    for nom_modele, predire in (("reference", baseline_entrainee(reglage_ref, im_tr, y_tr)),
                                ("deep", classifieur_deep(choix_deep, im_tr, y_tr, len(noms)))):
        pred, _ = predire(im_va)
        rappels[nom_modele] = dict(zip(noms, rappels_par_classe(y_va, pred, len(noms))))

    print("\nCourbe selon le nombre d'images")
    courbe = courbe_nb_images(reglage_ref, reglage_extr, c.RESULTATS / "p1_courbe_nb_images.png")

    c.sauver_json({"reference": reglage_ref, "deep": choix_deep, "rappels_val_par_type": rappels,
                   "essais_reference": essais_ref, "essais_extraction": essais_extr,
                   "essais_fine_tuning": essais_ft, "courbe_nb_images_val": courbe}, FICHIER_CHOIX)
    print(f"\nRetenu : référence {reglage_ref['descripteur']} C={reglage_ref['C']} "
          f"({reglage_ref['accuracy_val']:.1%} en validation) ; deep learning {choix_deep['methode']} "
          f"({choix_deep['accuracy_val']:.1%} en validation)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reentrainer", action="store_true", help="refaire le fine-tuning même si les poids existent")
    main(parser.parse_args().reentrainer)
