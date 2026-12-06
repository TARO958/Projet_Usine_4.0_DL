"""Éléments communs à tout le projet Usine 4.0.

- les chemins (données, poids, résultats) ;
- les hypothèses de coût (voir projet/HYPOTHESES.md) ;
- les fonctions écrites pendant les TD 1 et 2, recopiées ici parce que les notebooks ne s'importent pas
  (le sujet le demande : « les fonctions écrites pendant les TD ne s'importent pas, il faut les recopier »).

Les fonctions fournies par l'enseignant restent dans outils/tp_utils.py, importé sous le nom `tp`.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
PROJET = Path(__file__).resolve().parent          # le dossier projet/
RACINE = PROJET.parent                             # la racine du dépôt
sys.path.insert(0, str(RACINE / "outils"))
import tp_utils as tp  # noqa: E402  (l'import doit suivre l'ajout du chemin)

POIDS = PROJET / "poids"          # modèles retenus, versionnés (le pipeline se relance sans réentraîner)
RESULTATS = PROJET / "resultats"  # tableaux et figures, versionnés
POIDS.mkdir(exist_ok=True)
RESULTATS.mkdir(exist_ok=True)

GRAINE = 0

# --------------------------------------------------------------------------
# Découpage NEU-DET : un seul pour tout le projet (même test pour le classifieur et le détecteur)
# --------------------------------------------------------------------------
N_TEST_PAR_CLASSE = 100
N_VAL_PAR_CLASSE = 20
N_TRAIN_MAX_PAR_CLASSE = 180  # tout ce qui reste après le test et la validation (300 - 100 - 20)


def charger_neu_projet(n_train_par_classe=N_TRAIN_MAX_PAR_CLASSE):
    """(images_train, y_train, images_val, y_val, images_test, y_test, noms) avec le découpage commun."""
    return tp.charger_neu(n_train_par_classe=n_train_par_classe, n_val_par_classe=N_VAL_PAR_CLASSE,
                          n_test_par_classe=N_TEST_PAR_CLASSE, graine=GRAINE)


def decoupage_projet():
    """{nom d'image : "train" / "val" / "test"}, identique à charger_neu_projet (mêmes paramètres)."""
    return tp.decoupage_neu(n_test_par_classe=N_TEST_PAR_CLASSE, n_val_par_classe=N_VAL_PAR_CLASSE, graine=GRAINE)


# --------------------------------------------------------------------------
# Hypothèses de coût (projet/HYPOTHESES.md). Les seuils en découlent : on les choisit sur la validation
# en minimisant le coût total, jamais sur le test.
# --------------------------------------------------------------------------
COUT_DEFAUT_MANQUE = 1000.0   # un défaut de tôle non détecté part chez le client
COUT_FAUSSE_ALERTE = 10.0     # un opérateur revérifie une zone saine
COUT_MAUVAIS_TYPE = 50.0      # défaut bien vu, mais mal nommé (mauvais traitement, corrigé en aval)
SEUIL_IOU = 0.3               # une boîte est correcte si IoU >= 0,3 avec un défaut annoté (critère du TD 2)


def cout_inspection(n_manques, n_fausses_alertes, n_mauvais_type, facteur_fn=1.0):
    """Coût total, en euros. facteur_fn sert à l'analyse de sensibilité (rapport FN/FP divisé ou multiplié)."""
    return (facteur_fn * COUT_DEFAUT_MANQUE * n_manques + COUT_FAUSSE_ALERTE * n_fausses_alertes
            + COUT_MAUVAIS_TYPE * n_mauvais_type)


# --------------------------------------------------------------------------
# TD 1 : vision et transfer learning
# --------------------------------------------------------------------------
def retirer_tete(modele):
    """Remplace la couche de classification par nn.Identity() et renvoie le modèle (TD 1, TODO 1)."""
    if hasattr(modele, "fc"):
        modele.fc = nn.Identity()
    elif hasattr(modele, "classifier"):
        modele.classifier = nn.Identity()
    else:
        modele.head = nn.Identity()
    return modele


def descripteurs_classiques(image):
    """image : PIL.Image -> vecteur numpy de longueur 1812 (HOG + histogrammes de couleur) (TD 1, TODO 2)."""
    from skimage.feature import hog

    image = image.convert("RGB").resize((128, 128))
    gris = np.asarray(image.convert("L"), dtype=np.float64) / 255
    descripteur_hog = hog(gris, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    rgb = np.asarray(image)
    histogramme = []
    for c in range(3):
        h, _ = np.histogram(rgb[:, :, c], bins=16, range=(0, 256))
        histogramme.append(h / h.sum())

    return np.concatenate([descripteur_hog] + histogramme)


def descripteurs_texture(image):
    """Version adaptée à NEU (piste 1 de l'étape 11 du TD 1) : les images sont en niveaux de gris, les trois
    histogrammes de couleur sont donc identiques. On les remplace par un histogramme d'intensité et par un
    descripteur de texture LBP (motifs binaires locaux, à deux échelles), plus parlant pour des défauts de surface.
    """
    from skimage.feature import hog, local_binary_pattern

    gris = np.asarray(image.convert("L").resize((128, 128)), dtype=np.float64) / 255
    descripteur_hog = hog(gris, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    intensite, _ = np.histogram(gris, bins=16, range=(0, 1))
    morceaux = [descripteur_hog, intensite / intensite.sum()]
    gris_8bits = (gris * 255).astype(np.uint8)
    for rayon in (1, 3):
        n_points = 8 * rayon
        lbp = local_binary_pattern(gris_8bits, n_points, rayon, method="uniform")  # valeurs 0 .. n_points + 1
        h, _ = np.histogram(lbp, bins=n_points + 2, range=(0, n_points + 2))
        morceaux.append(h / h.sum())
    return np.concatenate(morceaux)


def geler_backbone(modele, n_etages_degeles):
    """Gèle tout sauf les n derniers étages de modele.features et modele.classifier. Renvoie le modèle (TD 1, TODO 3)."""
    for p in modele.parameters():
        p.requires_grad = False
    if n_etages_degeles > 0:
        for p in modele.features[-n_etages_degeles:].parameters():
            p.requires_grad = True
    for p in modele.classifier.parameters():
        p.requires_grad = True
    return modele


def creer_optimiseur(modele, lr_tete, lr_backbone):
    """AdamW avec un learning rate pour la tête et un autre pour le backbone dégelé (TD 1, TODO 4)."""
    params_tete = []
    params_backbone = []
    id_tete = set()

    for p in modele.classifier.parameters():
        params_tete.append(p)
        id_tete.add(id(p))

    for p in modele.parameters():
        if p.requires_grad and id(p) not in id_tete:
            params_backbone.append(p)

    groupes = [{"params": params_tete, "lr": lr_tete}]
    if params_backbone:
        groupes.append({"params": params_backbone, "lr": lr_backbone})
    return torch.optim.AdamW(groupes, weight_decay=1e-4)


def entrainer_une_epoque(modele, chargeur, optimiseur, critere, appareil):
    """Un passage complet sur le chargeur. Renvoie la perte moyenne (TD 1, TODO 5)."""
    modele.train()
    somme_perte = 0.0
    n_exemples = 0
    for x, y in chargeur:
        x, y = x.to(appareil), y.to(appareil)
        optimiseur.zero_grad()
        perte = critere(modele(x), y)
        perte.backward()
        optimiseur.step()
        somme_perte += perte.item() * len(y)
        n_exemples += len(y)
    return somme_perte / n_exemples


def construire_efficientnet(n_classes):
    """EfficientNet-B0 pré-entraîné sur ImageNet, avec une nouvelle tête à n_classes sorties (comme au TD 1)."""
    modele = tp.charger_modele("efficientnet_b0")
    modele.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, n_classes))
    return modele


# --------------------------------------------------------------------------
# TD 2 : détection
# --------------------------------------------------------------------------
def iou(boite_a, boite_b):
    """IoU entre deux boîtes [x1, y1, x2, y2]. Renvoie un float dans [0, 1] (TD 2, TODO 1)."""
    x1 = max(boite_a[0], boite_b[0])
    y1 = max(boite_a[1], boite_b[1])
    x2 = min(boite_a[2], boite_b[2])
    y2 = min(boite_a[3], boite_b[3])

    largeur = max(0, x2 - x1)
    hauteur = max(0, y2 - y1)
    intersection = largeur * hauteur
    aire_a = (boite_a[2] - boite_a[0]) * (boite_a[3] - boite_a[1])
    aire_b = (boite_b[2] - boite_b[0]) * (boite_b[3] - boite_b[1])
    union = aire_a + aire_b - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


def boites_depuis_masque(masque, aire_min):
    """Une boîte [x1, y1, x2, y2] par composante connexe d'au moins aire_min pixels (TD 2, TODO 3)."""
    import cv2

    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8))
    boites = []
    for i in range(1, n):  # la composante 0 est le fond
        x, y, largeur, hauteur, aire = stats[i]
        if aire >= aire_min:
            boites.append([int(x), int(y), int(x + largeur), int(y + hauteur)])
    return boites


def evaluer_detections(predictions, verites, seuil_iou=0.5):
    """predictions : liste de (boite, score) ; verites : liste de boîtes. Renvoie tp, fp, fn, precision, rappel
    (TD 2, TODO 4). Chaque vérité ne peut être associée qu'à une seule prédiction."""
    triees = sorted(predictions, key=lambda p: p[1], reverse=True)
    associee = [False] * len(verites)
    vp = 0
    fp = 0
    for boite, _score in triees:
        meilleur_iou = 0.0
        meilleure_verite = -1
        for j in range(len(verites)):
            if not associee[j]:
                valeur = iou(boite, verites[j])
                if valeur > meilleur_iou:
                    meilleur_iou = valeur
                    meilleure_verite = j
        if meilleure_verite >= 0 and meilleur_iou >= seuil_iou:
            vp += 1
            associee[meilleure_verite] = True
        else:
            fp += 1
    fn = len(verites) - vp
    precision = vp / (vp + fp) if vp + fp > 0 else 0.0
    rappel = vp / (vp + fn) if vp + fn > 0 else 0.0
    return {"tp": vp, "fp": fp, "fn": fn, "precision": precision, "rappel": rappel}


def baseline_localisation(chemins, sigma=25, k=2.0, aire=150):
    """Baseline classique du TD 2 (étape 11) : écart au fond local (image très floutée), seuil à moyenne + k
    écarts-types, fermeture morphologique (relie les morceaux proches), puis une boîte par composante.
    Renvoie, pour chaque image, une liste de (boîte, score) ; le score vaut 1 (la méthode n'en produit pas)."""
    import cv2

    sorties = []
    for chemin in chemins:
        gris = cv2.cvtColor(tp.lire_image_rgb(chemin), cv2.COLOR_RGB2GRAY).astype(np.float32)
        ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
        masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
        masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        sorties.append([(b, 1.0) for b in boites_depuis_masque(masque, aire)])
    return sorties


# --------------------------------------------------------------------------
# Petits utilitaires
# --------------------------------------------------------------------------
def sauver_json(objet, chemin):
    Path(chemin).write_text(json.dumps(objet, indent=2, ensure_ascii=False))


def lire_json(chemin):
    return json.loads(Path(chemin).read_text())


def titre(texte):
    print(f"\n{'=' * 70}\n{texte}\n{'=' * 70}", flush=True)
