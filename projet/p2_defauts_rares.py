"""Partie 2 — défauts rares sur NEU-DET."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commun as c
from commun import tp


@dataclass
class JeuNEU:
    images_train: list[Path]
    y_train: list[int]
    images_val: list[Path]
    y_val: list[int]
    images_test: list[Path]
    y_test: list[int]
    noms_classes: list[str]


def _convertir_jeu(donnees) -> JeuNEU:
    images_train, y_train, images_val, y_val, images_test, y_test, noms = donnees
    return JeuNEU(
        list(images_train),
        list(np.asarray(y_train, dtype=int)),
        list(images_val),
        list(np.asarray(y_val, dtype=int)),
        list(images_test),
        list(np.asarray(y_test, dtype=int)),
        list(noms),
    )


def reduire_classe(jeu: JeuNEU, classe_rare: str, n_images: int = 15) -> JeuNEU:
    indice = jeu.noms_classes.index(classe_rare)
    y_train = np.asarray(jeu.y_train)
    indices_rares = np.flatnonzero(y_train == indice)
    if len(indices_rares) < n_images:
        raise ValueError(f"Pas assez d'images pour la classe {classe_rare}.")

    rng = np.random.default_rng(c.GRAINE)
    conserves = set(rng.choice(indices_rares, n_images, replace=False).tolist())
    indices = [
        i for i, etiquette in enumerate(y_train)
        if etiquette != indice or i in conserves
    ]
    return JeuNEU(
        [jeu.images_train[i] for i in indices],
        [jeu.y_train[i] for i in indices],
        list(jeu.images_val),
        list(jeu.y_val),
        list(jeu.images_test),
        list(jeu.y_test),
        list(jeu.noms_classes),
    )


def charger_experiences(classe_rare: str, n_images: int = 15) -> tuple[JeuNEU, JeuNEU]:
    complet = _convertir_jeu(c.charger_neu_projet())
    rare = reduire_classe(complet, classe_rare, n_images)
    verifier_protocole(complet, rare, classe_rare, n_images)
    return complet, rare


def compter_classes(etiquettes, n_classes: int) -> list[int]:
    return np.bincount(np.asarray(etiquettes), minlength=n_classes).tolist()


def verifier_protocole(complet: JeuNEU, rare: JeuNEU, classe_rare: str, n_images: int) -> None:
    assert complet.images_val == rare.images_val and complet.y_val == rare.y_val
    assert complet.images_test == rare.images_test and complet.y_test == rare.y_test

    indice_rare = complet.noms_classes.index(classe_rare)
    compte_complet = compter_classes(complet.y_train, len(complet.noms_classes))
    compte_rare = compter_classes(rare.y_train, len(complet.noms_classes))
    for indice, (n_complet, n_rare) in enumerate(zip(compte_complet, compte_rare)):
        attendu = n_images if indice == indice_rare else n_complet
        assert n_rare == attendu


def afficher_resume(complet: JeuNEU, rare: JeuNEU, classe_rare: str) -> None:
    compte_complet = compter_classes(complet.y_train, len(complet.noms_classes))
    compte_rare = compter_classes(rare.y_train, len(complet.noms_classes))
    print(f"Classe rare : {classe_rare}")
    print(f"Classes : {', '.join(complet.noms_classes)}")
    print("\nImages d'entraînement par classe")
    for nom, n_complet, n_rare in zip(complet.noms_classes, compte_complet, compte_rare):
        print(f"  {nom:16s} complet={n_complet:3d}  rare={n_rare:3d}")
    print(f"\nValidation : {len(rare.images_val)} images ({len(set(rare.images_val))} noms distincts)")
    print(f"Test       : {len(rare.images_test)} images ({len(set(rare.images_test))} noms distincts)")
    print("Protocole vérifié : validation et test inchangés.")


def descripteurs(images: list[Path]) -> np.ndarray:
    return np.stack([c.descripteurs_texture(Image.open(chemin)) for chemin in images])


def regler_svm(jeu: JeuNEU, classe_rare: str, valeurs_c=(0.1, 1.0, 10.0, 100.0)) -> dict:
    f_train = descripteurs(jeu.images_train)
    f_val = descripteurs(jeu.images_val)
    y_train = np.asarray(jeu.y_train)
    y_val = np.asarray(jeu.y_val)
    indice_rare = jeu.noms_classes.index(classe_rare)
    essais = []

    for valeur_c in valeurs_c:
        modele = make_pipeline(StandardScaler(), SVC(C=valeur_c))
        modele.fit(f_train, y_train)
        prediction = modele.predict(f_val)
        essais.append({
            "C": valeur_c,
            "accuracy": float(accuracy_score(y_val, prediction)),
            "f1_macro": float(f1_score(y_val, prediction, average="macro")),
            "rappel_rare": float(recall_score(y_val, prediction, labels=[indice_rare], average=None)[0]),
        })

    meilleur = max(essais, key=lambda ligne: ligne["f1_macro"])
    print(f"Meilleur SVM : C={meilleur['C']}")
    print(f"  accuracy validation : {meilleur['accuracy']:.1%}")
    print(f"  F1 macro validation : {meilleur['f1_macro']:.1%}")
    print(f"  rappel {classe_rare} : {meilleur['rappel_rare']:.1%}")
    return {"meilleur": meilleur, "essais": essais}


def similarite_cosinus(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return a @ b.T


def rechercher(embedding_requete: np.ndarray, embeddings_corpus: np.ndarray, k: int = 5) -> np.ndarray:
    similarites = similarite_cosinus(embedding_requete[None, :], embeddings_corpus)[0]
    return np.argsort(-similarites)[:k]


def precision_a_k(indices, pertinents, k: int) -> float:
    return float(np.asarray(pertinents)[np.asarray(indices[:k])].mean())


def evaluer_recherche(
    embeddings_train: np.ndarray,
    y_train: np.ndarray,
    embeddings_val: np.ndarray,
    y_val: np.ndarray,
    indice_rare: int,
    k: int = 5,
) -> dict:
    scores = []
    scores_rares = []
    for embedding, etiquette in zip(embeddings_val, y_val):
        indices = rechercher(embedding, embeddings_train, k)
        score = precision_a_k(indices, y_train == etiquette, k)
        scores.append(score)
        if etiquette == indice_rare:
            scores_rares.append(score)
    return {
        f"precision@{k}_macro": float(np.mean(scores)),
        f"precision@{k}_{tp.NEU_CLASSES[indice_rare]}": float(np.mean(scores_rares)),
    }


def comparer_recherche(complet: JeuNEU, rare: JeuNEU, classe_rare: str, test: bool = False) -> None:
    indice_rare = complet.noms_classes.index(classe_rare)
    images_requetes = complet.images_test if test else complet.images_val
    y_requetes = np.asarray(complet.y_test if test else complet.y_val)
    indices_rares = [complet.images_train.index(chemin) for chemin in rare.images_train]
    partie = "test" if test else "val"
    resultats = {"classe_rare": classe_rare, "partie": partie, "k": 5}

    print(f"\n===== Recherche classique du TD 4 — {partie} =====")
    train_pixels = np.stack([tp.descripteur_pixels(Image.open(p)) for p in complet.images_train])
    requetes_pixels = np.stack([tp.descripteur_pixels(Image.open(p)) for p in images_requetes])
    resultats["classique_complet"] = evaluer_recherche(
        train_pixels, np.asarray(complet.y_train), requetes_pixels, y_requetes, indice_rare
    )
    resultats["classique_15_rares"] = evaluer_recherche(
        train_pixels[indices_rares], np.asarray(rare.y_train), requetes_pixels, y_requetes, indice_rare
    )
    print("Complet :", resultats["classique_complet"])
    print("15 rares:", resultats["classique_15_rares"])

    print(f"\n===== Recherche CLIP du TD 4 — {partie} =====")
    modele, pretraitement, _ = tp.charger_clip()
    embeddings_train = tp.encoder_images(modele, pretraitement, complet.images_train)
    embeddings_requetes = tp.encoder_images(modele, pretraitement, images_requetes)
    resultats["clip_complet"] = evaluer_recherche(
        embeddings_train, np.asarray(complet.y_train), embeddings_requetes, y_requetes, indice_rare
    )
    resultats["clip_15_rares"] = evaluer_recherche(
        embeddings_train[indices_rares], np.asarray(rare.y_train), embeddings_requetes, y_requetes, indice_rare
    )
    print("Complet :", resultats["clip_complet"])
    print("15 rares:", resultats["clip_15_rares"])
    (c.RESULTATS / f"p2_recherche_{partie}.json").write_text(
        json.dumps(resultats, indent=2), encoding="utf-8"
    )

def executer(classe_rare: str = "inclusion", n_images: int = 15) -> None:
    """Pour appeler dans lancer.py : SVM sur la validation, puis recherche sur la validation et le test."""
    c.titre(f"Partie 2 — défauts rares ({classe_rare} réduite à {n_images} images d'entraînement)")
    complet, rare = charger_experiences(classe_rare, n_images)
    afficher_resume(complet, rare, classe_rare)

    print("\n===== SVM — entraînement complet =====")
    regler_svm(complet, classe_rare)
    print("\n===== SVM — classe rare limitée =====")
    regler_svm(rare, classe_rare)

    comparer_recherche(complet, rare, classe_rare, test=False)  # validation
    comparer_recherche(complet, rare, classe_rare, test=True)   # test, mesure finale


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--classe", default="inclusion", choices=tp.NEU_CLASSES)
    parser.add_argument("--n-images", type=int, default=15)
    parser.add_argument("--evaluer-val", action="store_true")
    parser.add_argument("--recherche", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    complet, rare = charger_experiences(args.classe, args.n_images)
    afficher_resume(complet, rare, args.classe)

    if args.evaluer_val:
        print("\n===== SVM — entraînement complet =====")
        regler_svm(complet, args.classe)
        print("\n===== SVM — classe rare limitée =====")
        regler_svm(rare, args.classe)
    if args.recherche:
        comparer_recherche(complet, rare, args.classe, test=args.test)


if __name__ == "__main__":
    main()
