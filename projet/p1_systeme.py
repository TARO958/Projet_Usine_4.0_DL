"""Partie 1 — Le système d'inspection complet : choix sur la validation, puis UNE mesure sur le test.

Sur NEU-DET, chaque image ne contient qu'un seul type de défaut (parfois en plusieurs boîtes). On compare :
- Référence (sans deep learning) : localisation par écart au fond + type donné par le SVM ;
- Système A : YOLO seul (les boîtes, et le type de la boîte la plus sûre) ;
- Système B : YOLO pour les boîtes + le classifieur deep learning pour le type de l'image.

Coût d'une image (projet/HYPOTHESES.md) :
    1 000 € par défaut manqué + 10 € par boîte en trop + 50 € si un défaut est signalé avec le mauvais type.
Une boîte est correcte si son IoU avec un défaut annoté atteint 0,3, quel que soit le type.

Étapes :
1. sur la VALIDATION : seuil de confiance de YOLO pour A et pour B (celui qui minimise le coût), puis choix entre
   A et B ; analyse de sensibilité (rapport FN/FP divisé ou multiplié par 2) ;
2. sur le TEST, une seule fois : la référence et le système retenu, avec tous les réglages figés.

Sorties : resultats/p1_resultats.json, resultats/p1_resultats.md, resultats/p1_pires_erreurs_test.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import commun as c  # noqa: E402
import p1_classification  # noqa: E402
import p1_localisation as loc  # noqa: E402
from commun import tp  # noqa: E402

SEUILS = [0.01, 0.02, 0.03, 0.05, 0.075] + [round(0.05 * k, 2) for k in range(2, 20)]
NOMS = tp.NEU_CLASSES


def type_reel(verite):
    """Le type de défaut d'une image (toutes ses boîtes ont le même type sur NEU)."""
    return int(verite[1][0])


def evaluer_systeme(boites_par_image, types_predits, verites, facteur_fn=1.0):
    """boites_par_image : par image, liste de (boîte, score) retenues ; types_predits : un type par image.
    Renvoie les totaux et le détail par image (coût, oublis, fausses alertes, erreur de type)."""
    par_image, totaux = loc.compter(boites_par_image, verites)
    details = []
    n_mauvais_type = 0
    for boites, t_pred, v, r in zip(boites_par_image, types_predits, verites, par_image):
        # le type n'a de conséquence que si un défaut est signalé (au moins une boîte)
        mauvais = bool(len(boites) > 0 and int(t_pred) != type_reel(v))
        n_mauvais_type += mauvais
        details.append({"type": type_reel(v), "fn": r["fn"], "fp": r["fp"], "tp": r["tp"], "mauvais_type": mauvais,
                        "cout": c.cout_inspection(r["fn"], r["fp"], mauvais, facteur_fn)})
    totaux["mauvais_type"] = n_mauvais_type
    totaux["cout"] = c.cout_inspection(totaux["fn"], totaux["fp"], n_mauvais_type, facteur_fn)
    totaux["cout_par_image"] = totaux["cout"] / len(verites)
    return totaux, details


def type_yolo(brutes):
    """Système A : le type de la boîte la plus sûre de YOLO (avant seuil ; -1 si aucune boîte)."""
    return [int(classes[np.argmax(scores)]) if len(scores) else -1 for _, scores, classes in brutes]


def choisir_seuil(brutes, types, verites, facteur_fn=1.0):
    """Seuil de confiance qui minimise le coût (à appeler sur la validation uniquement)."""
    couts = {s: evaluer_systeme(loc.garder(brutes, s), types, verites, facteur_fn)[0]["cout"] for s in SEUILS}
    return min(couts, key=couts.get), couts


def par_type(details):
    """Rappel de localisation, taux de mauvais type et coût moyen, type par type."""
    lignes = {}
    for k, nom in enumerate(NOMS):
        d = [x for x in details if x["type"] == k]
        n_defauts = sum(x["tp"] + x["fn"] for x in d)
        lignes[nom] = {"rappel_localisation": sum(x["tp"] for x in d) / max(1, n_defauts),
                       "fausses_alertes_par_image": sum(x["fp"] for x in d) / max(1, len(d)),
                       "mauvais_type": sum(x["mauvais_type"] for x in d) / max(1, len(d)),
                       "cout_par_image": sum(x["cout"] for x in d) / max(1, len(d))}
    return lignes


def figure_pires_erreurs(chemins, boites, types_predits, verites, details, chemin_figure, n=8):
    """Les n images de test qui coûtent le plus : annotations en vert, prédictions en rouge."""
    ordre = np.argsort([-d["cout"] for d in details])[:n]
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3 * ((n + 1) // 2), 6.6))
    for ax, i in zip(axes.ravel(), ordre):
        image = tp.dessiner_boites(tp.lire_image_rgb(chemins[i]), verites[i][0], classes=[1] * len(verites[i][0]))
        b = [x[0] for x in boites[i]]
        if b:
            image = tp.dessiner_boites(image, b, classes=[0] * len(b), epaisseur=2)
        t = types_predits[i]
        ax.imshow(image)
        ax.set_title(f"réel : {NOMS[type_reel(verites[i])]}\nprédit : {NOMS[t] if t >= 0 else 'aucun'}"
                     f"\n{details[i]['fn']} oubli(s), {details[i]['fp']} en trop — {details[i]['cout']:.0f} €", fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(ordre):]:
        ax.axis("off")
    fig.suptitle("Test : les images les plus coûteuses (vert : annoté, rouge : prédit)")
    fig.tight_layout()
    fig.savefig(chemin_figure, dpi=110)
    plt.close(fig)


def ligne_md(nom, t):
    return (f"| {nom} | {t['rappel']:.1%} | {t['precision']:.1%} | {t['fn']} | {t['fp']} | {t['mauvais_type']} "
            f"| {t['cout']:,.0f} € | {t['cout_par_image']:.1f} € |").replace(",", " ")


def main():
    c.titre("Partie 1 — système d'inspection : choix sur la validation, mesure sur le test")
    choix_loc = c.lire_json(loc.FICHIER_CHOIX)["reference"]
    classifieurs = p1_classification.classifieurs_retenus()
    yolo = loc.charger_yolo_projet()
    val, test = loc.images_et_verites("val"), loc.images_et_verites("test")

    def entrees(chemins):
        """Tout ce dont les systèmes ont besoin sur un jeu d'images (sans rien régler)."""
        return {"brutes": loc.predictions_yolo_brutes(yolo, chemins),
                "ref_boites": c.baseline_localisation(chemins, choix_loc["sigma"], choix_loc["k"], choix_loc["aire"]),
                "ref_types": classifieurs["reference"](chemins)[0],
                "deep_types": classifieurs["deep"](chemins)[0]}

    # ------------------------------------------------------------------ 1. validation
    ev = entrees(val[0])
    types_val = {"A": type_yolo(ev["brutes"]), "B": ev["deep_types"]}
    seuils, couts_val = {}, {}
    for systeme in ("A", "B"):
        seuils[systeme], _ = choisir_seuil(ev["brutes"], types_val[systeme], val[1])
        couts_val[systeme] = evaluer_systeme(loc.garder(ev["brutes"], seuils[systeme]), types_val[systeme], val[1])[0]
        print(f"  système {systeme} : seuil {seuils[systeme]:.3f}, coût validation {couts_val[systeme]['cout']:,.0f} €")
    couts_val["reference"] = evaluer_systeme(ev["ref_boites"], ev["ref_types"], val[1])[0]
    retenu = min(("A", "B"), key=lambda s: couts_val[s]["cout"])
    print(f"  référence : coût validation {couts_val['reference']['cout']:,.0f} € ; système retenu : {retenu}")

    # Sensibilité : le seuil retenu change-t-il si le coût d'un oubli est divisé ou multiplié par 2 ?
    sensibilite = {f: choisir_seuil(ev["brutes"], types_val[retenu], val[1], f)[0] for f in (0.5, 1.0, 2.0)}
    print(f"  sensibilité du seuil (rapport FN/FP x0,5 / x1 / x2) : {sensibilite}")

    # ------------------------------------------------------------------ 2. test, une seule fois
    print("\n  Mesure finale sur le test (réglages figés)")
    et = entrees(test[0])
    types_test = type_yolo(et["brutes"]) if retenu == "A" else et["deep_types"]
    boites_test = loc.garder(et["brutes"], seuils[retenu])
    res_retenu, details_retenu = evaluer_systeme(boites_test, types_test, test[1])
    res_ref, details_ref = evaluer_systeme(et["ref_boites"], et["ref_types"], test[1])
    y_test = [type_reel(v) for v in test[1]]
    accuracy_type = {"reference_svm": float(np.mean(np.asarray(et["ref_types"]) == y_test)),
                     "deep": float(np.mean(np.asarray(et["deep_types"]) == y_test)),
                     "yolo": float(np.mean(np.asarray(type_yolo(et["brutes"])) == y_test))}
    figure_pires_erreurs(test[0], boites_test, types_test, test[1], details_retenu,
                         c.RESULTATS / "p1_pires_erreurs_test.png")

    resultats = {"seuils_val": seuils, "systeme_retenu": retenu, "sensibilite_seuil": sensibilite,
                 "validation": couts_val, "test": {"reference": res_ref, "retenu": res_retenu},
                 "accuracy_type_test": accuracy_type,
                 "par_type_test": {"reference": par_type(details_ref), "retenu": par_type(details_retenu)}}
    c.sauver_json(resultats, c.RESULTATS / "p1_resultats.json")

    nom_retenu = {"A": "YOLO seul", "B": "YOLO + classifieur deep"}[retenu]
    entete = ("| Système | Rappel loc. | Précision loc. | Oublis | Fausses alertes | Mauvais type | Coût total "
              "| Coût / image |\n|---|---|---|---|---|---|---|---|")
    md = [f"# Partie 1 — résultats sur le test ({len(test[0])} images, mesurés une seule fois)\n",
          f"Système retenu sur la validation : **{retenu} ({nom_retenu})**, seuil de confiance "
          f"{seuils[retenu]:.3f}.\n", entete, ligne_md("Référence sans deep learning", res_ref),
          ligne_md(f"{nom_retenu}", res_retenu), "",
          "Accuracy du type de défaut (test) : " + ", ".join(f"{k} {v:.1%}" for k, v in accuracy_type.items()), "",
          "## Type par type (système retenu)\n",
          "| Type | Rappel loc. | Fausses alertes / image | Mauvais type | Coût / image |\n|---|---|---|---|---|"]
    for nom, l in resultats["par_type_test"]["retenu"].items():
        md.append(f"| {nom} | {l['rappel_localisation']:.1%} | {l['fausses_alertes_par_image']:.2f} "
                  f"| {l['mauvais_type']:.1%} | {l['cout_par_image']:.1f} € |")
    md += ["", f"Sensibilité du seuil (choisi sur la validation) : rapport FN/FP x0,5 -> {sensibilite[0.5]}, "
           f"x1 -> {sensibilite[1.0]}, x2 -> {sensibilite[2.0]}.", "",
           "Figure des erreurs les plus coûteuses : `p1_pires_erreurs_test.png`."]
    (c.RESULTATS / "p1_resultats.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
