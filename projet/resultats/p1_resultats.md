# Partie 1 — résultats sur le test (600 images, mesurés une seule fois)

Système retenu sur la validation : **B (YOLO + classifieur deep)**, seuil de confiance 0.050.

| Système | Rappel loc. | Précision loc. | Oublis | Fausses alertes | Mauvais type | Coût total | Coût / image |
|---|---|---|---|---|---|---|---|
| Référence sans deep learning | 44.4% | 15.5% | 794 | 3451 | 43 | 830 660 € | 1384.4 € |
| YOLO + classifieur deep | 97.6% | 31.0% | 34 | 3098 | 6 | 65 280 € | 108.8 € |

Accuracy du type de défaut (test) : reference_svm 92.8%, deep 99.0%, yolo 98.2%

## Type par type (système retenu)

| Type | Rappel loc. | Fausses alertes / image | Mauvais type | Coût / image |
|---|---|---|---|---|
| crazing | 97.8% | 11.70 | 0.0% | 167.0 € |
| inclusion | 97.7% | 4.24 | 1.0% | 112.9 € |
| patches | 98.4% | 3.48 | 1.0% | 85.3 € |
| pitted_surface | 94.5% | 2.40 | 0.0% | 114.0 € |
| rolled-in_scale | 97.0% | 5.89 | 0.0% | 118.9 € |
| scratches | 99.1% | 3.27 | 4.0% | 54.7 € |

Sensibilité du seuil (choisi sur la validation) : rapport FN/FP x0,5 -> 0.05, x1 -> 0.05, x2 -> 0.03.

Figure des erreurs les plus coûteuses : `p1_pires_erreurs_test.png`.
