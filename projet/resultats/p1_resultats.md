# Partie 1 — résultats sur le test (600 images, mesurés une seule fois)

Système retenu sur la validation : **B (YOLO + classifieur deep)**, seuil de confiance 0.030.

| Système | Rappel loc. | Précision loc. | Oublis | Fausses alertes | Mauvais type | Coût total | Coût / image |
|---|---|---|---|---|---|---|---|
| Référence sans deep learning | 42.8% | 25.3% | 823 | 1818 | 35 | 842 930 € | 1404.9 € |
| YOLO + classifieur deep | 98.1% | 22.7% | 27 | 4815 | 2 | 75 250 € | 125.4 € |

Accuracy du type de défaut (test) : reference_svm 94.2%, deep 99.7%, yolo 98.5%

## Type par type (système retenu)

| Type | Rappel loc. | Fausses alertes / image | Mauvais type | Coût / image |
|---|---|---|---|---|
| crazing | 98.7% | 19.38 | 0.0% | 223.8 € |
| inclusion | 98.1% | 5.30 | 2.0% | 114.0 € |
| patches | 99.0% | 5.35 | 0.0% | 83.5 € |
| pitted_surface | 95.8% | 4.04 | 0.0% | 110.4 € |
| rolled-in_scale | 97.6% | 9.30 | 0.0% | 143.0 € |
| scratches | 98.6% | 4.78 | 0.0% | 77.8 € |

Sensibilité du seuil (choisi sur la validation) : rapport FN/FP x0,5 -> 0.075, x1 -> 0.03, x2 -> 0.03.

Figure des erreurs les plus coûteuses : `p1_pires_erreurs_test.png`.
