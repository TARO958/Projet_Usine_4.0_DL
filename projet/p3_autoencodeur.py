"""Architecture et score repris de mon TP3."""

import numpy as np

import torch

from torch import nn

from pathlib import Path
from sklearn.metrics import average_precision_score

from commun import tp
from p3_pretraitement import preparer_donnees
import argparse


class AutoencodeurConv(nn.Module):
    def __init__(self, canaux):
        super().__init__()
        self.encodeur = nn.Sequential(
            nn.Conv1d(canaux, 16, 5, stride=2, padding=2), nn.ReLU(),   # longueur divisée par 2
            nn.Conv1d(16, 32, 5, stride=2, padding=2), nn.ReLU(),       # encore divisée par 2
            nn.Conv1d(32, 8, 3, padding=1))                             # le code : 8 canaux
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(8, 32, 4, stride=2, padding=1), nn.ReLU(),   # longueur multipliée par 2
            nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv1d(16, canaux, 3, padding=1))

    def forward(self, x):                   # x : (lot, temps, canaux)
        code = self.encodeur(x.transpose(1, 2))
        return self.decodeur(code).transpose(1, 2)

def erreur_reconstruction(modele, X):
    """Une erreur quadratique moyenne par fenêtre : tableau numpy de forme (N,)."""
    # TODO 7

    # Récupération de l'appareil utilisé par le modèle
    parametre = next(modele.parameters(), None)

    if parametre is not None:
        appareil = parametre.device
    else:
        buffer = next(modele.buffers(), None)
        appareil = buffer.device if buffer is not None else torch.device("cpu")

    # Conversion des données en tenseur
    X = torch.as_tensor(
        X,
        dtype=torch.float32,
        device=appareil
    )

    modele.eval()

    with torch.no_grad():

        # Reconstruction des fenêtres
        reconstruction = modele(X)

        # Calcul de l'erreur quadratique moyenne
        erreurs = ((X - reconstruction) ** 2).mean(dim=(1, 2))

    return erreurs.cpu().numpy()

def main():

    

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocole",
        choices=["A", "B", "C"],
        default="C"
    )

    args = parser.parse_args()

    print("Protocole :", args.protocole)

    X_train, validation, scaler = preparer_donnees(
        args.protocole
    )

    X_val = np.concatenate([
        exp["X"] for exp in validation
    ])

    y_val = np.concatenate([
        exp["y"] for exp in validation
    ])

    # Format attendu par l'autoencodeur du TP3
    X_train = X_train.reshape(-1, 32, 8)
    X_val = X_val.reshape(-1, 32, 8)

    print("Train :", X_train.shape)
    print("Validation :", X_val.shape)

    # Réutilisation des méthodes classiques du TP3
    scores = tp.scores_classiques(
        X_train, X_val, graine=0
    )

    # Réutilisation de l'entraînement du TP3
    tp.fixer_graine(0)

    modele = AutoencodeurConv(8)

    modele, pertes = tp.entrainer_autoencodeur(
        modele,
        X_train,
        epoques=30
    )

    # Réutilisation de mon TODO 7
    scores["Autoencodeur convolutif"] = (
        erreur_reconstruction(modele, X_val)
    )

    print("\n===== RESULTATS VALIDATION =====")
    print("Proportion anomalies :", y_val.mean())

    for nom, valeurs in scores.items():

        ap = average_precision_score(y_val, valeurs)

        print(f"{nom} : AP = {ap:.2%}")

    # Sauvegarde du modèle
    chemin = Path(__file__).parent / "poids"
    chemin.mkdir(exist_ok=True)

    torch.save(
        {
            "etat": modele.state_dict(),
            "pertes": pertes
        },
        chemin / f"p3_autoencodeur_{args.protocole}.pt"
    )

    print("Perte initiale :", pertes[0])
    print("Perte finale :", pertes[-1])


if __name__ == "__main__":
    main()