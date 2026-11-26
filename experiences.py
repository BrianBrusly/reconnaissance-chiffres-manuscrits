"""Biais et variance, régularisation, optimiseurs et normalisation par lots.

Chaque expérience part du même découpage (54 000 / 6 000 / 10 000), de la même
graine et du même réseau ; seule la variante étudiée change. Tout est suivi
dans MLflow (expérience « mnist-variantes ») et résumé dans
resultats/variantes.json, avec les courbes dans resultats/*.png.

Usage : python experiences.py [--epochs 20]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402

from mnist_commun import charger_mnist, construire_le_modele, fixer_les_graines  # noqa: E402

SEUIL_DE_CONVERGENCE = 0.975  # précision de validation visée pour comparer les vitesses
SORTIE = Path("resultats")


def experiences():
    """(nom, réglages du modèle, fabrique de l'optimiseur)."""
    adam = lambda: "adam"  # noqa: E731
    return [
        ("Reference", {}, adam),
        ("Regularise_L2_Dropout", {"l2": 0.001, "dropout_entree": 0.2}, adam),
        ("SGD_with_momentum", {}, lambda: keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)),
        ("RMSprop", {}, lambda: "rmsprop"),
        ("Adam", {}, adam),
        ("BatchNorm", {"batchnorm": True}, adam),
    ]


def jouer(nom, reglages, optimiseur, donnees, epochs, batch_size):
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = donnees
    fixer_les_graines()
    model = construire_le_modele(**reglages)
    model.compile(optimizer=optimiseur(), loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    with mlflow.start_run(run_name=f"{nom}_{epochs}ep"):
        mlflow.log_params({"variante": nom, "epochs": epochs, "batch_size": batch_size,
                           "optimizer": nom if nom in ("SGD_with_momentum", "RMSprop") else "Adam",
                           **{k: str(v) for k, v in reglages.items()}})
        h = model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size,
                      validation_data=(x_val, y_val), verbose=0).history
        for e in range(epochs):
            mlflow.log_metrics({k: h[k][e] for k in ("loss", "val_loss", "accuracy", "val_accuracy")},
                               step=e)
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        atteinte = next((e + 1 for e, v in enumerate(h["val_accuracy"]) if v >= SEUIL_DE_CONVERGENCE),
                        None)
        resume = {
            "train_accuracy": h["accuracy"][-1], "val_accuracy": h["val_accuracy"][-1],
            "train_loss": h["loss"][-1], "val_loss": h["val_loss"][-1],
            "ecart_train_val": h["accuracy"][-1] - h["val_accuracy"][-1],
            "meilleure_val_accuracy": max(h["val_accuracy"]),
            "epoque_de_la_meilleure_val_loss": int(min(range(epochs), key=h["val_loss"].__getitem__)) + 1,
            "epoques_pour_val_97_5": atteinte,
            "final_test_accuracy": test_acc, "test_loss": test_loss,
        }
        mlflow.log_metrics({k: v for k, v in resume.items() if isinstance(v, (int, float))})
        print(f"{nom:24} {epochs:>2} ép. train {resume['train_accuracy']:.4f}  "
              f"val {resume['val_accuracy']:.4f}  test {test_acc:.4f}  "
              f"val_loss min à l'ép. {resume['epoque_de_la_meilleure_val_loss']}  "
              f"97,5 % à l'ép. {atteinte}")
        return {"resume": resume, "historique": h}


def tracer(resultats, noms, cle, fichier, titre):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for nom in noms:
        h = resultats[nom]["historique"]
        x = range(1, len(h[cle]) + 1)
        ligne, = axes[0].plot(x, h[cle], label=f"{nom} (entraînement)")
        axes[0].plot(x, h[f"val_{cle}"], "--", color=ligne.get_color(), label=f"{nom} (validation)")
    axes[0].set_title(f"{titre} : perte (entropie croisée)")
    axes[0].set_xlabel("époque")
    axes[0].legend(fontsize=7)
    for nom in noms:
        h = resultats[nom]["historique"]
        axes[1].plot(range(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], label=nom)
    axes[1].set_title(f"{titre} : précision de validation")
    axes[1].set_xlabel("époque")
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    fig.savefig(SORTIE / fichier, dpi=150)
    plt.close(fig)


def retracer() -> None:
    """Refait les figures depuis resultats/variantes.json, sans réentraîner."""
    tout = json.loads((SORTIE / "variantes.json").read_text(encoding="utf-8"))
    for cle_ep, resultats in tout.items():
        epochs = cle_ep.split("_")[0]
        tracer(resultats, ["Reference", "Regularise_L2_Dropout"], "loss",
               f"regularisation_{epochs}ep.png", "Régularisation")
        tracer(resultats, ["SGD_with_momentum", "RMSprop", "Adam"], "loss",
               f"optimiseurs_{epochs}ep.png", "Optimiseurs")
        tracer(resultats, ["Reference", "BatchNorm"], "loss",
               f"batchnorm_{epochs}ep.png", "Normalisation par lots")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--retracer", action="store_true", help="refaire les figures seules")
    args = parser.parse_args()
    if args.retracer:
        retracer()
        return

    SORTIE.mkdir(exist_ok=True)
    donnees = charger_mnist(avec_validation=True)
    mlflow.set_experiment("mnist-variantes")
    tout = {}
    for epochs in args.epochs:
        resultats = {nom: jouer(nom, r, o, donnees, epochs, args.batch_size)
                     for nom, r, o in experiences()}
        tracer(resultats, ["Reference", "Regularise_L2_Dropout"], "loss",
               f"regularisation_{epochs}ep.png", "Régularisation")
        tracer(resultats, ["SGD_with_momentum", "RMSprop", "Adam"], "loss",
               f"optimiseurs_{epochs}ep.png", "Optimiseurs")
        tracer(resultats, ["Reference", "BatchNorm"], "loss",
               f"batchnorm_{epochs}ep.png", "Normalisation par lots")
        tout[f"{epochs}_epoques"] = resultats
    (SORTIE / "variantes.json").write_text(json.dumps(tout, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
