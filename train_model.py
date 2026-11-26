"""Entraîner, évaluer et enregistrer le réseau dense sur MNIST, suivi par MLflow.

Usage : python train_model.py [--epochs 5] [--batch-size 128] [--dropout 0.2]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow

from mnist_commun import charger_mnist, construire_le_modele, fixer_les_graines

MODELE = Path("mnist_model.keras")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    fixer_les_graines()
    (x_train, y_train), (x_test, y_test) = charger_mnist()

    mlflow.set_experiment("mnist-reference")
    with mlflow.start_run(run_name="reference"):
        mlflow.log_params(
            {"epochs": args.epochs, "batch_size": args.batch_size, "dropout_rate": args.dropout}
        )
        model = construire_le_modele(taux_dropout=args.dropout)
        model.compile(
            optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
        )
        history = model.fit(
            x_train, y_train, epochs=args.epochs, batch_size=args.batch_size,
            validation_split=0.1, verbose=2,
        )
        for epoque, (perte, val_perte, prec, val_prec) in enumerate(
            zip(history.history["loss"], history.history["val_loss"],
                history.history["accuracy"], history.history["val_accuracy"])
        ):
            mlflow.log_metrics(
                {"loss": perte, "val_loss": val_perte, "accuracy": prec, "val_accuracy": val_prec},
                step=epoque,
            )

        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        mlflow.log_metrics({"test_loss": test_loss, "test_accuracy": test_acc})
        print(f"Précision sur les données de test : {test_acc:.4f}")

        # Format natif de Keras 3 (le .h5 est un format hérité).
        model.save(MODELE)
        mlflow.log_artifact(str(MODELE))
        mlflow.keras.log_model(model, name="mnist-model")
        Path("resultats").mkdir(exist_ok=True)
        Path("resultats/reference.json").write_text(
            json.dumps({"test_accuracy": test_acc, "test_loss": test_loss,
                        "history": history.history}, indent=2),
            encoding="utf-8",
        )
        print(f"Modèle sauvegardé sous {MODELE}")


if __name__ == "__main__":
    main()
