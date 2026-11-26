"""Servir le modèle MNIST par une API web.

POST /predict  {"image": [784 entiers de 0 à 255]}  ->  {"prediction": 7, "probabilities": [...]}
GET  /health   ->  {"status": "ok"}
"""

from __future__ import annotations

import os

import numpy as np
from flask import Flask, jsonify, request

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras  # noqa: E402

CHEMIN_DU_MODELE = os.environ.get("MODELE", "mnist_model.keras")
TAILLE = 28 * 28

app = Flask(__name__)
model = keras.models.load_model(CHEMIN_DU_MODELE)


def _erreur(message: str):
    return jsonify({"error": message}), 400


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "image" not in data:
        return _erreur("No image provided")
    try:
        image = np.asarray(data["image"], dtype="float32").reshape(1, TAILLE)
    except (TypeError, ValueError):
        return _erreur(f"image must contain exactly {TAILLE} numbers")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        return _erreur("pixel values must be between 0 and 255")

    probabilites = model.predict(image / 255.0, verbose=0)[0]
    return jsonify(
        {"prediction": int(np.argmax(probabilites)), "probabilities": probabilites.tolist()}
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
