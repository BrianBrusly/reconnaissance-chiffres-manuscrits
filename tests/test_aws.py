"""La fonction Lambda donne les mêmes réponses que le modèle Keras, sans TensorFlow."""

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "aws" / "fonction"))
import fonction  # noqa: E402


def appeler(methode, chemin, corps=None, base64_=False):
    if base64_:
        corps = base64.b64encode(corps.encode()).decode()
    return fonction.repondre({
        "rawPath": chemin, "requestContext": {"http": {"method": methode}},
        "body": corps, "isBase64Encoded": base64_,
    })


def test_memes_probabilites_que_keras():
    keras = pytest.importorskip("keras")
    modele = keras.models.load_model(Path(__file__).parents[1] / "mnist_model.keras")
    (_, _), (images, _) = keras.datasets.mnist.load_data()
    images = images[:200].reshape(-1, 784)
    attendues = modele.predict(images.astype("float32") / 255, verbose=0)
    obtenues = np.array([fonction.predire(image.tolist()) for image in images])
    assert np.allclose(obtenues, attendues, atol=1e-5)


def test_page():
    reponse = appeler("GET", "/")
    assert reponse["statusCode"] == 200
    assert reponse["headers"]["content-type"].startswith("text/html")
    assert "default-src 'none'" in reponse["headers"]["content-security-policy"]


@pytest.mark.parametrize("encode", [False, True])
def test_prediction(encode):
    reponse = appeler("POST", "/predict", json.dumps({"image": [0] * 784}), encode)
    corps = json.loads(reponse["body"])
    assert reponse["statusCode"] == 200
    assert len(corps["probabilities"]) == 10
    assert sum(corps["probabilities"]) == pytest.approx(1)


@pytest.mark.parametrize("corps", [
    None, "", "pas du json", "[]", "{}", '{"image": 3}', json.dumps({"image": [0] * 10}),
    json.dumps({"image": [300] * 784}), json.dumps({"image": [-1] * 784}),
    json.dumps({"image": ["a"] * 784}), json.dumps({"image": [True] * 784}),
    '{"image": [' + ",".join(["NaN"] * 784) + "]}",
])
def test_entree_mal_formee(corps):
    assert appeler("POST", "/predict", corps)["statusCode"] == 400


def test_base64_invalide():
    evenement = {"rawPath": "/predict", "requestContext": {"http": {"method": "POST"}},
                 "body": "a", "isBase64Encoded": True}
    assert fonction.repondre(evenement)["statusCode"] == 400


@pytest.mark.parametrize("methode, chemin", [("GET", "/predict"), ("POST", "/"), ("GET", "/autre")])
def test_adresse_inconnue(methode, chemin):
    assert appeler(methode, chemin)["statusCode"] == 404
