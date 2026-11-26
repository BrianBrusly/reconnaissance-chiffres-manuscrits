"""L'API répond juste sur une vraie image du jeu de test, et refuse ce qui est mal formé."""

import keras
import numpy as np
import pytest

import app as api


@pytest.fixture
def client():
    api.app.config["TESTING"] = True
    return api.app.test_client()


@pytest.fixture(scope="module")
def images_de_test():
    (_, _), (x_test, y_test) = keras.datasets.mnist.load_data()
    return x_test[:50], y_test[:50]


def test_sante(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_predit_les_chiffres_du_jeu_de_test(client, images_de_test):
    x, y = images_de_test
    justes = 0
    for image, etiquette in zip(x, y):
        reponse = client.post("/predict", json={"image": image.reshape(-1).tolist()})
        assert reponse.status_code == 200
        corps = reponse.get_json()
        assert len(corps["probabilities"]) == 10
        assert np.isclose(sum(corps["probabilities"]), 1.0, atol=1e-4)
        justes += corps["prediction"] == int(etiquette)
    assert justes >= 47  # le modèle fait 97,8 % sur le test : 47/50 au moins


@pytest.mark.parametrize(
    ("corps", "message"),
    [
        ({}, "No image provided"),
        ({"image": [0] * 10}, "exactly 784"),
        ({"image": "texte"}, "exactly 784"),
        ({"image": [300] * 784}, "between 0 and 255"),
        ({"image": [-1] * 784}, "between 0 and 255"),
    ],
)
def test_refuse_une_entree_mal_formee(client, corps, message):
    reponse = client.post("/predict", json=corps)
    assert reponse.status_code == 400
    assert message in reponse.get_json()["error"]


def test_refuse_un_corps_qui_n_est_pas_du_json(client):
    reponse = client.post("/predict", data="pas du json", content_type="text/plain")
    assert reponse.status_code == 400
