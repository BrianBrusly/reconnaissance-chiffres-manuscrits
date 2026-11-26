"""Données et modèle partagés par l'entraînement et les expériences.

Un seul endroit définit le découpage des données et l'architecture du réseau :
les comparaisons entre variantes n'ont de sens que si tout le reste est identique.
"""

from __future__ import annotations

import os
import random

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

GRAINE = 42
TAILLE_ENTREE = 28 * 28
NB_CLASSES = 10


def fixer_les_graines(graine: int = GRAINE) -> None:
    """Rend un entraînement rejouable (au non-déterminisme du processeur près)."""
    random.seed(graine)
    np.random.seed(graine)
    tf.random.set_seed(graine)


def charger_mnist(avec_validation: bool = False):
    """MNIST normalisé dans [0, 1] et aplati en vecteurs de 784 valeurs.

    Avec ``avec_validation``, les 6 000 dernières images d'entraînement forment
    un jeu de validation explicite (découpage 90/10) ; le jeu de test
    reste intact et n'est évalué qu'une fois, à la fin.
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = x_train.astype("float32").reshape(-1, TAILLE_ENTREE) / 255.0
    x_test = x_test.astype("float32").reshape(-1, TAILLE_ENTREE) / 255.0
    if not avec_validation:
        return (x_train, y_train), (x_test, y_test)
    x_val, y_val = x_train[54000:], y_train[54000:]
    return (x_train[:54000], y_train[:54000]), (x_val, y_val), (x_test, y_test)


def construire_le_modele(
    *,
    taux_dropout: float = 0.2,
    l2: float | None = None,
    dropout_entree: float | None = None,
    batchnorm: bool = False,
) -> keras.Model:
    """Le réseau dense de référence et ses variantes."""
    regularisation = keras.regularizers.l2(l2) if l2 else None
    couches: list[keras.layers.Layer] = [keras.Input(shape=(TAILLE_ENTREE,))]
    if dropout_entree:
        couches.append(keras.layers.Dropout(dropout_entree))
    couches.append(
        keras.layers.Dense(512, activation="relu", kernel_regularizer=regularisation)
    )
    if batchnorm:
        couches.append(keras.layers.BatchNormalization())
    couches.append(keras.layers.Dropout(taux_dropout))
    couches.append(keras.layers.Dense(NB_CLASSES, activation="softmax"))
    return keras.Sequential(couches)
