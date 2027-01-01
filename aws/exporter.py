"""Extrait les poids du modèle Keras dans un fichier binaire lisible sans bibliothèque.

Usage : python aws/exporter.py     (numpy et h5py suffisent, TensorFlow n'est pas nécessaire)
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import h5py
import numpy as np

ICI = Path(__file__).parent
FORMES = [(784, 512), (512,), (512, 10), (10,)]


def main() -> None:
    with zipfile.ZipFile(ICI.parent / "mnist_model.keras") as archive:
        poids = h5py.File(io.BytesIO(archive.read("model.weights.h5")))
    tableaux = [
        np.asarray(poids[f"layers/{couche}/vars/{rang}"], dtype="<f4")
        for couche in ("dense", "dense_1")
        for rang in (0, 1)
    ]
    if [t.shape for t in tableaux] != FORMES:
        raise SystemExit(f"Architecture inattendue : {[t.shape for t in tableaux]}")
    (ICI / "fonction" / "poids.bin").write_bytes(b"".join(t.tobytes() for t in tableaux))
    print(f"{sum(t.size for t in tableaux)} poids exportés")


if __name__ == "__main__":
    main()
