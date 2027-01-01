"""Le réseau servi par une fonction Lambda, en Python pur.

GET  /          page où l'on dessine un chiffre
POST /predict   {"image": [784 nombres de 0 à 255]}  ->  {"prediction": 7, "probabilities": [...]}

Une image n'a qu'environ 150 pixels non nuls sur 784 : seules leurs lignes de poids sont lues.
"""

from __future__ import annotations

import base64
import json
import math
from array import array
from pathlib import Path

ICI = Path(__file__).parent
ENTREES, CACHEES, SORTIES = 784, 512, 10

_poids = array("f", (ICI / "poids.bin").read_bytes())
_fin1 = ENTREES * CACHEES
_fin2 = _fin1 + CACHEES
_fin3 = _fin2 + CACHEES * SORTIES
W1 = [_poids[i : i + CACHEES] for i in range(0, _fin1, CACHEES)]
B1 = _poids[_fin1:_fin2]
W2 = [_poids[i : i + SORTIES] for i in range(_fin2, _fin3, SORTIES)]
B2 = _poids[_fin3:]

PAGE = (ICI / "page.html").read_text(encoding="utf-8")
ENTETES = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "content-security-policy": (
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
}


def predire(pixels: list[float]) -> list[float]:
    """Couche cachée (ReLU) puis sortie (softmax), sur des pixels de 0 à 255."""
    cachee = list(B1)
    for pixel, ligne in zip(pixels, W1):
        if pixel:
            v = pixel / 255
            cachee = [c + v * p for c, p in zip(cachee, ligne)]
    sortie = list(B2)
    for c, ligne in zip(cachee, W2):
        if c > 0:
            sortie = [s + c * p for s, p in zip(sortie, ligne)]
    maximum = max(sortie)
    exponentielles = [math.exp(s - maximum) for s in sortie]
    total = sum(exponentielles)
    return [e / total for e in exponentielles]


def _reponse(code: int, corps, genre: str = "application/json") -> dict:
    return {
        "statusCode": code,
        "headers": {**ENTETES, "content-type": f"{genre}; charset=utf-8"},
        "body": corps if isinstance(corps, str) else json.dumps(corps),
    }


def _nombre(valeur) -> bool:
    return isinstance(valeur, (int, float)) and not isinstance(valeur, bool) and 0 <= valeur <= 255


def repondre(evenement: dict, _contexte=None) -> dict:
    methode = evenement["requestContext"]["http"]["method"]
    chemin = evenement.get("rawPath", "/")
    if (methode, chemin) == ("GET", "/"):
        return _reponse(200, PAGE, "text/html")
    if (methode, chemin) != ("POST", "/predict"):
        return _reponse(404, {"error": "not found"})
    corps = evenement.get("body") or ""
    try:
        if evenement.get("isBase64Encoded"):
            corps = base64.b64decode(corps)
        donnees = json.loads(corps)
    except ValueError:
        return _reponse(400, {"error": "invalid JSON"})
    image = donnees.get("image") if isinstance(donnees, dict) else None
    if not isinstance(image, list) or len(image) != ENTREES:
        return _reponse(400, {"error": f"image must contain exactly {ENTREES} numbers"})
    if not all(map(_nombre, image)):
        return _reponse(400, {"error": "pixel values must be between 0 and 255"})
    probabilites = predire(image)
    return _reponse(200, {
        "prediction": max(range(SORTIES), key=probabilites.__getitem__),
        "probabilities": probabilites,
    })
