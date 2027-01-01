# Reconnaissance de chiffres manuscrits

Un réseau de neurones dense apprend à lire les chiffres de MNIST, puis répond par une API web en conteneur.
Travail individuel du cours d'apprentissage profond, 5e année de génie informatique, ENSPY, 2026.

**[Essayer en ligne](https://emvirahyujnxxwjp23ljzmsv4a0tnrqn.lambda-url.us-east-2.on.aws/)** : dessiner un chiffre, le réseau le lit.

## Expériences

Six variantes partent du même découpage (54 000 images d'entraînement, 6 000 de validation, 10 000 de test) et de la même graine aléatoire. Un seul réglage change à chaque fois.

| Variante (20 époques) | Précision au test |
|---|---|
| RMSprop | 98,32 % |
| Adam (référence) | 98,27 % |
| Normalisation par lots | 97,95 % |
| Régularisation L2 et dropout | 97,92 % |
| SGD avec inertie | 97,87 % |

Les écarts sont faibles et mesurés sur une seule graine : ils ne suffisent pas à classer les optimiseurs.
Plus instructif, la référence surapprend à partir de l'époque 13, où sa perte de validation est la plus basse.

![Perte et précision avec et sans régularisation](resultats/regularisation_20ep.png)

## Organisation

| Fichier | Rôle |
|---|---|
| `mnist_commun.py` | Données et architecture, partagées par l'entraînement et les expériences |
| `train_model.py` | Entraînement du modèle servi (97,76 % en 5 époques), suivi dans MLflow |
| `experiences.py` | Les six variantes à 5 et 20 époques ; courbes et mesures dans `resultats/` |
| `app.py` | API Flask : `POST /predict`, `GET /health` |
| `tests/` | Prédictions sur de vraies images et refus des entrées mal formées |
| `Dockerfile` | Image de l'API, servie par gunicorn sous un compte sans privilège |
| `aws/` | Le même modèle dans une fonction AWS Lambda, avec une page où dessiner un chiffre |

## Utilisation

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python train_model.py
python experiences.py
mlflow ui --backend-store-uri sqlite:///mlflow.db

docker build -t chiffres . && docker run -p 5000:5000 chiffres
```

## Version sans serveur

`aws/` sert le modèle sans TensorFlow ni NumPy : les 407 050 poids sont exportés dans un fichier binaire de 1,6 Mo et le calcul est écrit en Python pur.
Sur les 10 000 images de test, la précision reste de 97,76 %, et les tests vérifient que les probabilités sont celles de Keras.
La page recadre et centre le dessin comme le fait MNIST avant de l'envoyer.

La fonction ne peut qu'écrire son propre journal. Deux exécutions simultanées au plus bornent la dépense si l'adresse publique est sollicitée en boucle.

```bash
python aws/exporter.py                              # après un nouvel entraînement
terraform -chdir=aws init
terraform -chdir=aws apply -var compte=NUMERO_DU_COMPTE
terraform -chdir=aws destroy -var compte=NUMERO_DU_COMPTE
```
