# API de prédiction MNIST.
FROM python:3.12-slim

# Pas de .pyc, journaux non bufferisés : utile dans un conteneur.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Les dépendances d'abord : cette couche reste en cache tant qu'elles ne changent pas.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py mnist_model.keras ./

# Ne pas tourner en root.
RUN useradd --create-home api
USER api

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:5000/health')"

# Un serveur WSGI de production plutôt que le serveur de développement de Flask.
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "60", "app:app"]
