# Image Python officielle legere (Debian Linux)
FROM python:3.12-slim
# Empeche Python d'ecrire des fichiers .pyc et force l'affichage direct des logs
ENV PYTHONDONTWRITEBYTECODE=1 \
PYTHONUNBUFFERED=1
WORKDIR /app
# Installation des dependances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Copie du code de l'API et de l'artefact du modele exporte
COPY src/ ./src/
COPY models/ ./models/
# Exposition du port reseau
EXPOSE 8000
# Demarrage du serveur ASGI en production
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]