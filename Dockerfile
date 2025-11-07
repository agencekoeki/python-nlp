FROM python:3.11-slim
WORKDIR /app

# Dépendances système minimales
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Libs Python (PyPI)
RUN pip install --no-cache-dir \
    fastapi uvicorn \
    spacy==3.7.4 spacy-lookups-data \
    sentence-transformers==2.7.0 \
    rapidfuzz==3.9.6 yake==0.4.8 \
    transformers==4.42.4 sentencepiece==0.2.0 protobuf requests

# Torch CPU (index PyTorch en plus de PyPI)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.3.1

# Modèle spaCy FR
RUN python -m spacy download fr_core_news_md

# Pré-chauffe caches HF (SBERT + CamemBERT) pour éviter les downloads au démarrage
ENV HUGGINGFACE_HUB_CACHE=/app/.cache/huggingface
RUN python - <<'PY'
from sentence_transformers import SentenceTransformer
SentenceTransformer("all-MiniLM-L6-v2")
from transformers import pipeline
pipeline("token-classification", model="Jean-Baptiste/camembert-ner", aggregation_strategy="simple", use_fast=True)
print("Models cached.")
PY

COPY app.py .
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000","--workers","1"]
