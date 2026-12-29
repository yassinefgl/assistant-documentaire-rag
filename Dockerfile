# Image de démonstration de l'assistant documentaire RAG.
#
# Choix assumé : les modèles (embeddings + cross-encoder de
# répondabilité, activé par défaut depuis la phase 3) et l'index du
# corpus de démo sont préparés pendant le build (étape RUN ci-dessous)
# et embarqués dans l'image. Le conteneur démarre donc vite et
# fonctionne sans réseau ; en échange l'image est plus lourde (deux
# modèles ONNX inclus, dont ~0,57 Go pour le cross-encoder INT8).
# Pour un vrai
# déploiement, on séparerait : image applicative légère, modèle et index
# montés en volume ou téléchargés au premier démarrage.
FROM python:3.12-slim

WORKDIR /app

# Dépendances d'abord : cette couche ne change que si requirements.txt
# change, donc Docker réutilise son cache lors des builds suivants.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY scripts/ scripts/
COPY data/sample/ data/sample/
COPY data/eval/ data/eval/

# Cache du modèle dans un dossier de l'image (pas /tmp) pour qu'il
# survive tel quel au démarrage du conteneur.
ENV PYTHONPATH=/app/src \
    FASTEMBED_CACHE_PATH=/app/.model-cache

# PDF de démo (non versionné, régénéré), index vectoriel du corpus, puis
# premier score du cross-encoder (répondabilité + reranking) : c'est ici que les
# deux modèles sont téléchargés, une seule fois, dans le cache de
# l'image (FASTEMBED_CACHE_PATH ci-dessus). Sans cette étape, le gate et
# le reranking activés par défaut téléchargeraient ~0,57 Go à la
# première question.
RUN python scripts/make_sample_pdf.py \
 && python scripts/build_index.py \
 && python -c "from rag_assistant.answerability import FastEmbedAnswerabilityScorer; print(FastEmbedAnswerabilityScorer().score('Combien de jours de congés payés par an ?', ['Chaque salarié dispose de 25 jours ouvrés de congés payés par an.']))"

# Utilisateur non-root : le processus n'a pas besoin de droits admin.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Le serveur doit écouter sur 0.0.0.0 dans le conteneur, sinon le port
# publié par Docker Compose ne peut pas l'atteindre.
CMD ["python", "scripts/serve.py", "--host", "0.0.0.0", "--port", "8000"]
