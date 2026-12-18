"""Construit l'index vectoriel à partir des documents de data/sample/.

Usage :
    PYTHONPATH=src python3 scripts/build_index.py

Charge chaque document (.md, .txt, .pdf), le découpe en chunks, calcule les
embeddings multilingues en local, et sauvegarde l'index dans data/index/.
Le premier lancement télécharge le modèle d'embeddings (mise en cache).
"""

from pathlib import Path

from rag_assistant.documents import chunk_document, load_document
from rag_assistant.embeddings import FastEmbedEmbedder
from rag_assistant.index import VectorIndex

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "sample"
INDEX_DIR = ROOT / "data" / "index"


def main() -> None:
    chunks = []
    for path in sorted(SAMPLE_DIR.iterdir()):
        if path.suffix.lower() in {".md", ".txt", ".pdf"}:
            pages = load_document(path)
            doc_chunks = chunk_document(pages)
            print(f"{path.name} : {len(pages)} page(s), {len(doc_chunks)} chunk(s)")
            chunks.extend(doc_chunks)

    embedder = FastEmbedEmbedder()
    vectors = embedder.embed([chunk.text for chunk in chunks])
    print(f"Embeddings : {vectors.shape[0]} vecteurs de dimension {vectors.shape[1]}")

    index = VectorIndex()
    index.add(chunks, vectors)
    index.save(INDEX_DIR)
    print(f"Index sauvegardé dans {INDEX_DIR} ({len(index)} chunks)")


if __name__ == "__main__":
    main()
