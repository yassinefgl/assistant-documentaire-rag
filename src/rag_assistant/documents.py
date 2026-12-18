"""Chargement de documents et découpage en chunks.

Étape 1 du projet : avant les embeddings, il faut transformer un document
en morceaux (chunks) assez petits pour être cherchés puis donnés au modèle,
tout en gardant la trace de leur origine (document + page) pour pouvoir
citer les sources dans la réponse finale.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Page:
    """Une page de texte extraite d'un document."""

    source: str  # nom du document, ex. "politique-conges.md"
    number: int  # numéro de page, à partir de 1
    text: str


@dataclass(frozen=True)
class Chunk:
    """Un morceau de texte prêt pour l'indexation."""

    source: str
    page: int
    index: int  # position du chunk dans sa page, à partir de 0
    text: str

    @property
    def citation(self) -> str:
        """Référence lisible, ex. "[politique-conges.md, p. 1]"."""
        return f"[{self.source}, p. {self.page}]"


def load_text_document(path: str | Path) -> list[Page]:
    """Charge un fichier .txt ou .md comme un document d'une seule page."""
    path = Path(path)
    if path.suffix.lower() not in {".txt", ".md"}:
        raise ValueError(f"Format non pris en charge pour l'instant : {path.suffix}")
    return [Page(source=path.name, number=1, text=path.read_text(encoding="utf-8"))]


def load_pdf_document(path: str | Path) -> list[Page]:
    """Extrait le texte d'un PDF, une `Page` par page, numérotées dès 1.

    Garder le numéro de page dès l'extraction est ce qui rendra les citations
    vérifiables (« [procedure.pdf, p. 3] »). Limite connue : un PDF scanné
    (image sans texte) donne des pages vides ; il faudrait de l'OCR, hors
    périmètre du MVP.
    """
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Pas un PDF : {path.name}")
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf n'est pas installé : pip install -r requirements.txt"
        ) from exc
    reader = PdfReader(str(path))
    return [
        Page(source=path.name, number=number, text=page.extract_text() or "")
        for number, page in enumerate(reader.pages, start=1)
    ]


def load_document(path: str | Path) -> list[Page]:
    """Charge un document selon son extension (.txt, .md ou .pdf)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf_document(path)
    if suffix in {".txt", ".md"}:
        return load_text_document(path)
    raise ValueError(f"Format non pris en charge pour l'instant : {suffix}")


def chunk_page(page: Page, max_words: int = 180, overlap_words: int = 30) -> list[Chunk]:
    """Découpe une page en chunks de `max_words` mots au maximum.

    Deux chunks voisins partagent `overlap_words` mots : ce chevauchement
    évite qu'une information située à la frontière de deux chunks soit
    coupée en deux et devienne introuvable.
    """
    if max_words <= 0:
        raise ValueError("max_words doit être positif")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words doit être entre 0 et max_words - 1")

    words = page.text.split()
    if not words:
        return []

    step = max_words - overlap_words
    chunks: list[Chunk] = []
    for index, start in enumerate(range(0, len(words), step)):
        piece = words[start : start + max_words]
        chunks.append(
            Chunk(source=page.source, page=page.number, index=index, text=" ".join(piece))
        )
        if start + max_words >= len(words):
            break
    return chunks


def chunk_document(pages: list[Page], **kwargs) -> list[Chunk]:
    """Découpe toutes les pages d'un document."""
    chunks: list[Chunk] = []
    for page in pages:
        chunks.extend(chunk_page(page, **kwargs))
    return chunks
