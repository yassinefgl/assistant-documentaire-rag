"""Détection de versions contradictoires d'un même document.

Expérience du 2026-12-28, suite à une question de gouvernance
documentaire : que fait l'assistant si le corpus contient deux versions
d'une même procédure qui ne disent pas la même chose (politique de
télétravail v1 : 2 jours/semaine en 2024-2025 ; v2 : 3 jours/semaine
depuis 2026) ? Mesuré avant cette brique : les deux phrases
contradictoires étaient juxtaposées dans la réponse, citées, mais sans
aucun avertissement — à l'utilisateur de remarquer le conflit.

Choix retenu, minimal et défendable : on ne tranche pas à la place de
la gouvernance documentaire, on signale. Si les passages gardés pour
répondre portent les métadonnées `Document :`, `Version :` et
`Validité :` avec le même identifiant de document et au moins deux
versions distinctes, la réponse commence par un avertissement explicite
citant chaque version et sa validité, avant les phrases extraites.

Limites honnêtes : la détection repose sur les métadonnées écrites dans
les documents, pas sur une compréhension logique du contenu. Sans
métadonnées, ou si le conflit oppose deux documents d'identifiants
différents, rien n'est détecté. Et signaler n'est pas résoudre : la
vraie correction reste en amont (ne garder que la version en vigueur
dans le corpus, ou filtrer par date de validité à l'indexation).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from .index import SearchResult

# Métadonnées attendues en tête de document, une par ligne. Le chunking
# aplatit les retours à la ligne : on cherche donc les étiquettes dans le
# texte du chunk, pas en début de ligne.
_DOCUMENT_RE = re.compile(r"Document\s*:\s*([A-Za-z0-9][A-Za-z0-9_-]*)")
_VERSION_RE = re.compile(r"Version\s*:\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_VALIDITY_RE = re.compile(
    r"Validité\s*:\s*(en vigueur[^.]*?)(?=\s+[A-ZÀ-Þ][a-zà-ÿ]+\s|$)"
)


@dataclass(frozen=True)
class VersionConflict:
    """Plusieurs versions d'un même document parmi les passages gardés."""

    document: str  # identifiant commun, ex. "politique-teletravail"
    versions: tuple[tuple[str, str, str], ...]  # (version, validité, citation)

    @property
    def warning(self) -> str:
        """Avertissement lisible, à placer avant la réponse extraite."""
        details = " ; ".join(
            f"version {version} ({validity}) {citation}"
            for version, validity, citation in self.versions
        )
        return (
            f"Attention : plusieurs versions du document « {self.document} » "
            f"sont présentes dans les sources et peuvent se contredire : "
            f"{details}. Vérifiez quelle version est en vigueur avant "
            f"d'appliquer la réponse."
        )


def _metadata(text: str) -> tuple[str, str, str] | None:
    document = _DOCUMENT_RE.search(text)
    version = _VERSION_RE.search(text)
    if document is None or version is None:
        return None
    validity = _VALIDITY_RE.search(text)
    return (
        document.group(1),
        version.group(1),
        validity.group(1).strip() if validity else "validité non précisée",
    )


def detect_version_conflicts(
    results: Sequence[SearchResult],
) -> tuple[VersionConflict, ...]:
    """Conflits de versions parmi les passages gardés pour répondre.

    Un conflit = même identifiant `Document :`, au moins deux
    `Version :` distinctes. Les versions sont triées par numéro quand
    il est numérique, sinon par ordre d'apparition.
    """
    by_document: dict[str, dict[str, tuple[str, str]]] = {}
    for result in results:
        metadata = _metadata(result.chunk.text)
        if metadata is None:
            continue
        document, version, validity = metadata
        by_document.setdefault(document, {}).setdefault(
            version, (validity, result.chunk.citation)
        )

    conflicts = []
    for document, versions in by_document.items():
        if len(versions) < 2:
            continue

        def sort_key(item: tuple[str, tuple[str, str]]) -> tuple[int, str]:
            version = item[0]
            return (0, f"{int(version):08d}") if version.isdigit() else (1, version)

        ordered = tuple(
            (version, validity, citation)
            for version, (validity, citation) in sorted(
                versions.items(), key=sort_key
            )
        )
        conflicts.append(VersionConflict(document=document, versions=ordered))
    return tuple(conflicts)
