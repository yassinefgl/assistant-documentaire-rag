"""Génère le PDF de démonstration (procédure fictive, 2 pages).

Le PDF n'est pas versionné (binaire) : ce script le régénère à la demande
dans data/sample/procedure-notes-de-frais.pdf, pour tester l'extraction PDF
avec de vrais numéros de page.
"""

from pathlib import Path

PAGES = [
    [
        "Procedure notes de frais - Entreprise fictive",
        "",
        "Les notes de frais doivent etre soumises avant le 5 du mois",
        "suivant la depense, via l'outil de gestion des frais.",
        "Chaque depense doit etre accompagnee d'un justificatif :",
        "facture ou ticket de caisse lisible.",
        "Le remboursement est effectue sous 15 jours apres validation",
        "par le manager direct.",
    ],
    [
        "Plafonds et regles",
        "",
        "Les repas d'affaires sont rembourses jusqu'a 30 euros par",
        "personne. Les frais de transport en train sont rembourses",
        "en seconde classe ; la premiere classe exige l'accord",
        "prealable du manager.",
        "Les depenses sans justificatif ne sont pas remboursees,",
        "sauf derogation ecrite de la direction financiere.",
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[list[str]]) -> bytes:
    """Assemble un PDF minimal valide, une page de texte par entrée."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)  # numéro d'objet, à partir de 1

    font_id = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for lines in pages:
        stream_lines = ["BT /F1 12 Tf 50 800 Td 16 TL"]
        for line in lines:
            stream_lines.append(f"({_escape(line)}) Tj T*")
        stream_lines.append("ET")
        stream = "\n".join(stream_lines).encode("latin-1")
        content_id = add(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
        page_ids.append(
            add(
                b"<< /Type /Page /Parent 0 0 R /MediaBox [0 0 595 842] "
                b"/Contents " + str(content_id).encode() + b" 0 R "
                b"/Resources << /Font << /F1 " + str(font_id).encode()
                + b" 0 R >> >> >>"
            )
        )
    kids = b" ".join(str(page_id).encode() + b" 0 R" for page_id in page_ids)
    pages_id = add(
        b"<< /Type /Pages /Kids [" + kids + b"] /Count "
        + str(len(page_ids)).encode() + b" >>"
    )
    # Les pages pointent vers l'objet Pages, connu seulement maintenant.
    for page_id in page_ids:
        objects[page_id - 1] = objects[page_id - 1].replace(
            b"/Parent 0 0 R", b"/Parent " + str(pages_id).encode() + b" 0 R"
        )
    catalog_id = add(
        b"<< /Type /Catalog /Pages " + str(pages_id).encode() + b" 0 R >>"
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_start = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n"
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        b"trailer\n<< /Size " + str(len(objects) + 1).encode()
        + b" /Root " + str(catalog_id).encode() + b" 0 R >>\nstartxref\n"
        + str(xref_start).encode() + b"\n%%EOF\n"
    )
    return bytes(out)


if __name__ == "__main__":
    target = (
        Path(__file__).resolve().parent.parent
        / "data" / "sample" / "procedure-notes-de-frais.pdf"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_pdf(PAGES))
    print(f"PDF de démonstration écrit : {target}")
