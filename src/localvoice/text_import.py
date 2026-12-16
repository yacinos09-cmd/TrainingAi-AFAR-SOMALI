"""Extraction de texte depuis .txt, .csv, .jsonl, .docx et .pdf."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

SUPPORTED_TEXT_EXTENSIONS = (".txt", ".csv", ".tsv", ".jsonl", ".json", ".docx", ".pdf")
_TEXT_COLUMNS = ("text", "texte", "transcription", "transcript", "sentence", "phrase", "normalized_text")


def _decode(data: bytes) -> str:
    """Décode en UTF-8 (avec ou sans BOM), sinon UTF-16, sinon Windows-1252."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _read_csv(content: str, path: Path) -> list[str]:
    sample = content[:5000]
    if path.suffix.lower() == ".tsv":
        dialect: type[csv.Dialect] | csv.Dialect = csv.excel_tab
    else:
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;|\t")
        except csv.Error:
            dialect = csv.excel
    rows = list(csv.reader(io.StringIO(content), dialect))
    if not rows:
        return []
    header = [h.strip().lower() for h in rows[0]]
    column = next((header.index(name) for name in _TEXT_COLUMNS if name in header), None)
    data_rows = rows[1:] if column is not None else rows
    if column is None:
        # Pas d'en-tête reconnu : on prend la colonne au texte le plus long en moyenne.
        widths: dict[int, int] = {}
        for row in data_rows[:200]:
            for index, cell in enumerate(row):
                widths[index] = widths.get(index, 0) + len(cell)
        column = max(widths, key=lambda k: widths[k]) if widths else 0
    return [row[column].strip() for row in data_rows if len(row) > column and row[column].strip()]


def _read_jsonl(content: str) -> list[str]:
    lines: list[str] = []
    stripped = content.strip()
    if stripped.startswith("["):
        records = json.loads(stripped)
    else:
        records = [json.loads(line) for line in content.splitlines() if line.strip()]
    for record in records:
        if isinstance(record, str):
            lines.append(record)
        elif isinstance(record, dict):
            value = next((record[k] for k in _TEXT_COLUMNS if isinstance(record.get(k), str)), None)
            if value is None:
                value = next((v for v in record.values() if isinstance(v, str)), "")
            if value.strip():
                lines.append(value.strip())
    return lines


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as exc:
        raise RuntimeError("Module python-docx manquant pour lire les fichiers .docx") from exc
    document = docx.Document(str(path))
    paragraphs = [p.text for p in document.paragraphs]
    for table in document.tables:
        for row in table.rows:
            paragraphs.extend(cell.text for cell in row.cells)
    return "\n\n".join(p for p in paragraphs if p.strip())


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Module pypdf manquant pour lire les fichiers .pdf") from exc
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    text = "\n\n".join(pages)
    if not text.strip():
        raise RuntimeError("Aucun texte extractible : le PDF est probablement scanné (images). Faites d'abord un OCR.")
    return text


def extract_text(path: str | Path) -> str:
    """Renvoie le texte brut d'un fichier (les lignes d'un CSV/JSONL sont séparées par des sauts de ligne)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_TEXT_EXTENSIONS:
        raise ValueError(f"Format non pris en charge : {suffix}")
    if suffix == ".docx":
        return _read_docx(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    content = _decode(path.read_bytes())
    if suffix in (".csv", ".tsv"):
        return "\n".join(_read_csv(content, path))
    if suffix in (".jsonl", ".json"):
        return "\n".join(_read_jsonl(content))
    return content
