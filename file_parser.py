"""IntelliReq AI — utils/file_parser.py"""
from __future__ import annotations
import logging, re
from pathlib import Path

log = logging.getLogger("intellireq.parser")

def extract_text(file_path: str) -> str:
    p = Path(file_path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return _pdf(p)
    elif ext in (".docx", ".doc"):
        return _docx(p)
    elif ext == ".txt":
        return p.read_text(encoding="utf-8", errors="ignore")
    raise ValueError(f"Unsupported type: {ext}")

def _pdf(p: Path) -> str:
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(str(p)) as pdf:
            for i, pg in enumerate(pdf.pages, 1):
                t = pg.extract_text() or ""
                if t.strip():
                    pages.append(f"[Page {i}]\n{t}")
        result = "\n\n".join(pages)
        log.info(f"PDF: {p.name} → {len(pages)} pages, {len(result):,} chars")
        return result
    except ImportError:
        from pypdf import PdfReader
        reader = PdfReader(str(p))
        return "\n\n".join(
            f"[Page {i+1}]\n{(pg.extract_text() or '').strip()}"
            for i, pg in enumerate(reader.pages) if pg.extract_text()
        )

def _docx(p: Path) -> str:
    from docx import Document
    doc = Document(str(p))
    parts = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
            if row_text:
                parts.append(row_text)
    return "\n".join(parts)

def clean_text(raw: str) -> str:
    text = raw
    text = re.sub(r"^\s*(Page \d+|CONFIDENTIAL|DRAFT)\s*$", "", text, flags=re.MULTILINE | re.IGNORECASE)
    text = (text.replace("\u2013", "-").replace("\u2014", "-")
                .replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2018", "'").replace("\u2019", "'")
                .replace("\u00a0", " "))
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\x20-\x7E\n\t]", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()