"""IntelliReq AI — utils/chunker.py"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    chunk_id:    str
    text:        str
    char_start:  int
    char_end:    int
    chunk_index: int
    document_id: str


def chunk_text(text: str, document_id: str, chunk_size: int = 512, overlap: int = 64) -> List[Chunk]:
    if not text.strip():
        return []
    sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: List[Chunk] = []
    current: List[str] = []
    char_pos = 0

    for sentence in sentences:
        words = sentence.split()
        if not words:
            char_pos += len(sentence) + 1
            continue
        if len(current) + len(words) > chunk_size and current:
            c_text = " ".join(current)
            chunks.append(Chunk(
                chunk_id    = f"{document_id}_c{len(chunks):04d}",
                text        = c_text,
                char_start  = max(0, char_pos - len(c_text)),
                char_end    = char_pos,
                chunk_index = len(chunks),
                document_id = document_id,
            ))
            current = current[-overlap:] if overlap else []
        current.extend(words)
        char_pos += len(sentence) + 1

    if current:
        c_text = " ".join(current)
        chunks.append(Chunk(
            chunk_id    = f"{document_id}_c{len(chunks):04d}",
            text        = c_text,
            char_start  = max(0, char_pos - len(c_text)),
            char_end    = char_pos,
            chunk_index = len(chunks),
            document_id = document_id,
        ))
    return chunks