"""Document Loader for Arohan Medical Knowledge Base.

Supports loading Markdown (.md), Text (.txt), and PDF (.pdf) documents
with metadata extraction (title, category, source file, page/section).
Uses pure-Python extraction for cross-platform reliability without external dependencies.
"""

import os
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any


@dataclass
class Document:
    """Represents an ingested document with source metadata."""
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: str = ""

    def __post_init__(self):
        if not self.doc_id:
            src = self.metadata.get("source", "unknown")
            self.doc_id = Path(src).stem


class DocumentLoader:
    """Robust document loader for markdown, text, and PDF files."""

    @staticmethod
    def load_file(file_path: str) -> List[Document]:
        """Load a single file (.md, .txt, .pdf) into Document objects."""
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Document file not found: {file_path}")

        ext = path.suffix.lower()
        if ext in (".md", ".markdown"):
            return DocumentLoader._load_markdown(path)
        elif ext in (".txt", ".text"):
            return DocumentLoader._load_text(path)
        elif ext == ".pdf":
            return DocumentLoader._load_pdf(path)
        else:
            raise ValueError(f"Unsupported file extension '{ext}'. Supported: .md, .txt, .pdf")

    @staticmethod
    def load_directory(dir_path: str, recursive: bool = True) -> List[Document]:
        """Scan a directory and load all supported documents."""
        p = Path(dir_path)
        if not p.is_dir():
            raise NotADirectoryError(f"Knowledge base directory not found: {dir_path}")

        pattern = "**/*" if recursive else "*"
        docs = []
        for file_path in p.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in (".md", ".txt", ".pdf"):
                try:
                    loaded = DocumentLoader.load_file(str(file_path))
                    docs.extend(loaded)
                except Exception as e:
                    # Log or skip corrupt files gracefully
                    print(f"Warning: Failed to load {file_path}: {e}")
        return docs

    @staticmethod
    def _load_text(path: Path) -> List[Document]:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
        category = path.parent.name
        return [
            Document(
                content=text,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "title": path.stem.replace("_", " ").title(),
                    "category": category,
                    "file_type": "txt",
                },
                doc_id=path.stem,
            )
        ]

    @staticmethod
    def _load_markdown(path: Path) -> List[Document]:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read().strip()

        # Extract title from first # Header if available
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem.replace("_", " ").title()
        category = path.parent.name

        return [
            Document(
                content=text,
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "title": title,
                    "category": category,
                    "file_type": "markdown",
                },
                doc_id=path.stem,
            )
        ]

    @staticmethod
    def _load_pdf(path: Path) -> List[Document]:
        """Pure-Python PDF text extractor without external C binaries."""
        with open(path, "rb") as f:
            raw_bytes = f.read()

        category = path.parent.name
        pages_text: List[str] = []

        # 1. Search for FlateDecode compressed streams
        stream_matches = re.findall(rb"stream\r?\n(.*?)endstream", raw_bytes, re.DOTALL)
        for st_data in stream_matches:
            try:
                decomp = zlib.decompress(st_data)
                extracted = DocumentLoader._extract_pdf_stream_text(decomp)
                if extracted:
                    pages_text.append(extracted)
            except Exception:
                # Not a standard zlib stream, or already plain text
                extracted = DocumentLoader._extract_pdf_stream_text(st_data)
                if extracted:
                    pages_text.append(extracted)

        # 2. Fallback to raw text matching if stream extraction yielded empty
        if not pages_text:
            raw_text = DocumentLoader._extract_pdf_stream_text(raw_bytes)
            if raw_text:
                pages_text.append(raw_text)

        full_content = "\n\n".join(pages_text).strip()
        if not full_content:
            # Fallback for plain ASCII readable strings
            ascii_chars = "".join(chr(b) if 32 <= b <= 126 or b in (10, 13) else " " for b in raw_bytes)
            cleaned = " ".join(ascii_chars.split())
            if len(cleaned) > 100:
                full_content = cleaned[:5000]

        return [
            Document(
                content=full_content or f"[PDF Document: {path.name} - Text extraction unavailable]",
                metadata={
                    "source": str(path),
                    "filename": path.name,
                    "title": path.stem.replace("_", " ").title(),
                    "category": category,
                    "file_type": "pdf",
                    "n_pages_estimated": max(1, len(pages_text)),
                },
                doc_id=path.stem,
            )
        ]

    @staticmethod
    def _extract_pdf_stream_text(stream: bytes) -> str:
        """Extract text tokens from a decoded PDF content stream."""
        tokens: List[str] = []
        # Match (Text) Tj
        for m in re.finditer(rb"\((.*?)\)\s*Tj", stream):
            tokens.append(m.group(1).decode("latin1", errors="ignore"))
        # Match [(Text1) -10 (Text2)] TJ
        for m in re.finditer(rb"\[(.*?)\]\s*TJ", stream):
            sub = re.findall(rb"\((.*?)\)", m.group(1))
            for s in sub:
                tokens.append(s.decode("latin1", errors="ignore"))
        return " ".join(tokens).strip()

