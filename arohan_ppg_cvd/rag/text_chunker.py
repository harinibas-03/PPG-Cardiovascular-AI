"""Intelligent Text Chunker with Configurable Overlap and Section Preservation."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from arohan_ppg_cvd.rag.document_loader import Document


@dataclass
class DocumentChunk:
    """A semantic chunk of a document ready for embedding and retrieval."""
    chunk_id: str
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    section: str = ""
    token_count: int = 0


class TextChunker:
    """Chunks documents into overlapping passages while respecting section headers."""

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        separators: Optional[List[str]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n## ", "\n### ", "\n\n", "\n", ". ", " "]

    def chunk_document(self, doc: Document) -> List[DocumentChunk]:
        """Split a single Document into DocumentChunk objects."""
        text = doc.content
        if not text:
            return []

        # Try section-based splitting first (Markdown / clinical sections)
        sections = self._split_by_sections(text)
        chunks: List[DocumentChunk] = []

        chunk_idx = 0
        for sec_title, sec_text in sections:
            # If section text is smaller than chunk_size, keep it intact
            words = sec_text.split()
            if len(words) <= self.chunk_size:
                c_id = f"{doc.doc_id}_c{chunk_idx:03d}"
                meta = dict(doc.metadata)
                meta["chunk_index"] = chunk_idx
                meta["section"] = sec_title
                chunks.append(
                    DocumentChunk(
                        chunk_id=c_id,
                        doc_id=doc.doc_id,
                        content=sec_text.strip(),
                        metadata=meta,
                        section=sec_title,
                        token_count=len(words),
                    )
                )
                chunk_idx += 1
            else:
                # Sliding window chunking over words
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start_i in range(0, len(words), step):
                    window = words[start_i : start_i + self.chunk_size]
                    if not window:
                        continue
                    # Skip tiny trailing remnants
                    if len(window) < 25 and start_i > 0:
                        continue

                    chunk_content = " ".join(window).strip()
                    c_id = f"{doc.doc_id}_c{chunk_idx:03d}"
                    meta = dict(doc.metadata)
                    meta["chunk_index"] = chunk_idx
                    meta["section"] = sec_title
                    chunks.append(
                        DocumentChunk(
                            chunk_id=c_id,
                            doc_id=doc.doc_id,
                            content=chunk_content,
                            metadata=meta,
                            section=sec_title,
                            token_count=len(window),
                        )
                    )
                    chunk_idx += 1

        return chunks

    def chunk_documents(self, docs: List[Document]) -> List[DocumentChunk]:
        """Chunk a collection of documents."""
        all_chunks: List[DocumentChunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks

    def _split_by_sections(self, text: str) -> List[tuple]:
        """Split markdown text by header tags (# or ##) while keeping header titles."""
        lines = text.splitlines()
        sections: List[tuple] = []
        current_header = "Introduction"
        current_lines: List[str] = []

        for line in lines:
            h_match = re.match(r"^(#{1,3})\s+(.+)$", line)
            if h_match:
                if current_lines:
                    sections.append((current_header, "\n".join(current_lines)))
                    current_lines = []
                current_header = h_match.group(2).strip()
            current_lines.append(line)

        if current_lines:
            sections.append((current_header, "\n".join(current_lines)))

        return sections if sections else [("Main Content", text)]

