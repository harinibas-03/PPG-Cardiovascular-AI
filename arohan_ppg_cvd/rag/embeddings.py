"""Embedding Generator for Arohan RAG Pipeline.

Provides modular embedding generation.
Includes:
1. TFIDFEmbedder (Default, zero external dependencies, fast, deterministic cosine similarity).
2. HuggingFaceEmbedder (Optional, loads sentence-transformers if available in environment).
3. BaseEmbedder interface for plug-and-play extensions.
"""

from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class BaseEmbedder(ABC):
    """Abstract interface for document and query embedding generation."""

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """Embed a list of text strings into an (N, D) float32 numpy array."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query into a (D,) float32 numpy array."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding vector dimensionality."""
        pass


class TFIDFEmbedder(BaseEmbedder):
    """Lightweight, fully local TF-IDF embedder.
    
    Trained on the ingested corpus with L2-normalized vectors so dot product equals cosine similarity.
    """

    def __init__(self, max_features: int = 512, ngram_range: tuple = (1, 2)):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            norm="l2",
            stop_words="english",
        )
        self.is_fitted = False
        self._dim = max_features

    def fit(self, texts: List[str]) -> "TFIDFEmbedder":
        """Fit vectorizer vocabulary on ingested documents."""
        if not texts:
            raise ValueError("Cannot fit TFIDFEmbedder on empty text list.")
        self.vectorizer.fit(texts)
        self.is_fitted = True
        self._dim = len(self.vectorizer.get_feature_names_out())
        return self

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted:
            # Auto-fit if not fitted yet
            self.fit(texts)
        mat = self.vectorizer.transform(texts).toarray()
        return mat.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Embedder must be fitted before embedding queries.")
        mat = self.vectorizer.transform([query]).toarray()
        return mat[0].astype(np.float32)

    @property
    def dimension(self) -> int:
        return self._dim


class HuggingFaceEmbedder(BaseEmbedder):
    """Optional embedder using sentence-transformers (e.g. all-MiniLM-L6-v2) if installed."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dim = 384

    def _lazy_load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self._dim = self._model.get_sentence_embedding_dimension()
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers is not installed. Use TFIDFEmbedder or run `pip install sentence-transformers`."
                ) from e

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        self._lazy_load()
        embs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return embs.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self._lazy_load()
        emb = self._model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        return emb.astype(np.float32)

    @property
    def dimension(self) -> int:
        return self._dim

