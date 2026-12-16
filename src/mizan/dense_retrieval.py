from collections.abc import Sequence
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import warnings

import numpy as np

from mizan.normalization import normalize_arabic


EMBEDDING_DIMENSION = 768
DEFAULT_MODEL_NAME = "intfloat/multilingual-e5-base"
DOCUMENT_PREFIX = "passage: "
CACHE_SCHEMA_VERSION = 1
CACHE_DIRECTORY = Path("cache") / "dense"


class DenseRetriever:
    """Dense Arabic text retriever using multilingual E5 embeddings."""

    def __init__(
        self,
        documents: list[dict],
        normalization: str = "basic",
        model_name: str = DEFAULT_MODEL_NAME,
        document_batch_size: int = 32,
        query_batch_size: int = 64,
        device: str = "cpu",
        model: Any = None,
        cache_enabled: bool = True,
        cache_dir: str | Path = CACHE_DIRECTORY,
    ):
        if not isinstance(documents, list) or not documents:
            raise ValueError("Documents must be a non-empty list")

        self._validate_batch_size(
            document_batch_size,
            "document_batch_size",
        )
        self._validate_batch_size(query_batch_size, "query_batch_size")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if not isinstance(cache_enabled, bool):
            raise TypeError("cache_enabled must be a boolean")

        self.normalization = normalization
        self.model_name = model_name
        self.document_batch_size = document_batch_size
        self.query_batch_size = query_batch_size
        self.device = device
        self.cache_enabled = cache_enabled
        self.cache_dir = Path(cache_dir)
        self.cache_hit = False

        self.doc_ids = []
        passage_texts = []
        for index, document in enumerate(documents):
            if not isinstance(document, dict):
                raise ValueError(f"Document at index {index} must be a mapping")

            doc_id = document.get("doc_id")
            text = document.get("text")
            if not isinstance(doc_id, str) or not doc_id.strip():
                raise ValueError(
                    f"Document at index {index} must have a non-empty doc_id"
                )
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Document {doc_id} has empty or invalid text"
                )

            normalized_text = normalize_arabic(
                text,
                mode=normalization,
            )
            passage_texts.append(f"{DOCUMENT_PREFIX}{normalized_text}")
            self.doc_ids.append(doc_id)

        corpus_sha256 = self._fingerprint_corpus(documents)
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name, device=device)
        self.model = model

        if self.cache_enabled:
            metadata = self._cache_identity(corpus_sha256)
            cached_embeddings = self._load_cached_embeddings(metadata)
        else:
            metadata = None
            cached_embeddings = None

        if cached_embeddings is not None:
            self.document_embeddings = cached_embeddings
            self.cache_hit = True
        else:
            self.document_embeddings = self._encode(
                passage_texts,
                batch_size=document_batch_size,
                show_progress_bar=True,
            )
            if metadata is not None:
                self._save_cached_embeddings(
                    self.document_embeddings,
                    metadata,
                )

    @staticmethod
    def _canonical_json(value: Any) -> bytes:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def _fingerprint_corpus(cls, documents: list[dict]) -> str:
        return hashlib.sha256(cls._canonical_json(documents)).hexdigest()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _model_revision(self) -> str | None:
        revision = getattr(self.model, "model_revision", None)
        if revision:
            return str(revision)

        modules = getattr(self.model, "_modules", {})
        if hasattr(modules, "values"):
            for module in modules.values():
                auto_model = getattr(module, "auto_model", None)
                config = getattr(auto_model, "config", None)
                revision = getattr(config, "_commit_hash", None)
                if revision:
                    return str(revision)

        config = getattr(self.model, "config", None)
        revision = getattr(config, "_commit_hash", None)
        return str(revision) if revision else None

    def _max_sequence_length(self) -> int | None:
        max_sequence_length = getattr(self.model, "max_seq_length", None)
        if max_sequence_length is None:
            return None
        return int(max_sequence_length)

    def _cache_identity(self, corpus_sha256: str) -> dict:
        identity = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "corpus_sha256": corpus_sha256,
            "document_ids_sha256": hashlib.sha256(
                self._canonical_json(self.doc_ids)
            ).hexdigest(),
            "document_ids": self.doc_ids,
            "model_name": self.model_name,
            "model_revision": self._model_revision(),
            "normalization": self.normalization,
            "document_prefix": DOCUMENT_PREFIX,
            "max_sequence_length": self._max_sequence_length(),
            "embedding_dimension": EMBEDDING_DIMENSION,
            "embedding_dtype": "float32",
            "device": self.device,
        }
        cache_key = hashlib.sha256(
            self._canonical_json(identity)
        ).hexdigest()
        return {
            **identity,
            "cache_key": cache_key,
            "embedding_file": f"document_embeddings-{cache_key}.npy",
        }

    def _load_cached_embeddings(self, metadata: dict) -> np.ndarray | None:
        metadata_path = self.cache_dir / "metadata.json"
        if not metadata_path.exists():
            return None

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                cached_metadata = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            warnings.warn(
                f"Could not read dense embedding cache metadata "
                f"({error}); rebuilding cache.",
                RuntimeWarning,
            )
            return None

        if not isinstance(cached_metadata, dict):
            warnings.warn(
                "Dense embedding cache metadata is not a JSON object; "
                "rebuilding cache.",
                RuntimeWarning,
            )
            return None

        if any(
            cached_metadata.get(key) != value
            for key, value in metadata.items()
        ):
            return None

        embedding_path = self.cache_dir / metadata["embedding_file"]
        expected_embeddings_sha256 = cached_metadata.get(
            "embeddings_sha256"
        )
        if not isinstance(expected_embeddings_sha256, str):
            warnings.warn(
                "Dense embedding cache metadata has no embedding checksum; "
                "rebuilding cache.",
                RuntimeWarning,
            )
            return None

        try:
            if self._file_sha256(embedding_path) != expected_embeddings_sha256:
                warnings.warn(
                    "Dense embedding cache checksum mismatch; rebuilding "
                    "cache.",
                    RuntimeWarning,
                )
                return None

            embeddings = np.load(embedding_path, allow_pickle=False)
        except (OSError, ValueError, EOFError) as error:
            warnings.warn(
                f"Could not load dense embedding cache ({error}); "
                "rebuilding cache.",
                RuntimeWarning,
            )
            return None

        expected_shape = (len(self.doc_ids), EMBEDDING_DIMENSION)
        if embeddings.shape != expected_shape:
            warnings.warn(
                "Dense embedding cache has an invalid shape; rebuilding "
                "cache.",
                RuntimeWarning,
            )
            return None
        if embeddings.dtype != np.dtype("float32"):
            warnings.warn(
                "Dense embedding cache has an invalid dtype; rebuilding "
                "cache.",
                RuntimeWarning,
            )
            return None
        if not np.isfinite(embeddings).all():
            warnings.warn(
                "Dense embedding cache contains non-finite values; "
                "rebuilding cache.",
                RuntimeWarning,
            )
            return None

        return embeddings

    def _save_cached_embeddings(
        self,
        embeddings: np.ndarray,
        metadata: dict,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        embedding_path = self.cache_dir / metadata["embedding_file"]
        metadata_path = self.cache_dir / "metadata.json"
        temporary_paths = []

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.cache_dir,
                prefix=".document-embeddings-",
                suffix=".tmp",
                delete=False,
            ) as file:
                embedding_temp_path = Path(file.name)
                temporary_paths.append(embedding_temp_path)
                np.save(file, embeddings, allow_pickle=False)
                file.flush()
                os.fsync(file.fileno())

            cached_metadata = {
                **metadata,
                "embeddings_sha256": self._file_sha256(
                    embedding_temp_path
                ),
            }
            os.replace(embedding_temp_path, embedding_path)
            temporary_paths.remove(embedding_temp_path)

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.cache_dir,
                prefix=".dense-metadata-",
                suffix=".tmp",
                delete=False,
            ) as file:
                metadata_temp_path = Path(file.name)
                temporary_paths.append(metadata_temp_path)
                json.dump(
                    cached_metadata,
                    file,
                    ensure_ascii=False,
                    sort_keys=True,
                    indent=2,
                )
                file.flush()
                os.fsync(file.fileno())

            os.replace(metadata_temp_path, metadata_path)
            temporary_paths.remove(metadata_temp_path)
        finally:
            for temporary_path in temporary_paths:
                try:
                    temporary_path.unlink()
                except FileNotFoundError:
                    pass

    @staticmethod
    def _validate_batch_size(batch_size: int, name: str) -> None:
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or batch_size <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")

    def _encode(
        self,
        texts: list[str],
        batch_size: int,
        show_progress_bar: bool,
    ) -> np.ndarray:
        embeddings = np.asarray(
            self.model.encode(
                texts,
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=show_progress_bar,
            ),
            dtype=np.float32,
        )

        if embeddings.ndim != 2 or embeddings.shape != (
            len(texts),
            EMBEDDING_DIMENSION,
        ):
            raise ValueError(
                "The embedding model must return an array with shape "
                f"({len(texts)}, {EMBEDDING_DIMENSION}); "
                f"received {embeddings.shape}"
            )

        return embeddings

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise TypeError("top_k must be an integer")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Retrieve the top K documents for one query."""
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        return self.search_many([query], top_k=top_k)[0]

    def search_many(
        self,
        queries: Sequence[str],
        top_k: int = 10,
    ) -> list[list[dict]]:
        """Retrieve results in query batches without a full-corpus matrix."""
        self._validate_top_k(top_k)
        if isinstance(queries, (str, bytes)) or not isinstance(
            queries,
            Sequence,
        ):
            raise TypeError("queries must be a sequence of strings")

        results: list[list[dict]] = [[] for _ in queries]
        for start in range(0, len(queries), self.query_batch_size):
            query_batch = queries[start : start + self.query_batch_size]
            encoded_queries = []
            encoded_result_indices = []

            for offset, query in enumerate(query_batch):
                if not isinstance(query, str):
                    raise TypeError(
                        f"Query at index {start + offset} must be a string"
                    )

                normalized_query = normalize_arabic(
                    query,
                    mode=self.normalization,
                )
                if normalized_query.strip():
                    encoded_queries.append(f"query: {normalized_query}")
                    encoded_result_indices.append(start + offset)

            if not encoded_queries:
                continue

            query_embeddings = self._encode(
                encoded_queries,
                batch_size=self.query_batch_size,
                show_progress_bar=False,
            )
            similarities = query_embeddings @ self.document_embeddings.T
            result_count = min(top_k, len(self.doc_ids))

            for query_embedding_index, scores in enumerate(similarities):
                if result_count == len(scores):
                    ranked_indices = np.argsort(-scores, kind="stable")
                else:
                    candidates = np.argpartition(
                        scores,
                        len(scores) - result_count,
                    )[-result_count:]
                    ranked_indices = candidates[
                        np.argsort(-scores[candidates], kind="stable")
                    ]

                results[encoded_result_indices[query_embedding_index]] = [
                    {
                        "doc_id": self.doc_ids[int(index)],
                        "score": float(scores[index]),
                    }
                    for index in ranked_indices
                ]

        return results
