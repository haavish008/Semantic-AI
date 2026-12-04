
import copy
import hashlib
import json
import threading
from pathlib import Path
from typing import Any, Callable

import faiss
import numpy as np

from src.embeddings.embedding_service import EmbeddingService
from src.vector_store.faiss_store import FAISSVectorStore
from src.retrieval.hybrid_search import HybridSearch
from src.reranking.reranker import DocumentReranker
from src.rag.rag_service import RAGService
from src.rag.query_rewriter import QueryRewriter


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_DIR = PROJECT_ROOT / "storage" / "embeddings" / "bge"
INDEX_DIR = PROJECT_ROOT / "storage" / "faiss" / "bge"


class SemanticAIEngine:
    """
    Central service coordinating:

    - BGE embeddings
    - FAISS vector search
    - BM25 keyword retrieval
    - Reciprocal Rank Fusion
    - Query rewriting
    - Multi-query retrieval
    - Chunk deduplication
    - Cross-encoder reranking
    - Relevance filtering
    - Llama 3.2 RAG generation
    - Incremental document indexing
    - Transactional document deletion
    """

    MIN_RERANKER_SCORE = 0.01

    def __init__(self):

        metadata_file = MODEL_DIR / "metadata.json"
        index_file = INDEX_DIR / "bge.index"

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Embedding metadata not found: {metadata_file}"
            )

        if not index_file.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {index_file}"
            )

        saved_data = json.loads(
            metadata_file.read_text(encoding="utf-8")
        )

        self.chunks: list[dict[str, Any]] = saved_data["chunks"]

        if not self.chunks:
            raise ValueError("No document chunks are available.")

        self._lock = threading.RLock()

        print("Initializing FAISS...")

        self.vector_store = FAISSVectorStore.load(INDEX_DIR)

        if self.vector_store.total_vectors != len(self.chunks):
            raise ValueError(
                "Embedding metadata and FAISS index counts differ."
            )

        print("Initializing BGE embeddings...")

        self.embedding_service = EmbeddingService(
            model_name="bge",
            batch_size=1,
        )

        print("Initializing hybrid retrieval...")

        self.hybrid = HybridSearch(
            chunks=self.chunks,
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
        )

        print("Initializing cross-encoder...")

        self.reranker = DocumentReranker(batch_size=8)

        print("Initializing Llama 3.2 RAG generator...")

        self.rag = RAGService(
            model_name="llama3.2:3b"
        )

        print("Initializing Llama 3.2 query rewriter...")

        self.query_rewriter = QueryRewriter(
            model_name="llama3.2:3b",
            max_variations=2,
        )

        print("SemanticAI engine initialized.")

    # --------------------------------------------------
    # MULTI-QUERY RETRIEVAL
    # --------------------------------------------------

    def multi_query_retrieve(
        self,
        query: str,
        candidate_k: int = 10,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if candidate_k <= 0:
            raise ValueError("candidate_k must be positive.")

        queries = self.query_rewriter.rewrite(query)

        if not queries:
            queries = [query]

        queries = list(dict.fromkeys([query, *queries]))

        print(f"Multi-query retrieval: {len(queries)} queries")

        fused_scores: dict[str, float] = {}
        details: dict[str, dict[str, Any]] = {}

        for rewritten_query in queries:

            results = self.hybrid.search(
                query=rewritten_query,
                top_k=candidate_k,
                candidate_k=candidate_k,
            )

            for rank, result in enumerate(results, start=1):

                chunk_id = result["chunk_id"]

                fused_scores[chunk_id] = (
                    fused_scores.get(chunk_id, 0.0)
                    + 1.0 / (60 + rank)
                )

                if chunk_id not in details:
                    details[chunk_id] = result.copy()

        ranked_ids = sorted(
            fused_scores,
            key=lambda chunk_id: fused_scores[chunk_id],
            reverse=True,
        )

        candidates = []
        seen_content_hashes = set()

        for chunk_id in ranked_ids:

            item = details[chunk_id].copy()
            item["multi_query_score"] = fused_scores[chunk_id]

            metadata = item.get("metadata", {})

            if not isinstance(metadata, dict):
                metadata = {}

            raw_text = metadata.get(
                "text",
                item.get("text", ""),
            )

            normalized_text = " ".join(
                str(raw_text).casefold().split()
            )

            if normalized_text:

                content_hash = hashlib.sha256(
                    normalized_text.encode("utf-8")
                ).hexdigest()

                if content_hash in seen_content_hashes:
                    continue

                seen_content_hashes.add(content_hash)

            candidates.append(item)

        print(
            f"Duplicate filtering: "
            f"{len(ranked_ids)} -> {len(candidates)} unique chunks."
        )

        print(
            f"Multi-query retrieval returned "
            f"{len(candidates)} unique chunks."
        )

        return candidates

    # --------------------------------------------------
    # SEARCH
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        with self._lock:

            candidates = self.multi_query_retrieve(
                query=query,
                candidate_k=10,
            )

            ranked = self.reranker.rerank(
                query=query,
                candidates=candidates,
                top_k=top_k,
            )

            return ranked

    # --------------------------------------------------
    # RELEVANCE FILTERING
    # --------------------------------------------------

    @staticmethod
    def filter_relevant_sources(
        sources: list[dict[str, Any]],
        min_score: float = 0.01,
    ) -> list[dict[str, Any]]:

        if not sources:
            return []

        relevant_sources = []

        for source in sources:

            score = source.get("reranker_score")

            if score is None:
                relevant_sources.append(source)
                continue

            try:
                score = float(score)

            except (TypeError, ValueError):
                relevant_sources.append(source)
                continue

            if not np.isfinite(score):
                relevant_sources.append(source)
                continue

            if score >= min_score:
                relevant_sources.append(source)

        if not relevant_sources and sources:

            print(
                "Relevance filtering removed all sources. "
                "Retaining the highest-ranked source as fallback."
            )

            relevant_sources = [sources[0]]

        print(
            f"Relevance filtering: "
            f"{len(sources)} -> {len(relevant_sources)} sources."
        )

        return relevant_sources

    # --------------------------------------------------
    # RAG QUESTION ANSWERING
    # --------------------------------------------------

    def ask(
        self,
        question: str,
        top_k: int = 3,
    ) -> dict[str, Any]:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        with self._lock:

            candidates = self.multi_query_retrieve(
                query=question,
                candidate_k=10,
            )

            ranked = self.reranker.rerank(
                query=question,
                candidates=candidates,
                top_k=top_k,
            )

            relevant_sources = self.filter_relevant_sources(
                sources=ranked,
                min_score=self.MIN_RERANKER_SCORE,
            )

            print(
                f"Sending {len(relevant_sources)} relevant sources "
                "to the RAG generator."
            )

            return self.rag.generate_answer(
                query=question,
                sources=relevant_sources,
            )

    # --------------------------------------------------
    # ROLLBACK HELPER
    # --------------------------------------------------

    @staticmethod
    def _restore_file(
        path: Path,
        previous_content: bytes | None,
    ) -> None:

        if previous_content is None:

            if path.exists():
                path.unlink()

            return

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_name(
            path.name + ".rollback.tmp"
        )

        temporary_path.write_bytes(previous_content)
        temporary_path.replace(path)

    # --------------------------------------------------
    # TRANSACTIONAL PERSISTENCE
    # --------------------------------------------------

    def _persist_candidate(
        self,
        candidate_chunks: list[dict[str, Any]],
        candidate_store: FAISSVectorStore,
        before_commit: Callable[[], Any] | None = None,
    ) -> None:
        """
        Persist candidate FAISS index and embedding metadata.

        If persistence or the database callback fails,
        restore all previously persisted files.
        """

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

        metadata_file = MODEL_DIR / "metadata.json"
        index_file = INDEX_DIR / "bge.index"
        index_metadata_file = INDEX_DIR / "index_metadata.json"

        files_to_backup = [
            metadata_file,
            index_file,
            index_metadata_file,
        ]

        previous_files = {
            path: path.read_bytes() if path.exists() else None
            for path in files_to_backup
        }

        temporary_metadata_file = MODEL_DIR / "metadata.tmp"

        metadata = {
            "model_key": "bge",
            "model_id": self.embedding_service.model_id,
            "dimension": self.embedding_service.dimension,
            "device": self.embedding_service.device,
            "chunks": candidate_chunks,
        }

        try:

            candidate_store.save(INDEX_DIR)

            temporary_metadata_file.write_text(
                json.dumps(
                    metadata,
                    indent=4,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            temporary_metadata_file.replace(metadata_file)

            if before_commit is not None:
                before_commit()

        except Exception as original_error:

            rollback_errors = []

            for path, previous_content in previous_files.items():

                try:
                    self._restore_file(
                        path,
                        previous_content,
                    )

                except Exception as rollback_error:

                    rollback_errors.append(
                        f"{path}: {rollback_error}"
                    )

            if temporary_metadata_file.exists():

                try:
                    temporary_metadata_file.unlink()

                except OSError as cleanup_error:

                    rollback_errors.append(
                        f"{temporary_metadata_file}: {cleanup_error}"
                    )

            if rollback_errors:

                raise RuntimeError(
                    "Operation failed and file rollback was incomplete: "
                    + "; ".join(rollback_errors)
                ) from original_error

            raise

    # --------------------------------------------------
    # INCREMENTAL DOCUMENT INDEXING
    # --------------------------------------------------

    def add_documents(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
        before_commit: Callable[[], Any] | None = None,
    ) -> int:
        """
        Incrementally add document chunks.

        Optional before_commit callback can insert the document
        record into SQLite before the new index state is committed.
        """

        if not chunks:
            raise ValueError("No document chunks supplied.")

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if embeddings.ndim != 2:
            raise ValueError(
                "Embeddings must be a two-dimensional array."
            )

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Chunk and embedding counts do not match."
            )

        if not np.isfinite(embeddings).all():
            raise ValueError(
                "Embeddings contain invalid numeric values."
            )

        if embeddings.shape[1] != self.vector_store.dimension:
            raise ValueError(
                "Embedding dimension does not match FAISS index."
            )

        if not all(
            isinstance(chunk, dict)
            and isinstance(chunk.get("text"), str)
            and chunk["text"].strip()
            and chunk.get("document_id")
            and chunk.get("chunk_id")
            for chunk in chunks
        ):
            raise ValueError("Invalid chunk metadata.")

        incoming_ids = [
            chunk["chunk_id"]
            for chunk in chunks
        ]

        if len(set(incoming_ids)) != len(incoming_ids):
            raise ValueError("Duplicate chunk IDs detected.")

        with self._lock:

            existing_ids = {
                chunk["chunk_id"]
                for chunk in self.chunks
            }

            if existing_ids.intersection(incoming_ids):
                raise ValueError(
                    "Some chunks are already indexed."
                )

            print(
                f"Preparing to index {len(chunks)} new chunks..."
            )

            candidate_chunks = copy.deepcopy(self.chunks)
            candidate_new_chunks = copy.deepcopy(chunks)

            candidate_chunks.extend(candidate_new_chunks)

            candidate_store = FAISSVectorStore(
                dimension=self.vector_store.dimension
            )

            candidate_store.index = faiss.clone_index(
                self.vector_store.index
            )

            candidate_store.metadata = copy.deepcopy(
                self.vector_store.metadata
            )

            candidate_store.add(
                embeddings,
                candidate_new_chunks,
            )

            candidate_hybrid = HybridSearch(
                chunks=candidate_chunks,
                vector_store=candidate_store,
                embedding_service=self.embedding_service,
            )

            # Persist candidate state and perform optional DB insert.
            self._persist_candidate(
                candidate_chunks=candidate_chunks,
                candidate_store=candidate_store,
                before_commit=before_commit,
            )

            # Commit in-memory state only after persistence succeeds.
            self.vector_store = candidate_store
            self.chunks = candidate_chunks
            self.hybrid = candidate_hybrid

            print(
                f"Successfully indexed {len(chunks)} chunks."
            )

            print(
                f"Total indexed chunks: {len(self.chunks)}"
            )

            return len(chunks)

    # --------------------------------------------------
    # DOCUMENT DELETION
    # --------------------------------------------------

    def delete_document(
        self,
        document_id: str,
        before_commit: Callable[[], Any] | None = None,
    ) -> dict[str, int]:
        """
        Delete a document from FAISS and embedding metadata.

        Reconstructs retained vectors from the existing index,
        rebuilds the candidate FAISS index, and persists the result.

        The optional callback performs the corresponding database
        deletion before the new index state is committed.
        """

        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Invalid document ID.")

        with self._lock:

            # 1. Find chunks belonging to the document.
            removed_chunks = [
                chunk
                for chunk in self.chunks
                if str(chunk.get("document_id")) == str(document_id)
            ]

            if not removed_chunks:
                raise ValueError(
                    f"Document {document_id} not found in the index."
                )

            # 2. Prepare retained chunks.
            candidate_chunks = [
                copy.deepcopy(chunk)
                for chunk in self.chunks
                if str(chunk.get("document_id")) != str(document_id)
            ]

            if not candidate_chunks:
                raise ValueError(
                    "Cannot delete the last indexed document. "
                    "At least one document must remain."
                )

            # 3. Verify vector and metadata alignment.
            if (
                self.vector_store.total_vectors != len(self.chunks)
                or len(self.vector_store.metadata) != len(self.chunks)
            ):
                raise ValueError(
                    "FAISS index and chunk metadata are inconsistent."
                )

            for position, chunk in enumerate(self.chunks):

                indexed_chunk_id = self.vector_store.metadata[position].get(
                    "chunk_id"
                )

                if indexed_chunk_id != chunk.get("chunk_id"):
                    raise ValueError(
                        "FAISS vector metadata order does not match "
                        "the embedding metadata."
                    )

            # 4. Reconstruct vectors for retained chunks.
            retained_vectors = []
            retained_metadata = []

            for position, chunk in enumerate(self.chunks):

                if str(chunk.get("document_id")) == str(document_id):
                    continue

                vector = self.vector_store.index.reconstruct(position)

                retained_vectors.append(
                    np.asarray(vector, dtype=np.float32)
                )

                retained_metadata.append(
                    copy.deepcopy(self.vector_store.metadata[position])
                )

            if len(retained_vectors) != len(candidate_chunks):
                raise ValueError(
                    "Retained vector and chunk counts do not match."
                )

            # 5. Build a new candidate FAISS index.
            candidate_store = FAISSVectorStore(
                dimension=self.vector_store.dimension
            )

            candidate_store.build(
                np.vstack(retained_vectors).astype(np.float32),
                retained_metadata,
            )

            # 6. Rebuild BM25 and hybrid retrieval.
            candidate_hybrid = HybridSearch(
                chunks=candidate_chunks,
                vector_store=candidate_store,
                embedding_service=self.embedding_service,
            )

            # 7. Persist candidate state and perform DB deletion.
            self._persist_candidate(
                candidate_chunks=candidate_chunks,
                candidate_store=candidate_store,
                before_commit=before_commit,
            )

            # 8. Commit in-memory state only after success.
            self.chunks = candidate_chunks
            self.vector_store = candidate_store
            self.hybrid = candidate_hybrid

            print(
                f"Deleted document {document_id}: "
                f"{len(removed_chunks)} chunks removed."
            )

            print(
                f"Remaining chunks: {len(self.chunks)}"
            )

            return {
                "deleted_chunks": len(removed_chunks),
                "remaining_chunks": len(self.chunks),
                "remaining_vectors": self.vector_store.total_vectors,
            }
