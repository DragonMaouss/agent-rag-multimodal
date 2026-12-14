import logging
from typing import Dict, List, Optional
from langchain_core.documents import Document
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from qdrant_client.http import models as qdrant_models

logger = logging.getLogger(__name__)

class HybridRetrieverBuilder:
    def __init__(self, config, indexer):
        self.config = config
        self.indexer = indexer
        self.reranker_model = HuggingFaceCrossEncoder(model_name=self.config.reranker_model)
        self._bm25_cache: Dict[tuple, BM25Retriever] = {}
        self.top_n = 5
        self.min_rerank_score = -2.5  # Seuil logit BAAI/bge-reranker-base pour filtrer le bruit
        self.compressor = CrossEncoderReranker(model=self.reranker_model, top_n=self.top_n)
        
    def invalidate_cache(self):
        self._bm25_cache.clear()

    def _deduplicate_docs(self, docs: List[Document]) -> List[Document]:
        seen = set()
        unique_docs = []
        for doc in docs:
            key = (doc.metadata.get("source"), doc.page_content.strip())
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)
        return unique_docs

    def retrieve_and_rerank(self, query: str, user_roles: Optional[List[str]] = None) -> List[Document]:
        roles = user_roles or ["public"]
        roles_key = tuple(sorted(set(roles)))

        qdrant_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="metadata.access_roles",
                    match=qdrant_models.MatchAny(any=roles),
                )
            ]
        )

        vectorstore_retriever = self.indexer.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 15, "filter": qdrant_filter},
        )

        if roles_key not in self._bm25_cache:
            corpus_docs = self.indexer.get_all_corpus_documents()
            allowed_corpus = [
                d for d in corpus_docs
                if any(role in d.metadata.get("access_roles", ["public"]) for role in roles)
            ]
            if allowed_corpus:
                bm25 = BM25Retriever.from_documents(
                    allowed_corpus,
                )
                bm25.k = 15
                self._bm25_cache[roles_key] = bm25

        bm25_retriever = self._bm25_cache.get(roles_key)
        if bm25_retriever:
            ensemble = EnsembleRetriever(
                retrievers=[vectorstore_retriever, bm25_retriever],
                weights=[0.5, 0.5],
            )
            candidates = ensemble.invoke(query)
        else:
            candidates = vectorstore_retriever.invoke(query)

        candidates = self._deduplicate_docs(candidates)
        if not candidates:
            return []

        # Scoring Cross-Encoder explicite avec filtrage de pertinence
        pairs = [(query, doc.page_content) for doc in candidates]
        scores = self.reranker_model.score(pairs)
        scored_docs = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        filtered_docs = []
        source_counts: Dict[str, int] = {}
        for doc, score in scored_docs:
            if float(score) < self.min_rerank_score:
                continue
            src = doc.metadata.get("source", "unknown")
            if source_counts.get(src, 0) >= 3:
                continue
            source_counts[src] = source_counts.get(src, 0) + 1
            doc.metadata["rerank_score"] = round(float(score), 4)
            filtered_docs.append(doc)
            if len(filtered_docs) >= self.top_n:
                break

        return filtered_docs
    
    def build(self, user_roles: Optional[List[str]] = None) -> ContextualCompressionRetriever:        
        """
        Construit un retriever avec recherche hybride (vector/semantic) -> Reranker (cross encoder)
        """
        roles = user_roles or ["public"]
        logger.info("Construction du Retriever Hybride RBAC pour les rôles : %s", roles)

        # 1. Filtre Qdrant selon les privilèges RBAC
        qdrant_filter = qdrant_models.Filter(
            must=[
                qdrant_models.FieldCondition(
                    key="metadata.access_roles",
                    match=qdrant_models.MatchAny(any=roles)
                )
            ]
        )

        # 2. Retriever Vectoriel filtré par les rôles
        logger.info("Initialisation du Retriever Hybride + BGE CrossEncoder...")
        vectorstore_retriever = self.indexer.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 15, "filter": qdrant_filter}
        )

        # 3. Retriever BM25 filtré par rôles
        corpus_docs = self.indexer.get_all_corpus_documents()
        allowed_corpus = [
            d for d in corpus_docs
            if any(role in d.metadata.get("access_roles", ["public"]) for role in roles)
        ]

        if allowed_corpus:
            bm25_retriever = BM25Retriever.from_documents(allowed_corpus)
            bm25_retriever.k = 15
            # Ensemble retriever (50/50)
            ensemble_retriever = EnsembleRetriever(
                retrievers=[vectorstore_retriever, bm25_retriever],
                weights=[0.5, 0.5]
            )
        else:
            ensemble_retriever = vectorstore_retriever

        # 4. Retriever final avec Re-ranker
        return ContextualCompressionRetriever(
            base_compressor=self.compressor,
            base_retriever=ensemble_retriever
        )