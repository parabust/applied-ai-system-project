"""
retriever.py
TF-IDF cosine-similarity retrieval over the JSON knowledge base.
No external model downloads required — sklearn handles everything locally.
"""

import logging
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from rag.knowledge_base import load_db

logger = logging.getLogger(__name__)


def retrieve(query: str, n_results: int = 3) -> list[str]:
    """
    Return the top-n most relevant document strings for a given query.

    Steps:
      1. Load all documents from the knowledge base.
      2. Fit a TF-IDF matrix over documents + query.
      3. Compute cosine similarity between the query vector and every doc.
      4. Return the top-n docs with similarity > 0, ranked by relevance.
    """
    docs = load_db()
    if not docs:
        logger.warning("retrieve called but knowledge base is empty.")
        return []

    contents = [d["content"] for d in docs]

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(contents + [query])

    doc_vecs = tfidf_matrix[:-1]
    query_vec = tfidf_matrix[-1]

    similarities = cosine_similarity(query_vec, doc_vecs)[0]
    ranked_indices = np.argsort(similarities)[::-1][:n_results]

    results = [contents[i] for i in ranked_indices if similarities[i] > 0.0]
    logger.info(
        "retrieve | query=%r | kb_size=%d | returned=%d | top_score=%.3f",
        query,
        len(docs),
        len(results),
        float(similarities[ranked_indices[0]]) if len(ranked_indices) else 0.0,
    )
    return results
