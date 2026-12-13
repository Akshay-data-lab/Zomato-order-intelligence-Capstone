"""Part D tasks 2-3 — retrieval index and retrieval strategies.

Free-path choices (declared in README.md and
reports/partD_support_assistant.md): everything runs locally on CPU
with free, open-source tools and no API key. Documents and queries are
embedded with the same sentence-embedding model,
``sentence-transformers/all-MiniLM-L6-v2`` (384-dimensional,
normalised embeddings), stored in a persisted ChromaDB collection
created with cosine distance, and the hybrid top 10 is re-ordered by
the free cross-encoder ``cross-encoder/ms-marco-MiniLM-L6-v2``. The
models are downloaded once from Hugging Face and then run offline.
BM25 and the recursive character splitter are short implementations
written here, as the brief's dependency table allows.

Every document is indexed as the string ``"<doc_id>: <text>"`` for
every retriever (and, in the next stage, for the similarity-threshold
guardrail), because customers quote policy identifiers such as
ZPOL-GC-04 and the identifier is part of what they search for.
"""

import json
import math
import re
from collections import Counter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
COLLECTION_NAME = "help_center_policies"
CHROMA_PATH = "chroma_store"
TOP_K = 10
RRF_K = 60

_embedding_model = None
_cross_encoder = None


def load_help_center(path="data/help_center.json"):
    """Load the 18 help-centre policy documents."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_golden_set(path="data/golden_set.json"):
    """Load the 16 golden questions with their expected doc ids."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def indexed_text(doc):
    """The string every retriever indexes: ``"<doc_id>: <text>"``."""
    return f"{doc['doc_id']}: {doc['text']}"


def category_of(doc_id):
    """The two category letters after ``ZPOL-`` (for example ``RF``)."""
    match = re.fullmatch(r"ZPOL-([A-Z]{2})-\d+", doc_id)
    assert match, f"unexpected doc_id format: {doc_id}"
    return match.group(1)


def recursive_character_split(text, chunk_size=300, separators=None):
    """Split text recursively on coarse-to-fine separators.

    A short implementation of the recursive character splitter idea:
    if the text already fits in ``chunk_size`` characters it is one
    chunk; otherwise split on the first separator that occurs
    (paragraph, line, sentence, word) and recurse on each piece,
    hard-slicing any piece with no separator left. No overlap is used.
    Every returned chunk is at most ``chunk_size`` characters.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]
    if len(text) <= chunk_size:
        return [text]
    separator, rest = separators[0], separators[1:]
    if separator == "":
        return [
            text[start:start + chunk_size]
            for start in range(0, len(text), chunk_size)
        ]
    if separator not in text:
        return recursive_character_split(text, chunk_size, rest)
    chunks = []
    for piece in text.split(separator):
        if not piece:
            continue
        chunks.extend(recursive_character_split(piece, chunk_size, rest))
    return chunks


def get_embedding_model():
    """Load (once) the sentence-embedding model used for all texts."""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def get_cross_encoder():
    """Load (once) the cross-encoder used to re-rank the hybrid top 10."""
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        _cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    return _cross_encoder


def embed_texts(texts):
    """Embed texts with normalised embeddings; assert unit length.

    The same model embeds documents and queries. Returns a float64
    NumPy array of shape (len(texts), dimension) and asserts every
    vector has unit length within 1e-6.
    """
    import numpy as np

    model = get_embedding_model()
    vectors = model.encode(
        list(texts), normalize_embeddings=True, show_progress_bar=False
    )
    vectors = np.asarray(vectors, dtype=np.float64)
    assert vectors.ndim == 2 and vectors.shape[0] == len(texts)
    norms = np.linalg.norm(vectors, axis=1)
    assert np.all(np.abs(norms - 1.0) <= 1e-6), (
        f"embedding norms are not unit length: {norms}"
    )
    return vectors


def build_index(docs, embeddings, path=CHROMA_PATH):
    """(Re)build the persisted ChromaDB cosine collection.

    The collection is created with cosine distance
    (``configuration={"hnsw": {"space": "cosine"}}``; Chroma's default
    is squared Euclidean, not cosine), each document stored as its
    ``"<doc_id>: <text>"`` string with metadata
    ``{"category": <the two letters after ZPOL->}``. Any previous
    collection of the same name is deleted first, so the rebuild is
    idempotent. Chroma returns a distance for a query, and for this
    cosine collection similarity = 1 - distance.
    """
    import chromadb

    client = chromadb.PersistentClient(path=path)
    existing = [collection.name for collection in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=[doc["doc_id"] for doc in docs],
        documents=[indexed_text(doc) for doc in docs],
        embeddings=[vector.tolist() for vector in embeddings],
        metadatas=[{"category": category_of(doc["doc_id"])} for doc in docs],
    )
    return collection


def open_index(path=CHROMA_PATH):
    """Open the persisted collection built by ``build_index``."""
    import chromadb

    client = chromadb.PersistentClient(path=path)
    return client.get_collection(COLLECTION_NAME)


def dense_retrieve(collection, query_vector, top_k=TOP_K, category=None):
    """Dense retrieval by cosine similarity through the Chroma store.

    Returns a list of (doc_id, similarity) pairs, best first, where
    similarity = 1 - distance for the cosine collection. When
    ``category`` is given the query is restricted by metadata to that
    category (for example only refund policies, ``"RF"``).
    """
    kwargs = {}
    if category is not None:
        kwargs["where"] = {"category": category}
    result = collection.query(
        query_embeddings=[query_vector.tolist()], n_results=top_k, **kwargs
    )
    return [
        (doc_id, 1.0 - distance)
        for doc_id, distance in zip(result["ids"][0], result["distances"][0])
    ]


def tokenize(text):
    """Tokens split on anything other than letters and digits.

    ``re.findall(r"[a-z0-9]+", text.lower())``, so ZPOL-GC-04 becomes
    zpol, gc, 04; a whitespace split would keep it as one token that
    no query matches.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """BM25 keyword retrieval, implemented from the definition.

    Score for a document is the sum over distinct query tokens of
    idf(token) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)),
    combining term frequency, inverse document frequency
    idf = ln(1 + (N - df + 0.5) / (df + 0.5)) and length
    normalisation, with the standard k1 = 1.5 and b = 0.75. Only
    documents with a positive score are returned.
    """

    def __init__(self, docs, k1=1.5, b=0.75):
        self.doc_ids = [doc["doc_id"] for doc in docs]
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(indexed_text(doc))) for doc in docs]
        self.doc_lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.doc_lengths) / len(self.doc_lengths)
        document_frequency = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        total = len(docs)
        self.idf = {
            token: math.log(1.0 + (total - df + 0.5) / (df + 0.5))
            for token, df in document_frequency.items()
        }

    def retrieve(self, query, top_k=TOP_K):
        """Return [(doc_id, score), ...] with positive scores, best first.

        Ties are broken by the smaller doc_id so the ranking is
        deterministic.
        """
        scored = []
        query_tokens = set(tokenize(query))
        for doc_id, counts, length in zip(
            self.doc_ids, self.term_counts, self.doc_lengths
        ):
            score = 0.0
            for token in query_tokens:
                tf = counts.get(token, 0)
                if tf == 0:
                    continue
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * length / self.average_length
                )
                score += self.idf[token] * tf * (self.k1 + 1.0) / denominator
            if score > 0.0:
                scored.append((doc_id, score))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:top_k]


def hybrid_retrieve(dense_ranking, bm25_ranking, top_k=TOP_K, k=RRF_K):
    """Fuse the dense and BM25 top-10 rankings by reciprocal rank fusion.

    score = 1 / (k + rank from dense) + 1 / (k + rank from BM25) with
    k = 60 and ranks starting at 1; a document absent from a ranking
    contributes nothing from that ranking. Ties are broken by the
    smaller doc_id. Returns [(doc_id, fused_score), ...], best first.
    """
    scores = {}
    for ranking in (dense_ranking, bm25_ranking):
        for rank, (doc_id, _score) in enumerate(ranking[:top_k], start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused[:top_k]


def rerank(question, ranking, docs_by_id):
    """Re-order a ranking's documents with the cross-encoder.

    Each (question, "<doc_id>: <text>") pair is scored jointly by the
    cross-encoder; the documents are returned best first as
    [(doc_id, cross_encoder_score), ...], ties broken by the smaller
    doc_id. The output is a permutation of the input ranking.
    """
    pairs = [
        (question, indexed_text(docs_by_id[doc_id])) for doc_id, _ in ranking
    ]
    scores = get_cross_encoder().predict(pairs, show_progress_bar=False)
    reranked = [
        (doc_id, float(score))
        for (doc_id, _), score in zip(ranking, scores)
    ]
    reranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return reranked


def rank_of(ranking, expected_doc_id):
    """1-based rank of the expected doc in a ranking, or None (a miss)."""
    for rank, (doc_id, _score) in enumerate(ranking, start=1):
        if doc_id == expected_doc_id:
            return rank
    return None
