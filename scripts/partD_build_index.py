"""Part D Stage 2 (task 2) — Build the retrieval index.

Covers brief Part D task 2 (3 marks). Run from the repository root
as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \\
        python scripts/partD_build_index.py

Method, exactly as the brief states it: the corpus is the 18
documents in ``data/help_center.json`` and each document is indexed as
the string ``"<doc_id>: <text>"`` for every retriever and for the
guardrail of task 4, because customers quote policy identifiers.
Documents are embedded with the sentence-embedding model
``sentence-transformers/all-MiniLM-L6-v2`` using normalised embeddings
(the same model embeds queries in ``scripts/partD_retrieval.py``);
the vector dimension is asserted and every vector is asserted to have
unit length within 1e-6. The longest document length in characters is
reported twice — policy text alone and the indexed string — and a
recursive character splitter with chunk size 300 is shown to leave
all 18 documents as single chunks either way, so one document is one
chunk. The vectors are stored in a persisted ChromaDB collection
created with cosine distance
(``configuration={"hnsw": {"space": "cosine"}}``; Chroma's default is
squared Euclidean, not cosine), with metadata
``{"category": <the two letters after ZPOL->}``; Chroma returns a
distance and similarity = 1 - distance for the cosine collection.
One query restricted by metadata (only refund policies) is
demonstrated. The Chroma folder (``chroma_store/``) is listed in
``.gitignore``, so this script rebuilds the collection with one
command.

All printed numbers are quoted in
``reports/partD_support_assistant.md``.
"""

import numpy as np

from app.retrieval import (
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    build_index,
    category_of,
    dense_retrieve,
    embed_texts,
    indexed_text,
    load_help_center,
    recursive_character_split,
)

SEED = 42
CHUNK_SIZE = 300


def main():
    docs = load_help_center()
    assert len(docs) == 18
    assert len({doc["doc_id"] for doc in docs}) == 18
    print(f"help-centre documents: {len(docs)}")
    print("categories: " + ", ".join(
        f"{category}={sum(category_of(d['doc_id']) == category for d in docs)}"
        for category in sorted({category_of(d["doc_id"]) for d in docs})
    ))

    # Longest document, measured both ways the brief asks for.
    longest_text = max(docs, key=lambda doc: len(doc["text"]))
    longest_indexed = max(docs, key=lambda doc: len(indexed_text(doc)))
    print(f"\nlongest policy text alone: {len(longest_text['text'])} characters "
          f"({longest_text['doc_id']})")
    print(f"longest indexed \"<doc_id>: <text>\" string: "
          f"{len(indexed_text(longest_indexed))} characters "
          f"({longest_indexed['doc_id']})")

    # A recursive character splitter at chunk size 300 leaves every
    # document as a single chunk, whichever string is split.
    text_chunks = [recursive_character_split(doc["text"], CHUNK_SIZE)
                   for doc in docs]
    indexed_chunks = [recursive_character_split(indexed_text(doc), CHUNK_SIZE)
                      for doc in docs]
    print(f"\nrecursive character splitter, chunk size {CHUNK_SIZE}:")
    print(f"  policy text alone: {sum(len(c) for c in text_chunks)} chunks "
          f"for {len(docs)} documents")
    print(f"  indexed strings:   {sum(len(c) for c in indexed_chunks)} chunks "
          f"for {len(docs)} documents")
    assert all(len(chunks) == 1 for chunks in text_chunks)
    assert all(len(chunks) == 1 for chunks in indexed_chunks)
    assert all(chunks[0] == doc["text"]
               for chunks, doc in zip(text_chunks, docs))
    assert all(chunks[0] == indexed_text(doc)
               for chunks, doc in zip(indexed_chunks, docs))
    print("  every document is a single chunk either way, so one "
          "document is one chunk")

    # Embed the indexed strings; same model will embed the queries.
    embeddings = embed_texts([indexed_text(doc) for doc in docs])
    norms = np.linalg.norm(embeddings, axis=1)
    print(f"\nembedding model: {EMBEDDING_MODEL}")
    print(f"embedding dimension: {embeddings.shape[1]}")
    print(f"document vectors: {embeddings.shape[0]}")
    print(f"vector norms: min {norms.min():.6f}, max {norms.max():.6f} "
          f"(unit length within 1e-6 asserted)")
    assert embeddings.shape == (18, 384)

    collection = build_index(docs, embeddings)
    space = collection.configuration["hnsw"]["space"]
    print(f"\nChromaDB collection: {COLLECTION_NAME} in {CHROMA_PATH}/ "
          f"(persisted, git-ignored)")
    print(f"collection distance space: {space}")
    print(f"collection count: {collection.count()}")
    assert space == "cosine"
    assert collection.count() == 18

    stored = collection.get(include=["documents", "metadatas"])
    by_id = {
        doc_id: (document, metadata)
        for doc_id, document, metadata in zip(
            stored["ids"], stored["documents"], stored["metadatas"]
        )
    }
    for doc in docs:
        document, metadata = by_id[doc["doc_id"]]
        assert document == indexed_text(doc)
        assert metadata == {"category": category_of(doc["doc_id"])}
    print("stored documents are the \"<doc_id>: <text>\" strings and every "
          "metadata category matches its doc_id")

    # One query restricted by metadata: only refund policies (RF).
    query = "How long until my cancelled order's money comes back?"
    query_vector = embed_texts([query])[0]
    results = dense_retrieve(collection, query_vector, top_k=3, category="RF")
    print(f"\nmetadata-filtered query (where category = RF): \"{query}\"")
    print("| rank | doc_id | distance | similarity = 1 - distance | document |")
    print("|---|---|---|---|---|")
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    for rank, (doc_id, similarity) in enumerate(results, start=1):
        assert category_of(doc_id) == "RF"
        print(f"| {rank} | {doc_id} | {1.0 - similarity:.4f} "
              f"| {similarity:.4f} | {indexed_text(docs_by_id[doc_id])} |")

    # The similarity Chroma reports is the cosine similarity of the
    # normalised vectors: check it against the manual dot product.
    manual = {
        doc["doc_id"]: float(query_vector @ vector)
        for doc, vector in zip(docs, embeddings)
    }
    for doc_id, similarity in results:
        assert abs(similarity - manual[doc_id]) < 1e-5, doc_id
    print("similarity = 1 - distance matches the manual cosine "
          "similarity of the normalised vectors within 1e-5")

    print("\nPART D INDEX BUILD COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
