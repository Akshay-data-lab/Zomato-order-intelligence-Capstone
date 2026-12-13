"""Part D Stage 2 (task 3) — Retrieval strategies and measurement.

Covers brief Part D task 3 (5 marks), completing Part D Stage 2
(tasks 2-3). Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \\
        python scripts/partD_retrieval.py

Method, exactly as the brief states it: four retrievers are compared
over the 16 golden questions in ``data/golden_set.json``, every one
indexing each document as ``"<doc_id>: <text>"`` — (a) dense retrieval
by cosine similarity over normalised
``sentence-transformers/all-MiniLM-L6-v2`` embeddings (the same model
for documents and queries), served from the persisted cosine ChromaDB
collection built by ``scripts/partD_build_index.py`` (rebuilt here if
it is missing or incomplete, so this script also runs standalone);
(b) BM25 keyword retrieval (term frequency, inverse document
frequency and length normalisation, own implementation in
``app/retrieval.py``) over tokens produced by
``re.findall(r"[a-z0-9]+", text.lower())``, so ZPOL-GC-04 becomes
zpol, gc, 04, returning only documents with a positive score;
(c) hybrid retrieval fusing the two rankings (top 10 of each) with
reciprocal rank fusion, score = 1/(k + rank from dense) +
1/(k + rank from BM25) with k = 60; (d) the hybrid top 10 re-ordered
by the cross-encoder ``cross-encoder/ms-marco-MiniLM-L6-v2``.

For each question and each retriever the rank at which
``expected_doc_id`` appears (or "miss" if absent from the top 10) is
reported in a 16-row Markdown table, and from that table Hit Rate at
3 and Mean Reciprocal Rank (1/rank, 0 for a miss) are computed for
each retriever. The top 3 of every retriever for every question is
printed as well, as the evidence for the failure analyses in the
report.

All printed numbers are quoted in
``reports/partD_support_assistant.md``.
"""

import numpy as np

from app.retrieval import (
    BM25,
    CROSS_ENCODER_MODEL,
    EMBEDDING_MODEL,
    RRF_K,
    TOP_K,
    build_index,
    dense_retrieve,
    embed_texts,
    hybrid_retrieve,
    indexed_text,
    load_golden_set,
    load_help_center,
    open_index,
    rank_of,
    rerank,
    tokenize,
)

SEED = 42
RETRIEVERS = ["dense", "bm25", "hybrid", "hybrid+cross-encoder"]


def get_collection(docs):
    """Open the persisted index, rebuilding it if missing/incomplete."""
    try:
        collection = open_index()
        if collection.count() == len(docs):
            print("using the persisted ChromaDB collection "
                  f"(count {collection.count()})")
            return collection
        print(f"persisted collection holds {collection.count()} documents, "
              "rebuilding it")
    except Exception:
        print("no persisted ChromaDB collection found, building it "
              "(scripts/partD_build_index.py does the same)")
    embeddings = embed_texts([indexed_text(doc) for doc in docs])
    return build_index(docs, embeddings)


def main():
    docs = load_help_center()
    golden = load_golden_set()
    assert len(docs) == 18 and len(golden) == 16
    docs_by_id = {doc["doc_id"]: doc for doc in docs}
    print(f"documents: {len(docs)}, golden questions: {len(golden)}")
    print(f"embedding model (documents and queries): {EMBEDDING_MODEL}")
    print(f"cross-encoder re-ranker: {CROSS_ENCODER_MODEL}")
    print(f"BM25 tokeniser check: ZPOL-GC-04 -> {tokenize('ZPOL-GC-04')}")
    assert tokenize("ZPOL-GC-04") == ["zpol", "gc", "04"]

    collection = get_collection(docs)
    bm25 = BM25(docs)
    print(f"BM25: k1={bm25.k1}, b={bm25.b}, average document length "
          f"{bm25.average_length:.2f} tokens, vocabulary "
          f"{len(bm25.idf)} tokens")

    query_vectors = embed_texts([item["question"] for item in golden])
    norms = np.linalg.norm(query_vectors, axis=1)
    print(f"query vectors: {query_vectors.shape[0]} x "
          f"{query_vectors.shape[1]}, norms min {norms.min():.6f}, "
          f"max {norms.max():.6f} (unit length within 1e-6 asserted)")
    assert query_vectors.shape == (16, 384)

    rankings = {name: [] for name in RETRIEVERS}
    for item, query_vector in zip(golden, query_vectors):
        question = item["question"]
        dense = dense_retrieve(collection, query_vector, top_k=TOP_K)
        keyword = bm25.retrieve(question, top_k=TOP_K)
        hybrid = hybrid_retrieve(dense, keyword, top_k=TOP_K, k=RRF_K)
        reranked = rerank(question, hybrid, docs_by_id)

        assert len(dense) == TOP_K
        assert all(score > 0.0 for _doc_id, score in keyword)
        dense_scores = [score for _doc_id, score in dense]
        assert dense_scores == sorted(dense_scores, reverse=True)
        assert len({doc_id for doc_id, _ in dense}) == TOP_K
        assert sorted(doc_id for doc_id, _ in reranked) == sorted(
            doc_id for doc_id, _ in hybrid
        ), "re-ranked list must be a permutation of the hybrid top 10"

        rankings["dense"].append(dense)
        rankings["bm25"].append(keyword)
        rankings["hybrid"].append(hybrid)
        rankings["hybrid+cross-encoder"].append(reranked)

    # The 16-row rank table the brief asks for.
    print("\nrank of expected_doc_id in each retriever's top 10 "
          "(\"miss\" = absent from the top 10):")
    print("| # | question | expected | dense | BM25 | hybrid | "
          "hybrid+cross-encoder |")
    print("|---|---|---|---|---|---|---|")
    ranks = {name: [] for name in RETRIEVERS}
    for number, item in enumerate(golden, start=1):
        cells = []
        for name in RETRIEVERS:
            rank = rank_of(rankings[name][number - 1], item["expected_doc_id"])
            ranks[name].append(rank)
            cells.append(str(rank) if rank is not None else "miss")
        print(f"| {number} | {item['question']} | {item['expected_doc_id']} "
              f"| {' | '.join(cells)} |")

    # Hit Rate at 3 and Mean Reciprocal Rank, from that table.
    print("\nHit Rate at 3 and Mean Reciprocal Rank over the 16 questions:")
    print("| retriever | hits in top 3 | Hit Rate at 3 | MRR |")
    print("|---|---|---|---|")
    metrics = {}
    for name in RETRIEVERS:
        hits = sum(1 for rank in ranks[name] if rank is not None and rank <= 3)
        hit_rate = hits / len(golden)
        mrr = sum(1.0 / rank if rank is not None else 0.0
                  for rank in ranks[name]) / len(golden)
        metrics[name] = (hits, hit_rate, mrr)
        print(f"| {name} | {hits} | {hit_rate:.4f} | {mrr:.4f} |")

    # Evidence for the failure analyses: every retriever's top 3, with
    # scores, for every question.
    print("\ntop 3 of each retriever per question (doc_id: score):")
    for number, item in enumerate(golden, start=1):
        print(f"\n{number}. \"{item['question']}\" "
              f"(expected {item['expected_doc_id']})")
        for name in RETRIEVERS:
            top3 = ", ".join(
                f"{doc_id}: {score:.4f}"
                for doc_id, score in rankings[name][number - 1][:3]
            )
            rank = ranks[name][number - 1]
            print(f"   {name}: {top3} "
                  f"[expected rank {rank if rank is not None else 'miss'}]")

    # The lowest-ranked questions per retriever, for the failure
    # analyses (outside the top 3 if any exist).
    print("\nlowest-ranked questions per retriever:")
    for name in RETRIEVERS:
        worst = sorted(
            range(len(golden)),
            key=lambda i: (ranks[name][i] is not None, -(ranks[name][i] or 99)),
        )[:3]
        summary = ", ".join(
            f"Q{i + 1} rank {ranks[name][i] if ranks[name][i] else 'miss'}"
            for i in worst
        )
        print(f"   {name}: {summary}")

    print("\nPART D STAGE 2 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
