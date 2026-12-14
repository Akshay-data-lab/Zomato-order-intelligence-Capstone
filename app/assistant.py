"""Part D task 4 — grounded answers with a similarity-threshold guardrail.

Free-path choice (declared in README.md and
reports/partD_support_assistant.md): no local language model is used
for answer generation and no language-model weights were downloaded
for it. As the brief's dependency table allows, generation is a
declared deterministic stub: it returns the top retrieved policy text
verbatim. The augmented prompt in ``prompts/rag_answer.txt`` is still
built exactly as a local model would receive it (role, the grounding
instruction, the retrieved context and the question), so a real model
could be dropped in behind the same ``answer(question)`` signature.

Retrieval uses the best retriever from task 3: hybrid reciprocal-rank
fusion (k = 60) of dense and BM25 top-10 rankings, re-ordered by the
cross-encoder (Hit Rate at 3 0.8750, MRR 0.8620 on the 16 golden
questions, against 0.8750 / 0.7432 for hybrid alone).

Guardrail: if the top dense cosine similarity (1 - distance from the
cosine ChromaDB collection, over the "<doc_id>: <text>" strings) is
below ``SIMILARITY_THRESHOLD``, ``answer`` returns ``REFUSAL``
exactly, without generating. The threshold value 0.30 was chosen by
the sweep in ``scripts/partD_assistant.py``: over 0.25, 0.30, 0.35,
0.40, 0.45, 0.50 it gives the highest combined correct-behaviour
rate, (golden answered + out-of-scope refused) / 24, with ties
broken towards the lower threshold.
"""

from app.retrieval import (
    BM25,
    RRF_K,
    TOP_K,
    build_index,
    dense_retrieve,
    embed_texts,
    hybrid_retrieve,
    indexed_text,
    load_help_center,
    open_index,
    rerank,
)

SIMILARITY_THRESHOLD = 0.30
REFUSAL = "I don't have information about that. Please contact support."
PROMPT_PATH = "prompts/rag_answer.txt"
CONTEXT_DOCS = 3

_state = {}


def _load_state():
    """Load (once) the corpus, the persisted index and the BM25 index."""
    if not _state:
        docs = load_help_center()
        try:
            collection = open_index()
            if collection.count() != len(docs):
                raise ValueError("persisted collection is incomplete")
        except Exception:
            embeddings = embed_texts([indexed_text(doc) for doc in docs])
            collection = build_index(docs, embeddings)
        _state["docs"] = docs
        _state["docs_by_id"] = {doc["doc_id"]: doc for doc in docs}
        _state["collection"] = collection
        _state["bm25"] = BM25(docs)
    return _state


def build_prompt(question, context_docs):
    """Fill prompts/rag_answer.txt with the retrieved context."""
    with open(PROMPT_PATH, encoding="utf-8") as handle:
        template = handle.read()
    context = "\n".join(indexed_text(doc) for doc in context_docs)
    return template.format(context=context, question=question)


def generate_stub(prompt, context_docs):
    """Deterministic stub generation: top retrieved policy text verbatim.

    A local language model would generate from ``prompt``; the stub
    ignores the wording and returns the first context document's
    policy text exactly as written in data/help_center.json, which is
    grounded by construction but cannot rephrase or combine policies.
    """
    assert "Answer only using the context below" in prompt
    return context_docs[0]["text"]


def answer_with_details(question, threshold=SIMILARITY_THRESHOLD):
    """Answer one question, returning the answer and its evidence.

    Returns a dict with the answer text, whether the threshold
    guardrail refused, the top dense cosine similarity, the
    re-ranked retrieved doc ids (best first) and the built prompt
    (None when refused, because nothing is generated then).
    """
    state = _load_state()
    query_vector = embed_texts([question])[0]
    dense = dense_retrieve(state["collection"], query_vector, top_k=TOP_K)
    top_similarity = dense[0][1]
    keyword = state["bm25"].retrieve(question, top_k=TOP_K)
    hybrid = hybrid_retrieve(dense, keyword, top_k=TOP_K, k=RRF_K)
    reranked = rerank(question, hybrid, state["docs_by_id"])
    retrieved_ids = [doc_id for doc_id, _score in reranked]
    if top_similarity < threshold:
        return {
            "answer": REFUSAL,
            "refused": True,
            "top_dense_similarity": top_similarity,
            "retrieved_doc_ids": retrieved_ids,
            "prompt": None,
        }
    context_docs = [
        state["docs_by_id"][doc_id]
        for doc_id in retrieved_ids[:CONTEXT_DOCS]
    ]
    prompt = build_prompt(question, context_docs)
    return {
        "answer": generate_stub(prompt, context_docs),
        "refused": False,
        "top_dense_similarity": top_similarity,
        "retrieved_doc_ids": retrieved_ids,
        "prompt": prompt,
    }


def answer(question):
    """Answer a support question from the help-centre policies.

    Retrieves with the hybrid + cross-encoder retriever, refuses with
    the exact refusal string when the top dense cosine similarity is
    below SIMILARITY_THRESHOLD (0.30, chosen by the threshold sweep),
    and otherwise returns the stub generation: the top retrieved
    policy text verbatim.
    """
    return answer_with_details(question)["answer"]
