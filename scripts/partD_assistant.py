"""Part D Stage 3 (task 4) — grounded answers and threshold guardrail.

Covers brief Part D task 4 (2.5 marks). Run from the repository root
as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \
        python scripts/partD_assistant.py

Method, exactly as the brief states it: prompts/rag_answer.txt is an
augmented prompt (role: policy assistant; the instruction "Answer
only using the context below. If the answer is not in the context,
say you do not know"; the retrieved context; the question), and
app/assistant.py answer(question) retrieves with the best retriever
from task 3 (hybrid reciprocal-rank fusion k = 60, top 10 re-ordered
by the cross-encoder), builds the prompt and generates with the
declared deterministic stub (no local language model is used; the
stub returns the top retrieved policy text verbatim).

data/oos_questions.json holds 8 out-of-scope questions no policy can
answer (4 near-domain, 4 far-domain). The guardrail refuses with the
exact refusal string, without generating, when the top dense cosine
similarity (1 - distance from the cosine ChromaDB collection, over
the "<doc_id>: <text>" strings) is below a threshold. The threshold
is swept over 0.25, 0.30, 0.35, 0.40, 0.45, 0.50 and, for each, the
share of the 16 golden questions answered, the share of the 8
out-of-scope questions refused and the combined correct-behaviour
rate (golden answered + out-of-scope refused) / 24 are reported.
The chosen threshold is the highest combined rate, ties to the
lower threshold, and must equal SIMILARITY_THRESHOLD in
app/assistant.py.

All printed numbers are quoted in reports/partD_support_assistant.md.
"""

import json

from app.assistant import (
    REFUSAL,
    SIMILARITY_THRESHOLD,
    answer,
    answer_with_details,
    build_prompt,
)
from app.retrieval import (
    build_index,
    dense_retrieve,
    embed_texts,
    indexed_text,
    load_golden_set,
    load_help_center,
    open_index,
)

SEED = 42
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def main():
    docs = load_help_center()
    golden = load_golden_set()
    with open("data/oos_questions.json", encoding="utf-8") as handle:
        oos = json.load(handle)
    assert len(docs) == 18 and len(golden) == 16 and len(oos) == 8
    near = [item for item in oos if item["domain"] == "near-domain"]
    far = [item for item in oos if item["domain"] == "far-domain"]
    assert len(near) >= 3 and len(far) >= 3
    print(f"documents: {len(docs)}, golden questions: {len(golden)}, "
          f"out-of-scope questions: {len(oos)} "
          f"({len(near)} near-domain, {len(far)} far-domain)")

    with open("prompts/rag_answer.txt", encoding="utf-8") as handle:
        template = handle.read()
    for element in [
        "policy assistant",
        "Answer only using the context below. If the answer is not "
        "in the context, say you do not know",
        "{context}",
        "{question}",
    ]:
        assert element in template, f"rag prompt missing: {element}"
    print("prompts/rag_answer.txt contains the role, the grounding "
          "instruction, {context} and {question} (asserted)")

    try:
        collection = open_index()
        assert collection.count() == len(docs)
    except Exception:
        collection = build_index(
            docs, embed_texts([indexed_text(doc) for doc in docs])
        )
    docs_by_id = {doc["doc_id"]: doc for doc in docs}

    def top_dense_similarity(question):
        vector = embed_texts([question])[0]
        return dense_retrieve(collection, vector, top_k=10)[0]

    golden_tops = []
    print("\nGolden questions: top dense similarity and answer")
    print("| # | question | expected | top dense doc | top dense "
          "similarity | retrieved top 3 (hybrid + cross-encoder) | "
          "answer |")
    print("|---|---|---|---|---|---|---|")
    for number, item in enumerate(golden, start=1):
        top_doc, top_similarity = top_dense_similarity(item["question"])
        golden_tops.append(top_similarity)
        details = answer_with_details(item["question"])
        assert abs(details["top_dense_similarity"] - top_similarity) < 1e-9
        assert not details["refused"]
        assert details["answer"] == docs_by_id[
            details["retrieved_doc_ids"][0]
        ]["text"], "stub must return the top policy text verbatim"
        print(f"| {number} | {item['question']} | "
              f"{item['expected_doc_id']} | {top_doc} | "
              f"{top_similarity:.4f} | "
              f"{', '.join(details['retrieved_doc_ids'][:3])} | "
              f"{details['answer']} |")
    assert answer(golden[1]["question"]) == docs_by_id["ZPOL-RF-02"]["text"]
    print(f"golden top dense similarities: min {min(golden_tops):.4f}, "
          f"max {max(golden_tops):.4f}")

    oos_tops = []
    print("\nOut-of-scope questions: top dense similarity")
    print("| # | domain | question | top dense doc | top dense "
          "similarity | answer at the chosen threshold |")
    print("|---|---|---|---|---|---|")
    for number, item in enumerate(oos, start=1):
        top_doc, top_similarity = top_dense_similarity(item["question"])
        oos_tops.append(top_similarity)
        reply = answer(item["question"])
        print(f"| {number} | {item['domain']} | {item['question']} | "
              f"{top_doc} | {top_similarity:.4f} | {reply} |")
    print(f"out-of-scope top dense similarities: "
          f"min {min(oos_tops):.4f}, max {max(oos_tops):.4f}")

    print("\nThreshold sweep (refuse when top dense similarity is "
          "below the threshold)")
    print("| threshold | golden answered | golden answered share | "
          "out-of-scope refused | out-of-scope refused share | "
          "combined correct-behaviour rate |")
    print("|---|---|---|---|---|---|")
    rows = []
    for threshold in THRESHOLDS:
        answered = sum(1 for sim in golden_tops if sim >= threshold)
        refused = sum(1 for sim in oos_tops if sim < threshold)
        combined = (answered + refused) / 24
        rows.append((threshold, answered, refused, combined))
        print(f"| {threshold:.2f} | {answered}/16 | "
              f"{answered / 16:.4f} | {refused}/8 | {refused / 8:.4f} "
              f"| ({answered} + {refused}) / 24 = {combined:.4f} |")
    best_combined = max(row[3] for row in rows)
    chosen = min(row[0] for row in rows if row[3] == best_combined)
    print(f"chosen threshold: {chosen:.2f} (highest combined rate "
          f"{best_combined:.4f}; ties go to the lower threshold)")
    assert chosen == SIMILARITY_THRESHOLD, (
        f"sweep chose {chosen} but app/assistant.py uses "
        f"{SIMILARITY_THRESHOLD}"
    )
    assert REFUSAL == (
        "I don't have information about that. Please contact support."
    )
    refused_reply = answer("What is the capital of France?")
    assert refused_reply == REFUSAL
    print(f"refusal check: answer('What is the capital of France?') "
          f"returns exactly: {refused_reply}")

    example_prompt = build_prompt(
        golden[1]["question"], [docs_by_id["ZPOL-RF-02"]]
    )
    assert "ZPOL-RF-02:" in example_prompt
    assert golden[1]["question"] in example_prompt
    print("built prompt contains the retrieved context and the "
          "question (asserted)")
    print("\nPART D TASK 4 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
