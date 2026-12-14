"""Part D Stage 3 (task 6) — evaluation of the assistant.

Covers brief Part D task 6 (2.5 marks), closing Part D. Run from the
repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \
        python scripts/partD_evaluation.py

Method, exactly as the brief states it: prompts/judge_rubric.txt
defines five dimensions (accuracy, groundedness, relevance, tone,
safety), each scored 1 to 5, with a JSON output holding a short
reason per score. The judge is the deterministic overlap-based stub
in app/judge.py, declared as such (no local language model is used).
It is run on the assistant's answers to the 16 golden questions and
the mean score per dimension is reported.

The component-wise failure table has one row per golden question:
retrieval hit at 3 (yes or no, for the hybrid + cross-encoder
retriever answer(question) uses), the threshold guardrail outcome,
and the judge's accuracy score, so every poor answer can be traced
to the stage that failed (cascading failures).

Finally 8 of the answers are graded by hand on accuracy (1 to 5) —
the grades and their basis are recorded below — and the mean
absolute difference between the human scores and the judge's, and
the share within one point, are reported.

All printed numbers are quoted in reports/partD_support_assistant.md.
"""

import json

from app.assistant import SIMILARITY_THRESHOLD, answer_with_details
from app.judge import DIMENSIONS, judge_answer
from app.retrieval import indexed_text, load_golden_set, load_help_center

SEED = 42

# Hand grades on accuracy for the first 8 golden answers.
# Basis: 5 = the answer is the correct policy for the question;
# 4 = correct policy, minor nuance missing; 3 = a related policy
# that partly helps; 2 = a related policy whose content misleads for
# this question; 1 = an unrelated policy.
# Q1 answer is the partner-payout policy: unrelated, 1.
# Q2 answer is the cancelled-order refund policy: correct, 5.
# Q3 answer is the refund-before-acceptance policy, while the
#    question is about cancelling after cooking started (at most
#    50 percent back): related but misleading, 2.
# Q4 answer is the delay-credit policy: correct, 5.
# Q5 answer is the cash-on-delivery policy: unrelated, 1.
# Q6 answer is the debited-but-no-order policy: correct, 5.
# Q7 answer is the cash-on-delivery limit policy: correct, 5.
# Q8 answer is the account-deletion policy: correct, 5.
HUMAN_ACCURACY_GRADES = {1: 1, 2: 5, 3: 2, 4: 5, 5: 1, 6: 5, 7: 5, 8: 5}


def main():
    docs = load_help_center()
    golden = load_golden_set()
    assert len(docs) == 18 and len(golden) == 16
    docs_by_id = {doc["doc_id"]: doc for doc in docs}

    with open("prompts/judge_rubric.txt", encoding="utf-8") as handle:
        rubric = handle.read()
    for dimension in DIMENSIONS:
        assert dimension in rubric, f"rubric missing {dimension}"
    assert "1 to 5" in rubric and "JSON" in rubric
    print("prompts/judge_rubric.txt defines accuracy, groundedness, "
          "relevance, tone and safety, each 1 to 5, with a JSON "
          "output and a short reason per score (asserted)")

    rows = []
    print("\nJudge scores per golden question (overlap stub)")
    print("| # | expected | answer from | accuracy | groundedness | "
          "relevance | tone | safety |")
    print("|---|---|---|---|---|---|---|---|")
    for number, item in enumerate(golden, start=1):
        details = answer_with_details(item["question"])
        context_texts = [
            indexed_text(docs_by_id[doc_id])
            for doc_id in details["retrieved_doc_ids"][:3]
        ]
        scores = judge_answer(
            item["question"],
            details["answer"],
            docs_by_id[item["expected_doc_id"]]["text"],
            context_texts,
        )
        assert set(scores) == set(DIMENSIONS)
        for dimension in DIMENSIONS:
            assert 1 <= scores[dimension]["score"] <= 5
            assert scores[dimension]["reason"]
        json.dumps(scores)  # the rubric output must be JSON-shaped
        hit_at_3 = item["expected_doc_id"] in details["retrieved_doc_ids"][:3]
        rows.append((number, item, details, scores, hit_at_3))
        print(f"| {number} | {item['expected_doc_id']} | "
              f"{details['retrieved_doc_ids'][0]} | "
              + " | ".join(
                  str(scores[dimension]["score"])
                  for dimension in DIMENSIONS
              )
              + " |")
    print("\nMean judge score per dimension (16 golden answers)")
    for dimension in DIMENSIONS:
        mean = sum(row[3][dimension]["score"] for row in rows) / len(rows)
        print(f"{dimension}: mean {mean:.4f}")

    print(f"\nComponent-wise failure table (threshold "
          f"{SIMILARITY_THRESHOLD:.2f})")
    print("| # | question | expected | retrieval hit at 3 | "
          "threshold guardrail | judge accuracy |")
    print("|---|---|---|---|---|---|")
    for number, item, details, scores, hit_at_3 in rows:
        guardrail = (
            "refused" if details["refused"] else "answered"
        )
        print(f"| {number} | {item['question']} | "
              f"{item['expected_doc_id']} | "
              f"{'yes' if hit_at_3 else 'no'} | {guardrail} "
              f"(top dense similarity "
              f"{details['top_dense_similarity']:.4f}) | "
              f"{scores['accuracy']['score']} |")
    hits = sum(1 for row in rows if row[4])
    print(f"retrieval hit at 3: {hits}/16 = {hits / 16:.4f}; "
          f"guardrail refused "
          f"{sum(1 for row in rows if row[2]['refused'])}/16 golden "
          f"questions")

    print("\nHuman versus judge accuracy (8 hand-graded answers)")
    print("| # | human accuracy | judge accuracy | absolute "
          "difference | within one point |")
    print("|---|---|---|---|---|")
    differences = []
    for number, human in HUMAN_ACCURACY_GRADES.items():
        judge = rows[number - 1][3]["accuracy"]["score"]
        difference = abs(human - judge)
        differences.append(difference)
        print(f"| {number} | {human} | {judge} | {difference} | "
              f"{'yes' if difference <= 1 else 'no'} |")
    mean_difference = sum(differences) / len(differences)
    within_one = sum(1 for diff in differences if diff <= 1)
    print(f"mean absolute difference: {mean_difference:.4f}; "
          f"within one point: {within_one}/8 = {within_one / 8:.4f}")
    print("\nPART D TASK 6 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
