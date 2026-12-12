"""Part D Stage 1 — Prompt-engineered ticket triage.

Covers brief Part D task 1 (4 marks) only; tasks 2-6 land in later
stages. Run from the repository root as::

    PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:. \\
        python scripts/partD_triage.py

Method, exactly as the brief states it: two prompt templates
(``prompts/triage_zero_shot.txt`` and ``prompts/triage_few_shot.txt``),
each with an explicit role, the task, the six allowed labels,
constraints (exactly one label) and the required output format (JSON
with one key, ``category``); the few-shot template adds six worked
examples, one per category. The example ticket texts are asserted to be
absent — by text string, not ticket_id — from the 100 evaluation
tickets drawn with ``tickets.sample(100, random_state=42)``, because
the 600 tickets are built from only 30 base complaints with different
endings (172 distinct texts), so a ticket outside the sample can carry
exactly the same text as one inside it.

Free-path choice: ``transformers`` is not installed in this runtime and
no model weights were downloaded, so ``app.triage.classify_ticket``
uses the deterministic keyword stub the brief's dependency table
allows, with the same function signature. It parses the JSON reply,
validates the label against the six allowed labels, and returns None
for unparseable or invalid output, which this script counts as an
error. Both prompts are evaluated on the same 100 sampled tickets:
accuracy, invalid-output rate, per-class precision and recall, and a
6 by 6 confusion matrix (rows = true label, columns = predicted label,
both in the allowed-label order; invalid outputs appear in no column,
so a row can sum to less than its support).

All printed numbers are quoted in
``reports/partD_support_assistant.md``.
"""

import pandas as pd

from app.triage import ALLOWED_LABELS, classify_ticket, extract_examples, parse_category

SEED = 42


def evaluate(sample, prompt, name):
    """Run one prompt over the sample and print every reported number."""
    predictions = [classify_ticket(text, prompt) for text in sample["text"]]
    # Determinism check: a second pass must give identical predictions.
    again = [classify_ticket(text, prompt) for text in sample["text"]]
    assert predictions == again, f"{name}: predictions are not deterministic"

    true = list(sample["category"])
    invalid = sum(pred is None for pred in predictions)
    correct = sum(pred == gold for pred, gold in zip(predictions, true))
    accuracy = correct / len(sample)
    invalid_rate = invalid / len(sample)

    print(f"\n{name}: correct {correct} of {len(sample)}")
    print(f"{name}: accuracy {accuracy:.4f}")
    print(f"{name}: invalid outputs {invalid} of {len(sample)}")
    print(f"{name}: invalid-output rate {invalid_rate:.4f}")

    print(f"\n{name}: per-class precision and recall")
    print("| label | support | predicted | true positives | precision | recall |")
    print("|---|---|---|---|---|---|")
    per_class = {}
    for label in ALLOWED_LABELS:
        support = sum(gold == label for gold in true)
        predicted = sum(pred == label for pred in predictions)
        tp = sum(
            pred == label and gold == label
            for pred, gold in zip(predictions, true)
        )
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        per_class[label] = (support, predicted, tp, precision, recall)
        print(
            f"| {label} | {support} | {predicted} | {tp} "
            f"| {precision:.4f} | {recall:.4f} |"
        )

    print(f"\n{name}: confusion matrix (rows true, columns predicted)")
    header = "| true \\ predicted | " + " | ".join(ALLOWED_LABELS) + " |"
    print(header)
    print("|---|" + "---|" * len(ALLOWED_LABELS))
    matrix = {}
    for gold_label in ALLOWED_LABELS:
        row = [
            sum(
                gold == gold_label and pred == pred_label
                for pred, gold in zip(predictions, true)
            )
            for pred_label in ALLOWED_LABELS
        ]
        matrix[gold_label] = row
        print(f"| {gold_label} | " + " | ".join(str(cell) for cell in row) + " |")

    # The diagonal must reproduce the correct count, and each row plus
    # that row's invalid outputs must reproduce the support.
    assert sum(matrix[label][i] for i, label in enumerate(ALLOWED_LABELS)) == correct
    for label in ALLOWED_LABELS:
        row_invalid = sum(
            gold == label and pred is None
            for pred, gold in zip(predictions, true)
        )
        assert sum(matrix[label]) + row_invalid == per_class[label][0]

    return {
        "predictions": predictions,
        "correct": correct,
        "accuracy": accuracy,
        "invalid": invalid,
        "invalid_rate": invalid_rate,
    }


def main():
    tickets = pd.read_csv("data/tickets.csv")
    with open("prompts/triage_zero_shot.txt", encoding="utf-8") as handle:
        zero_shot_prompt = handle.read()
    with open("prompts/triage_few_shot.txt", encoding="utf-8") as handle:
        few_shot_prompt = handle.read()

    print(f"tickets: {len(tickets)} rows, {tickets['text'].nunique()} distinct texts")
    print("category counts in all tickets:")
    for label in ALLOWED_LABELS:
        print(f"  {label}: {(tickets['category'] == label).sum()}")
    assert sorted(tickets["category"].unique()) == sorted(ALLOWED_LABELS)

    # Both templates carry every required element.
    for name, prompt in [
        ("zero-shot", zero_shot_prompt),
        ("few-shot", few_shot_prompt),
    ]:
        assert "Role:" in prompt, f"{name} prompt has no explicit role"
        assert "Task:" in prompt, f"{name} prompt has no task"
        for label in ALLOWED_LABELS:
            assert label in prompt, f"{name} prompt is missing label {label}"
        assert "exactly one" in prompt, f"{name} prompt lacks the one-label constraint"
        assert '"category"' in prompt, f"{name} prompt lacks the JSON output format"
        assert "{ticket_text}" in prompt, f"{name} prompt lacks the ticket placeholder"
    print("\nboth prompt templates contain role, task, six labels, "
          "one-label constraint, JSON format and ticket placeholder")

    sample = tickets.sample(100, random_state=SEED)
    assert len(sample) == 100
    print(f"\nevaluation sample: tickets.sample(100, random_state=42), "
          f"{sample['text'].nunique()} distinct texts")
    print("category counts in the evaluation sample:")
    for label in ALLOWED_LABELS:
        print(f"  {label}: {(sample['category'] == label).sum()}")

    # Few-shot examples: six, one per category, each a real ticket text
    # with that label, and none of their texts occurs in the sample.
    examples = extract_examples(few_shot_prompt)
    print(f"\nfew-shot worked examples: {len(examples)}")
    for text, label in examples:
        print(f'  {label}: "{text}"')
    assert len(examples) == 6
    assert sorted(label for _, label in examples) == sorted(ALLOWED_LABELS)
    sample_texts = set(sample["text"])
    for text, label in examples:
        assert text not in sample_texts, f"example text leaks into sample: {text}"
        matching = tickets[tickets["text"] == text]
        assert len(matching) >= 1, f"example is not a real ticket text: {text}"
        assert set(matching["category"]) == {label}, (
            f"example label {label} disagrees with tickets.csv for: {text}"
        )
    print("text-disjointness asserted: no few-shot example text occurs "
          "in the 100 evaluation tickets (compared by text, not ticket_id)")

    unused = {
        label: len(
            set(tickets.loc[tickets["category"] == label, "text"]) - sample_texts
        )
        for label in ALLOWED_LABELS
    }
    print("distinct unused texts per category (outside the sample):")
    for label in ALLOWED_LABELS:
        print(f"  {label}: {unused[label]}")
    assert min(unused.values()) >= 11

    # Invalid-output handling: unparseable, wrong-key, extra-key and
    # unknown-label replies are all invalid; a clean reply parses.
    assert parse_category('{"category": "refund"}') == "refund"
    assert parse_category("I cannot classify this ticket.") is None
    assert parse_category('{"label": "refund"}') is None
    assert parse_category('{"category": "refund", "confidence": 0.9}') is None
    assert parse_category('{"category": "billing"}') is None
    assert classify_ticket("the weather is nice today", zero_shot_prompt) is None
    print("\ninvalid-output checks passed: unparseable, wrong-key, "
          "extra-key and unknown-label replies all count as errors")

    zero = evaluate(sample, zero_shot_prompt, "zero-shot")
    few = evaluate(sample, few_shot_prompt, "few-shot")

    changed = sum(
        a != b for a, b in zip(zero["predictions"], few["predictions"])
    )
    print(f"\npredictions changed by the few-shot examples: {changed} of 100")
    print(f"accuracy change (few-shot minus zero-shot): "
          f"{few['accuracy'] - zero['accuracy']:+.4f}")
    print(f"invalid-output rate change (few-shot minus zero-shot): "
          f"{few['invalid_rate'] - zero['invalid_rate']:+.4f}")

    print("\nPART D STAGE 1 COMPLETE — all assertions passed.")


if __name__ == "__main__":
    main()
