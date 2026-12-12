"""Part D task 1 — prompt-engineered ticket triage (deterministic stub).

Free-path choice (declared in README.md and
reports/partD_support_assistant.md): no local language model is used.
``transformers`` is not installed in this runtime and no model weights
were downloaded, so, as the brief's dependency table allows, this module
implements a deterministic stub with the same function signature a local
model would have: keyword rules for triage, returning the JSON text the
prompt asks for. Decoding is therefore deterministic by construction —
the stub has no sampling step at all (the equivalent of greedy decoding,
``do_sample=False``; there is no temperature to pass, so the
temperature-with-sampling error a transformers model would raise cannot
occur here).

``classify_ticket(text, prompt)`` fills the ``{ticket_text}`` placeholder
in the prompt template, runs the stub on the filled prompt, parses the
JSON reply, and validates that it has exactly one key, ``category``,
whose value is one of the six allowed labels. It returns the label, or
``None`` when the reply is unparseable or invalid — callers count
``None`` as an error (an invalid output), never as a correct answer.

How the stub reads the prompt: the keyword rules below encode the label
definitions both prompt templates state. If the prompt also contains
worked examples (the few-shot template), the stub additionally learns
from them: when no keyword rule fires, it falls back to the example
whose ticket shares the most content words with the new ticket. When
neither a rule nor an example matches, the stub replies with plain text
that is not valid JSON, so the invalid-output path is exercised honestly
instead of the stub guessing a label it has no evidence for.
"""

import json
import re

ALLOWED_LABELS = [
    "refund",
    "wrong_item",
    "delivery_delay",
    "payment_failure",
    "food_quality",
    "account",
]

# Keyword rules, checked in this order. Payment failure comes before
# refund so that "money was deducted but order failed" is a payment
# failure, while "refund not received yet" (no deduction wording) is a
# refund. Phrases are matched case-insensitively as substrings.
KEYWORD_RULES = [
    (
        "payment_failure",
        [
            "charged two times",
            "card declined",
            "amount debited",
            "money was deducted",
            "payment failed",
            "wallet balance deducted",
            "deducted",
            "debited",
            "charged",
        ],
    ),
    ("refund", ["refund", "reimbursement", "money back"]),
    (
        "account",
        [
            "otp",
            "log in",
            "phone number",
            "delete my account",
            "saved address",
            "account",
        ],
    ),
    (
        "wrong_item",
        ["wrong order", "different dish", "missing", "someone else"],
    ),
    (
        "food_quality",
        [
            "tasted bad",
            "smelled off",
            "hair in my food",
            "soggy",
            "undercooked",
            "cold and stale",
            "oily",
            "poor quality",
        ],
    ),
    (
        "delivery_delay",
        [
            "very late",
            "still waiting",
            "rider has not reached",
            "arrived after an hour",
            "delivery time keeps increasing",
            "late",
            "waiting",
        ],
    ),
]

STOPWORDS = {
    "a", "an", "and", "are", "but", "for", "has", "have", "i", "in", "is",
    "it", "me", "my", "not", "of", "on", "order", "please", "the", "this",
    "to", "was", "yet", "you",
}

_EXAMPLE_RE = re.compile(
    r'Ticket:\s*"(?P<text>[^"]+)"\s*\n\s*\{"category":\s*"(?P<label>[^"]+)"\}'
)


def _content_words(text):
    return {
        word
        for word in re.findall(r"[a-z']+", text.lower())
        if word not in STOPWORDS
    }


def extract_examples(prompt):
    """Return the (ticket_text, label) worked examples inside a prompt."""
    return [
        (match.group("text"), match.group("label"))
        for match in _EXAMPLE_RE.finditer(prompt)
    ]


def stub_generate(filled_prompt, ticket_text):
    """Deterministic stub standing in for a local language model.

    Returns the model's raw reply text: JSON with one key, ``category``,
    when a keyword rule (or, failing that, a worked example in the
    prompt) identifies the category; otherwise a plain-text reply that
    is deliberately not valid JSON, so it is counted as invalid output.
    """
    lowered = ticket_text.lower()
    for label, phrases in KEYWORD_RULES:
        if any(phrase in lowered for phrase in phrases):
            return json.dumps({"category": label})

    # Few-shot fallback: nearest worked example by shared content words.
    ticket_words = _content_words(ticket_text)
    best_label, best_overlap = None, 0
    for example_text, example_label in extract_examples(filled_prompt):
        overlap = len(ticket_words & _content_words(example_text))
        if overlap > best_overlap:
            best_label, best_overlap = example_label, overlap
    if best_label is not None:
        return json.dumps({"category": best_label})

    return "I cannot classify this ticket."


def parse_category(raw_reply):
    """Parse and validate a model reply.

    Returns the label only if the reply is JSON with exactly one key,
    ``category``, whose value is one of the six allowed labels;
    otherwise returns None (unparseable or invalid output).
    """
    try:
        parsed = json.loads(raw_reply)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict) or set(parsed) != {"category"}:
        return None
    label = parsed["category"]
    return label if label in ALLOWED_LABELS else None


def classify_ticket(text, prompt):
    """Classify one support ticket using a prompt template.

    ``prompt`` is a template containing a ``{ticket_text}`` placeholder.
    Returns one of the six allowed labels, or None if the model reply
    was unparseable or invalid (counted as an error by the caller).
    """
    filled_prompt = prompt.replace("{ticket_text}", text)
    raw_reply = stub_generate(filled_prompt, text)
    return parse_category(raw_reply)
