# Part D — Support Assistant: Ticket Triage, Retrieval, Guardrails and Evaluation

All numbers in section 1 are printed by `scripts/partD_triage.py` (run
from the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:.` in front
of the script path, seed 42). Section 1 covers brief Part D task 1,
prompt-engineered ticket triage; tasks 2–6 (retrieval index, retriever
comparison, grounded answers, guardrails and evaluation of the
assistant) are added to this report in the following stages. The
script ends with `PART D STAGE 1 COMPLETE — all assertions passed.`

**Free-path choice for the language model: deterministic stub.**
`transformers` is not installed in this runtime and no model weights
were downloaded, so no local open-source model (such as the Qwen 2.5
0.5B the brief suggests) is used. Instead, as the brief's dependency
table allows, `app/triage.py` implements a deterministic stub with the
same function signature: keyword rules for triage that return the JSON
text the prompt asks for. The stub has no sampling step, so decoding is
deterministic by construction — the equivalent of greedy decoding
(`do_sample=False`); there is no temperature to pass, so the
temperature-with-sampling error a transformers model would raise cannot
occur. This choice is also declared in the README free-path section.

## 1. Prompt-engineered ticket triage (task 1)

`data/tickets.csv` holds 600 tickets but only 172 distinct texts,
because the tickets are built from 30 base complaints with different
endings. Category counts over all 600 tickets: refund 101,
wrong_item 109, delivery_delay 96, payment_failure 103, food_quality
94 and account 97.

Two prompt templates are written to `prompts/triage_zero_shot.txt` and
`prompts/triage_few_shot.txt`. Each contains an explicit role ("You are
a support-ticket triage assistant for a food-delivery platform"), the
task (classify the ticket by the customer's main problem), the six
allowed labels with a one-line definition of each — `refund`,
`wrong_item`, `delivery_delay`, `payment_failure`, `food_quality`,
`account` — the constraints (exactly one label, spelled as shown, no
invented label, no explanation) and the required output format: JSON
with one key, `category`, and no other text. The script asserts that
both templates contain every one of these elements.

The few-shot template adds six worked examples, one per category:

| label | example ticket text |
|---|---|
| refund | need reimbursement for the order please help |
| wrong_item | received a different dish |
| delivery_delay | my order is very late |
| payment_failure | payment failed twice on UPI please help |
| food_quality | the food was cold and stale |
| account | cannot log in to my account |

Each example is a real ticket text from `data/tickets.csv` carrying
that label (asserted in the script), and — the check the brief insists
on — none of the six example texts occurs in any of the 100 evaluation
tickets. The comparison is by text string, not by `ticket_id`, because
a ticket outside the sample can carry exactly the same text as one
inside it. The script asserts this text-disjointness directly. It is
comfortably satisfiable: the numbers of distinct texts per category
that do not occur in the evaluation sample are refund 18, wrong_item
14, delivery_delay 17, payment_failure 11, food_quality 15 and account
19, so at least 11 distinct unused texts exist in every category, as
the brief states.

`classify_ticket(text, prompt)` in `app/triage.py` fills the
`{ticket_text}` placeholder in the template, runs the stub, parses the
JSON reply and validates that it has exactly one key, `category`, whose
value is one of the six allowed labels. Unparseable or invalid output
returns `None` and is counted as an error. The script checks this path
explicitly: a plain-text reply, a wrong key (`label` instead of
`category`), an extra key (`confidence`) and an unknown label
(`billing`) are all invalid, while `{"category": "refund"}` parses;
and a ticket with no triage content ("the weather is nice today")
produces an invalid output under the zero-shot prompt rather than a
guessed label.

Inside the stub, the keyword rules encode the label definitions both
prompts state, checked in an order that resolves the one real overlap:
payment-failure wording ("charged", "deducted", "debited", "payment
failed") is checked before refund wording, so "money was deducted but
order failed" is a payment failure while "refund not received yet" is
a refund. If no keyword rule fires and the prompt contains worked
examples, the stub falls back to the example whose ticket shares the
most content words with the new ticket; if neither matches, it replies
with plain text that is not valid JSON, so the output is counted
invalid instead of guessed.

Both prompts are evaluated on the same 100 tickets drawn with
`tickets.sample(100, random_state=42)` (78 distinct texts; category
counts refund 13, wrong_item 18, delivery_delay 18, payment_failure
23, food_quality 15, account 13). A second pass over the sample gives
identical predictions for each prompt (asserted), confirming the
decoding is deterministic.

**Zero-shot results:** correct 100 of 100, accuracy 1.0000, invalid
outputs 0 of 100, invalid-output rate 0.0000.

| label | support | predicted | true positives | precision | recall |
|---|---|---|---|---|---|
| refund | 13 | 13 | 13 | 1.0000 | 1.0000 |
| wrong_item | 18 | 18 | 18 | 1.0000 | 1.0000 |
| delivery_delay | 18 | 18 | 18 | 1.0000 | 1.0000 |
| payment_failure | 23 | 23 | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 15 | 15 | 1.0000 | 1.0000 |
| account | 13 | 13 | 13 | 1.0000 | 1.0000 |

Zero-shot confusion matrix (rows true, columns predicted):

| true \ predicted | refund | wrong_item | delivery_delay | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**Few-shot results:** correct 100 of 100, accuracy 1.0000, invalid
outputs 0 of 100, invalid-output rate 0.0000.

| label | support | predicted | true positives | precision | recall |
|---|---|---|---|---|---|
| refund | 13 | 13 | 13 | 1.0000 | 1.0000 |
| wrong_item | 18 | 18 | 18 | 1.0000 | 1.0000 |
| delivery_delay | 18 | 18 | 18 | 1.0000 | 1.0000 |
| payment_failure | 23 | 23 | 23 | 1.0000 | 1.0000 |
| food_quality | 15 | 15 | 15 | 1.0000 | 1.0000 |
| account | 13 | 13 | 13 | 1.0000 | 1.0000 |

Few-shot confusion matrix (rows true, columns predicted):

| true \ predicted | refund | wrong_item | delivery_delay | payment_failure | food_quality | account |
|---|---|---|---|---|---|---|
| refund | 13 | 0 | 0 | 0 | 0 | 0 |
| wrong_item | 0 | 18 | 0 | 0 | 0 | 0 |
| delivery_delay | 0 | 0 | 18 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 23 | 0 | 0 |
| food_quality | 0 | 0 | 0 | 0 | 15 | 0 |
| account | 0 | 0 | 0 | 0 | 0 | 13 |

**What the few-shot examples changed.** On this evaluation sample,
nothing: predictions changed by the few-shot examples are 0 of 100,
the accuracy change (few-shot minus zero-shot) is +0.0000 and the
invalid-output rate change is +0.0000, because the zero-shot prompt
already sits at the ceiling — every one of the 100 sampled tickets
contains wording that a keyword rule matches, so the example-based
fallback never fires. That perfect score says more about the data than
about the classifier: the 600 tickets are 30 base complaints with
different endings (172 distinct texts), so each category's phrasing is
templated and its keywords are unambiguous once the
payment-failure-versus-refund ordering is fixed. On real tickets,
paraphrases the rules do not contain ("my food never showed up") would
fall through to the few-shot example match or to an invalid output,
which is exactly where worked examples — or a real local model reading
the same two prompts — would earn their keep; here they are insurance
that the sample never needed, and the honest reading of the comparison
is that the two prompts tie at 1.0000 accuracy with a 0.0000
invalid-output rate.
