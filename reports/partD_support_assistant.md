# Part D — Support Assistant: Ticket Triage, Retrieval, Guardrails and Evaluation

All numbers in section 1 are printed by `scripts/partD_triage.py`,
all numbers in section 2 by `scripts/partD_build_index.py` and all
numbers in section 3 by `scripts/partD_retrieval.py` (each run from
the repository root with
`PYTHONPATH=/home/hatch/.local/lib/python3.12/site-packages:.` in front
of the script path, seed 42). Section 1 covers brief Part D task 1,
prompt-engineered ticket triage, and sections 2–3 cover tasks 2–3,
the retrieval index and the retriever comparison; tasks 4–6 (grounded
answers, guardrails and evaluation of the assistant) are added to this
report in the following stage. The scripts end with
`PART D STAGE 1 COMPLETE — all assertions passed.`,
`PART D INDEX BUILD COMPLETE — all assertions passed.` and
`PART D STAGE 2 COMPLETE — all assertions passed.` respectively.

**Free-path choice for the language model: deterministic stub.**
No local open-source language model (such as the Qwen 2.5 0.5B the
brief suggests) is used for triage and no language-model weights were
downloaded for it. Instead, as the brief's dependency table allows,
`app/triage.py` implements a deterministic stub with the same function
signature: keyword rules for triage that return the JSON text the
prompt asks for. The stub has no sampling step, so decoding is
deterministic by construction — the equivalent of greedy decoding
(`do_sample=False`); there is no temperature to pass, so the
temperature-with-sampling error a transformers model would raise cannot
occur. (`transformers` is present in the runtime only as a dependency
of sentence-transformers, used for the embedding model and
cross-encoder below.) This choice is also declared in the README
free-path section.

**Free-path choices for retrieval: real local models, no fallback
needed.** Documents and queries are embedded with the free
sentence-embedding model `sentence-transformers/all-MiniLM-L6-v2`
(384-dimensional, normalised embeddings), so the TF-IDF stand-in the
brief allows is not used and the dense column is a true dense
retriever. The vectors are stored in a persisted ChromaDB collection
created with cosine distance. The hybrid top 10 is re-ordered by the
free cross-encoder `cross-encoder/ms-marco-MiniLM-L6-v2`, so row (d)
is a real re-ranking, not identical to row (c). Both models are
downloaded once from Hugging Face and then run offline on CPU with no
API key. BM25 and the recursive character splitter are short
implementations in `app/retrieval.py`, as the brief's dependency table
allows. All of this is also declared in the README free-path section.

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

## 2. Retrieval index (task 2)

The corpus is the 18 documents in `data/help_center.json` (categories
AC=2, DL=2, GC=1, PR=2, PY=2, QL=2, RF=3, RP=2, SF=2). Every document
is indexed as the string `"<doc_id>: <text>"` — for example
`ZPOL-GC-04: Gift cards are valid for 12 months ...` — for every
retriever and for the guardrail of task 4, because customers quote
policy identifiers and the identifier is part of what they search for.

**Chunking.** The longest document is 130 characters of policy text
alone (ZPOL-RF-02) and 142 characters as the indexed
`"<doc_id>: <text>"` string (also ZPOL-RF-02). A recursive character
splitter with chunk size 300 therefore leaves all 18 documents as
single chunks either way — 18 chunks for 18 documents from the policy
text alone and 18 chunks for 18 documents from the indexed strings,
asserted in the script — so one document is one chunk and no chunking
is applied. Splitting these self-contained policies would only damage
them: each document is one complete rule (a condition plus its
consequence, such as a cancellation window and the refund it earns),
so a split could separate the condition from the consequence and
return a fragment that reads as a different, wrong policy, while
gaining nothing, since every document is already far below the chunk
size.

**Embeddings.** The indexed strings are embedded with
`sentence-transformers/all-MiniLM-L6-v2` using normalised embeddings,
and the same model embeds the queries in section 3. The script
asserts the vector dimension (384) and that every vector has unit
length within 1e-6; the printed document-vector norms are min
1.000000 and max 1.000000, and the 16 query vectors in section 3 are
16 x 384 with norms min 1.000000 and max 1.000000.

**Vector store.** The vectors are stored in a persisted ChromaDB
collection, `help_center_policies` in `chroma_store/`, created with
cosine distance (`configuration={"hnsw": {"space": "cosine"}}`;
Chroma's default is squared Euclidean, not cosine — with the default
space and unit-length vectors the conversion would be
1 - distance / 2, which is exactly the silent error the explicit
cosine configuration avoids). Each document carries metadata
`{"category": <the two letters after ZPOL->}`. The `chroma_store/`
folder is listed in `.gitignore`, so
`scripts/partD_build_index.py` rebuilds the collection with one
command. Its printed output includes:

```
collection distance space: cosine
collection count: 18
```

Chroma returns a distance, and similarity = 1 - distance for the
cosine collection; the script asserts that this matches the manual
cosine similarity of the normalised vectors within 1e-5. One query
restricted by metadata — only refund policies, `where category = RF`
— prints:

| rank | doc_id | distance | similarity = 1 - distance | document |
|---|---|---|---|---|
| 1 | ZPOL-RF-02 | 0.3275 | 0.6725 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| 2 | ZPOL-RF-03 | 0.4733 | 0.5267 | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. |
| 3 | ZPOL-RF-01 | 0.4864 | 0.5136 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. |

for the query "How long until my cancelled order's money comes
back?", with every returned document asserted to be in category RF.

## 3. Retrieval strategies and measurement (task 3)

Four retrievers are compared over the 16 golden questions in
`data/golden_set.json`, all indexing the same `"<doc_id>: <text>"`
strings:

- **(a) Dense** retrieval by cosine similarity over the normalised
  `all-MiniLM-L6-v2` embeddings, served from the cosine ChromaDB
  collection of section 2 (similarity = 1 - distance).
- **(b) BM25** keyword retrieval (own implementation in
  `app/retrieval.py`: term frequency, inverse document frequency
  `ln(1 + (N - df + 0.5) / (df + 0.5))` and length normalisation,
  k1 = 1.5, b = 0.75; average document length 21.22 tokens,
  vocabulary 201 tokens) over tokens produced by
  `re.findall(r"[a-z0-9]+", text.lower())`, which splits on anything
  other than letters and digits, so ZPOL-GC-04 becomes zpol, gc, 04
  (asserted in the script) — a whitespace split would keep it as one
  token that no query matches. Only documents with a positive score
  are returned.
- **(c) Hybrid** retrieval fusing the two rankings (top 10 of each)
  with reciprocal rank fusion,
  score = 1/(k + rank from dense) + 1/(k + rank from BM25) with
  k = 60 and ranks starting at 1.
- **(d) Hybrid + cross-encoder**: the hybrid top 10 re-ordered by
  `cross-encoder/ms-marco-MiniLM-L6-v2`, scoring each
  (question, `"<doc_id>: <text>"`) pair jointly; the script asserts
  the output is a permutation of the hybrid top 10.

Ties in BM25, the hybrid fusion and the re-ranking are broken by the
smaller doc_id, so every ranking is deterministic. The rank at which
`expected_doc_id` appears in each retriever's top 10 ("miss" = absent
from the top 10) is:

| # | question | expected | dense | BM25 | hybrid | hybrid+cross-encoder |
|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | 2 | 8 | 3 | 8 |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | 1 | 3 | 2 | 1 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | 5 | miss | 10 | 6 |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | I want all my personal data erased | ZPOL-AC-01 | 1 | miss | 1 | 1 |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | 1 | miss | 8 | 1 |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

Hit Rate at 3 and Mean Reciprocal Rank (1/rank, 0 for a miss),
computed from that table over the 16 questions:

| retriever | hits in top 3 | Hit Rate at 3 | MRR |
|---|---|---|---|
| dense | 13 | 0.8125 | 0.8104 |
| bm25 | 12 | 0.7500 | 0.6224 |
| hybrid | 14 | 0.8750 | 0.7432 |
| hybrid+cross-encoder | 14 | 0.8750 | 0.8620 |

The dense retriever is the strongest single retriever (Hit Rate at 3
0.8125, MRR 0.8104, with the expected document at rank 1 for 12 of the
16 questions) because most golden questions paraphrase their policy
rather than quoting it. BM25 is weaker overall (0.7500 / 0.6224) and
misses outright on three questions, but it is the only retriever that
handles exact identifiers well. Fusing the two lifts Hit Rate at 3 to
0.8750 — each retriever rescues questions the other ranks poorly —
yet the hybrid MRR (0.7432) is below the dense MRR, because reciprocal
rank fusion also lets BM25's confident wrong answers push a
dense rank-1 document down (question 10 below). The cross-encoder
keeps the hybrid Hit Rate at 3 of 0.8750 and repairs most of that
damage, giving the best MRR, 0.8620, so hybrid + cross-encoder is the
retriever the grounded-answer stage should use — with the two failure
modes below kept in view.

### Failure analyses

**1. Question 13, "What does ZPOL-GC-04 say?" (expected ZPOL-GC-04):
dense rank 10, BM25 rank 1, hybrid rank 2, re-ranked rank 1.** This
is a missing-exact-term failure of the dense retriever. The question
contains almost no meaning to embed — it is a bare identifier — so the
embedding of the question lands near generic policy wording (dense
top 3: ZPOL-DL-01 at 0.4371, ZPOL-SF-02 at 0.4184, ZPOL-PR-01 at
0.4033) and the gift-card document, whose indexed string does contain
the identifier, is only rank 10. BM25 fixes it completely: the
letter-and-digit tokeniser turns both the question and the indexed
string into zpol, gc, 04, and those rare tokens give ZPOL-GC-04 a
score of 5.1288 against 0.0307 for the runner-up. The hybrid inherits
most of that rescue (rank 2) and the cross-encoder, reading the
identifier in both texts jointly, puts it at rank 1 (score 4.7657).
The lesson is that identifier lookup is a keyword problem, not a
meaning problem, which is why the identifier is indexed as part of
every document string and why a keyword retriever stays in the mix.

**2. Question 5, "The delivery partner is not picking up calls"
(expected ZPOL-DL-02): dense rank 5, BM25 miss, hybrid rank 10,
re-ranked rank 6 — no retriever fixes this case.** This is a
vocabulary mismatch. The policy says "If the rider cannot be reached
for 10 minutes, support re-assigns the order to a new rider"; the
question says "delivery partner" where the policy says "rider", and
"not picking up calls" where the policy says "cannot be reached". No
content word is shared, so BM25 scores the expected document 0 and it
is absent from the BM25 top 10 entirely (BM25's top 3 are ZPOL-PY-02,
ZPOL-PY-01 and ZPOL-PR-01, matched on filler words). Dense retrieval
gets closest — rank 5, behind ZPOL-SF-01 (0.3509), ZPOL-PY-02 (0.3486)
and ZPOL-SF-02 (0.3261) — because the embedding partly bridges
partner/rider and calls/reached, but not enough to reach the top 3,
and the fusion then drags it to rank 10 because BM25 gives it no vote
at all; the cross-encoder recovers it only to rank 6. What would fix
it is a query rewrite or an alias list — delivery partner = rider,
not picking up = cannot be reached — applied to the question before
retrieval (or, equivalently, synonym expansion of the indexed
policies), so that at least one retriever sees a shared term; a larger
embedding model might also bridge the paraphrase, but the alias list
is the cheap, auditable fix.

**3. Questions 8 and 10, BM25 misses that dense retrieval fixes — and
what the fusion does with them.** "I want all my personal data erased"
(expected ZPOL-AC-01) and "The dal was spoiled, until when can I
complain?" (expected ZPOL-QL-01) are both vocabulary mismatches for
BM25: erased against deletion, and spoiled/complain against food
quality complaints, share no content token with their policies, so
both expected documents score 0 and miss (for question 8 BM25 returns
no positive-scoring document at all). Dense retrieval places both at
rank 1 (similarities 0.3084 and 0.3336), which is the clearest
evidence in the table that the embedding model earns its place. The
caution is question 10's hybrid rank of 8: BM25's filler-word matches
(ZPOL-PY-01, ZPOL-RF-01, ZPOL-PR-01) each collect a reciprocal-rank
vote while the correct document collects only its dense vote, so
fusion can demote a rank-1 answer when the other retriever is
confidently wrong; the cross-encoder restores it to rank 1 (score
-10.2006, ahead of ZPOL-RF-02 at -11.2634). The cross-encoder is not
a universal repair, though: on question 1 ("I never received the
paneer roll I paid for, can I get compensated?", expected ZPOL-RF-01)
it demotes the hybrid rank-3 document to rank 8, with all its scores
near -11, because "compensated" for a missing item is a paraphrase it
does not connect to "Refunds for wrong or missing items". An alias
entry (compensated = refund, never received = missing item) would
help there too.
