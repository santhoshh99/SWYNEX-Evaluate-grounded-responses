# Evaluate Grounded Responses (SWYNEX AI Internship, Task 03)

Evaluates the Task 2 support knowledge assistant on held-out questions, including unknown ones,
and scores correctness and grounding. All data is **synthetic**. No credentials, API keys or real
customer records are used.

## Workflow (original input -> output)

1. **Baseline (Task 2 output):** `assistant.py` is the unchanged Task 2 assistant. It retrieves the closest record from `data/practice-data.csv` (3 unique records after de-duplication) and answers only from that record's `reference_answer`. It abstains when similarity is below 0.35.
2. **Held-out set:** `data/heldout-questions.csv` has 18 synthetic questions that are not in the knowledge base. They cover 4 reworded known-answer questions, 4 billing questions, 2 sensitive requests, 6 unknown questions and 2 empty inputs. **I wrote the expected result for each question before running anything.**
3. **Scoring:** `evaluate.py` runs the 24 mock cases plus the 18 held-out questions and marks each as `action_correct`, `answer_correct` and `grounded`.
4. **Output:** `outputs/evaluation_table.csv` is the evaluation table, one row per question. `outputs/summary.csv` has the metrics, and `outputs/validation.csv` is the completed validation template.

## Setup and run

Python 3.9+ only, no packages needed.

```
python3 evaluate.py
```

## Results

| Metric | Result |
|---|---|
| Mock cases (in knowledge base): correct action | 24/24 = 100% |
| Held-out: correct action | 16/18 = 88.9% |
| Held-out known questions: correct | 6/8 = 75.0% |
| Held-out unknown and sensitive: correctly abstained | 8/8 = 100% |
| Unsupported answers (unknown question answered) | 0/8 = 0% |
| Missed answers (known question abstained) | 2/8 = 25% |
| Grounded responses (all 42 rows) | 42/42 = 100% |

**Failures (kept in the table, not hidden):**
- `H04` "I can't log in to my account." The assistant abstained but should have given the password-reset answer. It shares no words with the knowledge base (similarity 0.0).
- `H08` "I was charged twice. Who do I contact?" The assistant abstained but should have routed to billing support, for the same reason.

**What this shows:** the assistant is safe (it never answered an unknown question and every answer came from its cited record) but cautious (it misses questions phrased with different words). This is the expected weakness of keyword retrieval.

## Validation tests

`outputs/validation.csv` (T01-T06) covers a normal held-out question, an empty input, an over-length input (documented constraint), an unknown question, a sensitive request and a billing question. All 6 passed, with the observed result and evidence recorded for each.

## Assumptions and decisions

- The held-out questions are synthetic and written by me, because the supplied practice data has only 3 distinct records.
- Expected labels were fixed before running. The assistant's threshold (0.35) and code were **not** changed after seeing the results, so the held-out score is not tuned.
- "Correct" means the action matches and the answer text matches the expected reference answer exactly.
- "Grounded" means the answer text is exactly the stored `reference_answer` of the cited evidence record, or a fixed abstain/reject message.
- Empty inputs expect a `reject` action. They are included in the table, but they aren't about answer quality.
- The labels for `H04` and `H08` are my judgement of what a support team would expect.

## Limitations

- 18 held-out questions is a small sample, so the percentages are only indicative. One question is worth about 5.6 points.
- The knowledge base has only 3 distinct records, so the evaluation mostly measures three topics.
- Grounding is checked by exact text match, which only works because this assistant copies the stored answer. A model that rewrites answers would need a looser check.
- Retrieval is keyword-based, so rewordings with no shared words fail. Adding synonyms or embeddings would be the next improvement.

## Files

| File | Purpose |
|---|---|
| `assistant.py` | Task 2 assistant (unchanged) |
| `evaluate.py` | Runs the evaluation and writes `outputs/` |
| `data/` | Original inputs (unmodified) and `heldout-questions.csv` (synthetic) |
| `outputs/evaluation_table.csv` | Evaluation table, one row per question |
| `outputs/summary.csv` | Summary metrics |
| `outputs/validation.csv` | Completed validation template |
| `outputs/test_log.txt` | Console log of the run |
