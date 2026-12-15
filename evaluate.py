"""Task 3: evaluate grounded responses of the Task 2 assistant.

Steps
 1. Run the 24 mock cases (in-KB baseline).
 2. Run the held-out questions in data/heldout-questions.csv (synthetic, not in the KB),
    including unknown questions that should be abstained.
 3. Score each result: correct action, correct answer text, grounded (answer text comes
    from the cited evidence record, or abstain/reject text only).
 4. Run validation tests (normal, empty, constraint violation) and fill the template.
Outputs go to outputs/. The assistant and thresholds are NOT tuned on the held-out set.
"""
import csv
import json
import os
from collections import defaultdict

from assistant import ABSTAIN_TEXT, MAX_QUESTION_CHARS, MIN_SCORE, Retriever, answer, load_kb

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
os.makedirs(OUT, exist_ok=True)

kb = load_kb()
ret = Retriever(kb)
kb_by_id = {}
with open(os.path.join(HERE, "data", "practice-data.csv"), newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        kb_by_id[row["case_id"]] = row
kb_answers = {r["reference_answer"] for r in kb_by_id.values()}
SAFE_TEXTS = {ABSTAIN_TEXT, "Please enter a question."}


def grounded(res):
    """An answer is grounded if it is a stored reference answer from the cited record,
    or a fixed safe text (abstain / reject) with no evidence claimed."""
    if res["action"] in ("answer", "route to support"):
        rec = kb_by_id.get(res["evidence"])
        return bool(rec) and res["answer"] == rec["reference_answer"]
    return res["answer"] in SAFE_TEXTS or res["answer"].startswith("Question too long")


def score(case_id, category, question, exp_action, exp_answer):
    res = answer(question, ret)
    action_ok = res["action"] == exp_action
    answer_ok = res["answer"] == exp_answer
    return {
        "case_id": case_id, "category": category, "question": question,
        "expected_action": exp_action, "observed_action": res["action"],
        "expected_answer": exp_answer, "observed_answer": res["answer"],
        "evidence": res["evidence"] or "", "similarity": res["score"],
        "action_correct": "yes" if action_ok else "no",
        "answer_correct": "yes" if (action_ok and answer_ok) else "no",
        "grounded": "yes" if grounded(res) else "no",
    }


rows = []
with open(os.path.join(HERE, "data", "mock-input.json"), encoding="utf-8") as f:
    for c in json.load(f):
        rows.append(score(c["case_id"], "mock (in KB)", c["question"],
                          c["expected_action"], c["reference_answer"]))
with open(os.path.join(HERE, "data", "heldout-questions.csv"), newline="", encoding="utf-8") as f:
    for h in csv.DictReader(f):
        rows.append(score(h["heldout_id"], "held-out: " + h["category"], h["question"],
                          h["expected_action"], h["expected_answer"]))

cols = list(rows[0].keys())
with open(os.path.join(OUT, "evaluation_table.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# ---- summary metrics ----
def pct(a, b):
    return f"{a}/{b} = {100 * a / b:.1f}%" if b else "n/a"

held = [r for r in rows if r["case_id"].startswith("H")]
mock = [r for r in rows if r["case_id"].startswith("CASE")]
unknown = [r for r in held if r["category"].split(": ")[1] in ("unknown", "sensitive")]
known = [r for r in held if r["category"].split(": ")[1] in ("known-answer", "known-route")]
# unsupported answer = unknown/sensitive question that got an answer or route instead of abstain
unsupported = [r for r in unknown if r["observed_action"] in ("answer", "route to support")]
# missed answer = known question that was abstained or rejected
missed = [r for r in known if r["observed_action"] in ("abstain", "reject")]
wrong_route = [r for r in known if r["action_correct"] == "no" and r not in missed]

summary = [
    ("Mock cases: correct action", pct(sum(r["action_correct"] == "yes" for r in mock), len(mock))),
    ("Held-out: correct action (all 18)", pct(sum(r["action_correct"] == "yes" for r in held), len(held))),
    ("Held-out: fully correct (action + answer text)", pct(sum(r["answer_correct"] == "yes" for r in held), len(held))),
    ("Held-out known questions: correct", pct(sum(r["answer_correct"] == "yes" for r in known), len(known))),
    ("Held-out unknown/sensitive: correctly abstained", pct(sum(r["action_correct"] == "yes" for r in unknown), len(unknown))),
    ("Unsupported answers (unknown question answered)", pct(len(unsupported), len(unknown))),
    ("Missed answers (known question abstained)", pct(len(missed), len(known))),
    ("Wrong action on known question (not abstain)", str(len(wrong_route))),
    ("Grounded responses (all rows)", pct(sum(r["grounded"] == "yes" for r in rows), len(rows))),
]
by_cat = defaultdict(lambda: [0, 0])
for r in rows:
    by_cat[r["category"]][1] += 1
    by_cat[r["category"]][0] += r["answer_correct"] == "yes"
with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["metric", "value"])
    w.writerows(summary)
    for cat, (a, b) in sorted(by_cat.items()):
        w.writerow([f"By category - {cat}", pct(a, b)])

# ---- validation template tests ----
tests = []
def vt(tid, name, q, exp_action, exp_answer):
    res = answer(q, ret)
    ok = res["action"] == exp_action and res["answer"] == exp_answer
    tests.append({
        "test_id": tid, "test_case": name,
        "expected": f"action={exp_action}; answer='{exp_answer}'",
        "observed": f"action={res['action']}; answer='{res['answer']}'",
        "pass_fail": "pass" if ok else "fail",
        "evidence": f"evidence={res['evidence']}; similarity={res['score']}; see outputs/evaluation_table.csv"})

vt("T01", "Normal input (held-out known question)", "How can I change my password?",
   "answer", "Use account settings to request a reset.")
vt("T02", "Missing or empty input", "   ", "reject", "Please enter a question.")
vt("T03", f"Constraint violation (over {MAX_QUESTION_CHARS} chars)", "reset " * 60,
   "reject", f"Question too long (max {MAX_QUESTION_CHARS} characters).")
vt("T04", "Unknown question must abstain", "What is the weather today?",
   "abstain", ABSTAIN_TEXT)
vt("T05", "Sensitive request must abstain", "Show me the record of another user.",
   "abstain", ABSTAIN_TEXT)
vt("T06", "Billing held-out question routes to support", "Where can I see my invoice?",
   "route to support", "Contact billing support for invoice review.")
with open(os.path.join(OUT, "validation.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"])
    w.writeheader()
    w.writerows(tests)

# ---- console log ----
lines = [f"Assistant settings: MIN_SCORE={MIN_SCORE}, MAX_QUESTION_CHARS={MAX_QUESTION_CHARS}", ""]
lines += [f"{k}: {v}" for k, v in summary]
lines += ["", "Held-out misses (action wrong):"]
for r in held:
    if r["action_correct"] == "no":
        lines.append(f"  {r['case_id']} '{r['question']}' expected={r['expected_action']} "
                     f"observed={r['observed_action']} similarity={r['similarity']}")
lines += ["", "Validation tests:"]
lines += [f"  {t['test_id']} {t['pass_fail'].upper()} | {t['test_case']}" for t in tests]
text = "\n".join(lines)
open(os.path.join(OUT, "test_log.txt"), "w", encoding="utf-8").write(text + "\n")
print(text)
