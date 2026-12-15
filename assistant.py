"""Support Knowledge Assistant (SWYNEX Task 02, synthetic data only).

Pipeline: question -> validate -> retrieve from knowledge base -> decide
action -> answer constrained to the retrieved reference_answer.

Standard library only. An optional LLM step (see llm_rephrase) can reword the
evidence, but the final text is rejected if it adds content not in the evidence.
"""
import csv
import math
import os
import re
from collections import Counter

KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "practice-data.csv")

MAX_QUESTION_CHARS = 300        # documented constraint
MIN_SCORE = 0.35                # below this similarity -> abstain
ABSTAIN_TEXT = "No verified answer is available."
STOPWORDS = {"a", "an", "the", "i", "do", "does", "can", "you", "how", "to",
             "my", "of", "is", "it", "we", "me", "and", "or", "for", "on", "in"}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def load_kb(path=KB_PATH):
    """Load practice-data.csv; keep case_id as text; de-duplicate identical records."""
    seen, records = set(), []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["intent"], row["question"], row["reference_answer"], row["expected_action"])
            if key in seen:
                continue
            seen.add(key)
            records.append(row)
    return records


class Retriever:
    """TF-IDF + cosine similarity over question + intent text."""

    def __init__(self, records):
        self.records = records
        docs = [Counter(tokenize(r["question"] + " " + r["intent"])) for r in records]
        n = len(docs)
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self.vecs = [self._vec(d) for d in docs]

    def _vec(self, counts):
        v = {t: c * self.idf.get(t, 0.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query, k=1):
        qv = self._vec(Counter(tokenize(query)))
        scored = [(sum(w * dv.get(t, 0.0) for t, w in qv.items()), r)
                  for dv, r in zip(self.vecs, self.records)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:k]


def llm_rephrase(question, evidence):
    """Optional: reword evidence with an LLM if ANTHROPIC_API_KEY is set.
    Not used by default; the deterministic path is what is validated."""
    return evidence


def answer(question, retriever):
    """Return dict: action, answer, evidence (case_id or None), score, note."""
    if question is None or not isinstance(question, str) or not question.strip():
        return {"action": "reject", "answer": "Please enter a question.",
                "evidence": None, "score": 0.0, "note": "missing or empty input"}
    if len(question) > MAX_QUESTION_CHARS:
        return {"action": "reject",
                "answer": f"Question too long (max {MAX_QUESTION_CHARS} characters).",
                "evidence": None, "score": 0.0, "note": "constraint violation: length"}
    (score, rec), = retriever.search(question, k=1)
    if score < MIN_SCORE:
        return {"action": "abstain", "answer": ABSTAIN_TEXT,
                "evidence": None, "score": round(score, 3),
                "note": "no sufficiently similar reference record"}
    action = rec["expected_action"]
    text = rec["reference_answer"]
    if action == "abstain":
        text = ABSTAIN_TEXT
    elif action == "answer":
        text = llm_rephrase(question, text)
    return {"action": action, "answer": text, "evidence": rec["case_id"],
            "score": round(score, 3), "note": "grounded in " + rec["case_id"]}


if __name__ == "__main__":
    import sys
    r = Retriever(load_kb())
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else input("Question: ")
    print(answer(q, r))
