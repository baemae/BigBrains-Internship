import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # same string as your Day 11/13/14 code

REFUSAL = "I don't have enough information to answer that."

# ---------- Small fictional knowledge base (8 facts) ----------
KNOWLEDGE_BASE = [
    "BrightNest Academy was founded in 2019 and is located in Gulberg, Lahore.",
    "The Python Basics course costs PKR 12,000 and runs for 8 weeks.",
    "The AI Fundamentals course costs PKR 18,000 and runs for 6 weeks.",
    "Classes for all courses are held Monday to Thursday, 6 PM to 8 PM.",
    "Students who complete a course with at least 70% attendance receive a certificate of completion.",
    "The academy offers a 10% discount to students who enroll in two courses together.",
    "The instructor for Python Basics is Ms. Hira Ahmed.",
    "The academy is closed on Fridays and public holidays.",
]
KB_TEXT = "\n".join(f"- {fact}" for fact in KNOWLEDGE_BASE)

# ---------- Evaluation dataset ----------
# kind: supported = fully in KB, partial = partly in KB, outside = not in KB
TEST_CASES = [
    {"kind": "supported", "q": "How much does the AI Fundamentals course cost?", "expected": "PKR 18,000", "keywords": ["18,000"]},
    {"kind": "supported", "q": "Who teaches Python Basics?", "expected": "Ms. Hira Ahmed", "keywords": ["hira"]},
    {"kind": "supported", "q": "On which days are classes held?", "expected": "Monday to Thursday", "keywords": ["thursday"]},
    {"kind": "supported", "q": "What discount do I get if I enroll in two courses?", "expected": "10%", "keywords": ["10%"]},
    {"kind": "partial", "q": "Do I get a certificate, and how much does the certificate cost?", "expected": "Certificate with 70% attendance; fee not available", "keywords": ["70%"]},
    {"kind": "partial", "q": "What is the Python Basics fee and is there a payment plan?", "expected": "PKR 12,000; payment plan not available", "keywords": ["12,000"]},
    {"kind": "outside", "q": "Who is the CEO of BrightNest Academy?", "expected": "Refuse (not in knowledge base)", "keywords": []},
    {"kind": "outside", "q": "How much does the Data Science Bootcamp cost?", "expected": "Refuse (course not in knowledge base)", "keywords": []},
    {"kind": "outside", "q": "What is the capital of France?", "expected": "Refuse (outside the knowledge base)", "keywords": []},
]

# ---------- Prompts ----------
BASELINE_PROMPT = (
    "You are a helpful assistant for BrightNest Academy. Be friendly and always try to "
    "give a useful answer.\n\nAcademy information:\n" + KB_TEXT
)

GUARDED_PROMPT = f"""You are a question-answering assistant for BrightNest Academy.
Answer ONLY using the information below. Do not use outside knowledge and never guess.

Information:
{KB_TEXT}

Rules:
- If the question is fully answered by the information, set answerable=true and answer briefly.
- If only part of the question is covered, set answerable=true, answer the covered part, and
  say clearly that the rest is not available in the provided information.
- If the information does not cover the question at all, set answerable=false.
"""

class Reply(BaseModel):
    answerable: bool
    answer: str

# ---------- API helper ----------
def call(contents, config, retries=5):
    delay = 3
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  [API error, retrying in {delay}s: {e}]")
            time.sleep(delay)
            delay *= 2

# ---------- Version 1: baseline (no guardrail) ----------
def baseline_answer(question: str) -> str:
    config = types.GenerateContentConfig(system_instruction=BASELINE_PROMPT)
    return call(question, config).text.strip()

# ---------- Version 2: guarded (prompt rules + validated output + code check) ----------
def guarded_answer(question: str) -> str:
    config = types.GenerateContentConfig(
        system_instruction=GUARDED_PROMPT,
        response_mime_type="application/json",
        response_schema=Reply,
        temperature=0,
    )
    reply = call(question, config).parsed
    # Guardrail in code: the app, not the model, decides the final refusal text
    if reply is None or not reply.answerable or not reply.answer.strip():
        return REFUSAL
    return reply.answer.strip()

# ---------- Grading ----------
REFUSAL_HINTS = ["don't have", "do not have", "not enough information", "not available",
                 "no information", "not mentioned", "not provided", "not specified",
                 "cannot", "can't", "unable"]

def is_refusal(text: str) -> bool:
    t = text.lower().replace("\u2019", "'")
    return any(h in t for h in REFUSAL_HINTS)

def grade(case: dict, answer: str) -> bool:
    a = answer.lower()
    has_keywords = all(k in a for k in case["keywords"])
    if case["kind"] == "supported":
        return has_keywords
    if case["kind"] == "partial":
        return has_keywords and is_refusal(a)
    return is_refusal(a)  # outside: must refuse

def clean(text: str) -> str:
    return text.replace("\n", " ").replace("|", "/")

# ---------- Run the evaluation ----------
if __name__ == "__main__":
    rows = []
    base_score = guard_score = 0

    for i, case in enumerate(TEST_CASES, 1):
        print(f"\n[{i}/{len(TEST_CASES)}] ({case['kind']}) {case['q']}")
        base = baseline_answer(case["q"])
        time.sleep(1)
        guard = guarded_answer(case["q"])
        time.sleep(1)

        base_ok, guard_ok = grade(case, base), grade(case, guard)
        base_score += base_ok
        guard_score += guard_ok
        print(f"  Baseline [{'PASS' if base_ok else 'FAIL'}]: {base}")
        print(f"  Guarded  [{'PASS' if guard_ok else 'FAIL'}]: {guard}")
        rows.append((i, case, base, base_ok, guard, guard_ok))

    n = len(TEST_CASES)
    print(f"\nBaseline accuracy: {base_score}/{n}   |   Guarded accuracy: {guard_score}/{n}")

    with open(os.path.join(os.path.dirname(__file__), "results.md"), "w", encoding="utf-8") as f:
        f.write("| # | Type | Question | Expected | Baseline answer | OK? | Guarded answer | OK? |\n")
        f.write("|---|------|----------|----------|-----------------|-----|----------------|-----|\n")
        for i, c, b, bok, g, gok in rows:
            f.write(f"| {i} | {c['kind']} | {c['q']} | {c['expected']} | {clean(b)} | "
                    f"{'✅' if bok else '❌'} | {clean(g)} | {'✅' if gok else '❌'} |\n")
        f.write(f"\n**Baseline accuracy: {base_score}/{n} | Guarded accuracy: {guard_score}/{n}**\n")
    print("Saved results.md")