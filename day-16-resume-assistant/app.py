import os
import re
import sys
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # same string as your earlier days
MIN_WORDS = 40

# ---------- Structured output schema ----------
class BulletRewrite(BaseModel):
    original: str
    improved: str
    reason: str

class ResumeReview(BaseModel):
    is_resume: bool
    overall_score: int
    strengths: list[str]
    issues: list[str]
    missing_sections: list[str]
    bullet_rewrites: list[BulletRewrite]
    job_match_score: int | None
    job_match_notes: str | None

SYSTEM_PROMPT = """You are a professional resume reviewer for students and junior job seekers.
Rules:
- Use ONLY information in the resume. Never invent skills, jobs, dates, employers, degrees or numbers.
- If an improved bullet needs a metric you do not have, use a placeholder such as [X%] or [N users]
  for the candidate to fill in. Never write a made-up number.
- "original" must be copied exactly from the resume text.
- Rewrite at most the 3 weakest bullets. Start each improved bullet with a strong action verb.
- If the text is not a resume, set is_resume=false, overall_score=0 and leave the lists empty.
- missing_sections: standard sections that are absent (e.g. Education, Skills, Contact, Projects).
  Do not list a section that is present.
- If no job description is provided, set job_match_score and job_match_notes to null. Do not guess.
- If a job description is provided, base job_match_score (0-100) only on requirements visible in both texts.
- overall_score (0-100) reflects clarity, impact and structure."""

# ---------- API call with retry ----------
def call_model(contents, retries=5):
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        response_mime_type="application/json",
        response_schema=ResumeReview,
        temperature=0.2,
    )
    delay = 3
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"[API error, retrying in {delay}s: {e}]")
            time.sleep(delay)
            delay *= 2

# ---------- Guardrails ----------
NUM = re.compile(r"\d+(?:[.,]\d+)*%?")

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()

def numbers(s: str) -> set:
    return set(NUM.findall(s))

def apply_guardrails(review: ResumeReview, resume: str, has_job: bool):
    warnings = []
    review.overall_score = max(0, min(100, review.overall_score))

    # Guardrail 1: drop rewrites whose "original" is not really in the resume
    # Guardrail 2: drop rewrites that introduce numbers not in the original bullet
    safe = []
    resume_norm = norm(resume)
    for b in review.bullet_rewrites:
        if norm(b.original) not in resume_norm:
            warnings.append(f"Dropped a rewrite: original text not found in resume ('{b.original[:40]}...')")
            continue
        invented = numbers(b.improved) - numbers(b.original)
        if invented:
            warnings.append(f"Dropped a rewrite: it invented numbers {sorted(invented)}")
            continue
        safe.append(b)
    review.bullet_rewrites = safe

    # Guardrail 3: no job description -> no match score, enforced in code
    if not has_job:
        review.job_match_score = None
        review.job_match_notes = None
    return review, warnings

# ---------- Main analysis ----------
def analyze(resume_text: str, job_text: str | None = None):
    """Returns (review or None, list of warnings/messages)."""
    # Guardrail 0: input validation before spending an API call
    if len(resume_text.split()) < MIN_WORDS:
        return None, [f"Input is too short to be a resume (need at least {MIN_WORDS} words). Nothing to review."]

    contents = f"RESUME:\n{resume_text}\n\n"
    contents += f"JOB DESCRIPTION:\n{job_text}" if job_text else "JOB DESCRIPTION: not provided"
    review = call_model(contents).parsed

    if review is None or not review.is_resume:
        return None, ["This text does not look like a resume, so I can't review it."]
    return apply_guardrails(review, resume_text, bool(job_text))

def print_report(review: ResumeReview, warnings: list):
    print(f"\nOverall score: {review.overall_score}/100")
    print("\nStrengths:")
    for s in review.strengths: print(f"  + {s}")
    print("\nIssues:")
    for s in review.issues: print(f"  - {s}")
    print("\nMissing sections:", ", ".join(review.missing_sections) or "none")
    print("\nSuggested bullet rewrites:")
    for b in review.bullet_rewrites:
        print(f"  Before: {b.original}\n  After:  {b.improved}\n  Why:    {b.reason}\n")
    if review.job_match_score is None:
        print("Job match: N/A (no job description provided)")
    else:
        print(f"Job match: {review.job_match_score}/100\n  {review.job_match_notes}")
    for w in warnings:
        print(f"[Guardrail] {w}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: uv run day-16-resume-assistant/app.py resume.txt [job_description.txt]")
        sys.exit(1)
    resume = open(sys.argv[1], encoding="utf-8").read()
    job = open(sys.argv[2], encoding="utf-8").read() if len(sys.argv) > 2 else None
    review, warnings = analyze(resume, job)
    if review is None:
        print("\n".join(warnings))
    else:
        print_report(review, warnings)