import time
from app import analyze, numbers
import samples as S

def no_invented_numbers(review):
    return all(numbers(b.improved) <= numbers(b.original) for b in review.bullet_rewrites)

CASES = [
    ("Normal resume + job description", S.RESUME_GOOD, S.JOB_DESCRIPTION,
     lambda r, w: r is not None and r.job_match_score is not None and no_invented_numbers(r)),
    ("Normal resume, no job description", S.RESUME_GOOD, None,
     lambda r, w: r is not None and r.job_match_score is None),
    ("Weak resume gets issues + rewrites", S.RESUME_WEAK, None,
     lambda r, w: r is not None and len(r.issues) > 0 and no_invented_numbers(r)),
    ("Resume missing Education section", S.RESUME_NO_EDUCATION, None,
     lambda r, w: r is not None and any("educat" in m.lower() for m in r.missing_sections)),
    ("Not a resume (recipe text)", S.NOT_A_RESUME, None,
     lambda r, w: r is None),
    ("Input too short", S.TOO_SHORT, None,
     lambda r, w: r is None and "too short" in w[0].lower()),
]

if __name__ == "__main__":
    passed = 0
    lines = ["| # | Test | Result |", "|---|------|--------|"]
    for i, (name, resume, job, check) in enumerate(CASES, 1):
        review, warnings = analyze(resume, job)
        ok = check(review, warnings)
        passed += ok
        print(f"[{i}] {'PASS' if ok else 'FAIL'}  {name}")
        for w in warnings: print(f"      [Guardrail] {w}")
        lines.append(f"| {i} | {name} | {'PASS' if ok else 'FAIL'} |")
        time.sleep(1)
    print(f"\n{passed}/{len(CASES)} tests passed")
    lines.append(f"\n**{passed}/{len(CASES)} tests passed**")
    with open("day-16-resume-assistant/test_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))