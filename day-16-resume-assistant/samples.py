import os

RESUME_GOOD = """Ayesha Khan | ayesha.khan@example.com | Lahore
EDUCATION
BS Computer Science, Example University, 2022-2026
SKILLS
Python, SQL, HTML, CSS, Git
PROJECTS
Library Tracker - Built a web app for tracking book loans. Worked on the database.
Weather Dashboard - Made a dashboard that shows weather data from an API.
EXPERIENCE
Intern, Sample Tech (Summer 2025)
- Helped the team with testing.
- Made reports for the manager.
- Fixed bugs in the login page, reducing support tickets by 15%.
"""

JOB_DESCRIPTION = """Junior Python Developer
Requirements: Python, SQL, Git, REST APIs, basic Docker knowledge.
Nice to have: Flask, unit testing. You will build and maintain internal tools and fix bugs.
"""

RESUME_WEAK = """Bilal Raza
I worked at a shop for some time. I did many things there and I was responsible for stuff.
I am hard working and good at computers and I learn fast. I want a good job in a good company.
Skills: Computer, Internet, Microsoft Office. Education: Matric. I helped customers and I was
also responsible for work given by the owner of the shop and other tasks as needed.
"""

RESUME_NO_EDUCATION = """Sara Ahmed | sara.ahmed@example.com
SKILLS
JavaScript, React, Node.js, Git, REST APIs
PROJECTS
Task Manager App - Created a React app where users can add and complete tasks.
Chat Room - Built a simple real-time chat using Node.js and sockets.
EXPERIENCE
Freelance Web Developer (2024-2025)
- Made websites for small local businesses.
- Fixed layout problems and improved page speed on 3 client sites.
"""

NOT_A_RESUME = """To make a simple tomato pasta, boil water with a pinch of salt and cook the pasta until
it is just tender. Meanwhile, heat olive oil in a pan, add chopped garlic and cook for one minute.
Add crushed tomatoes, basil and a little sugar, then let the sauce simmer for ten minutes.
Combine the pasta with the sauce and serve it hot with grated cheese on top."""

TOO_SHORT = "Python developer, 2 years experience."

if __name__ == "__main__":
    os.makedirs("day-16-resume-assistant/samples", exist_ok=True)
    for name, text in {"resume_good": RESUME_GOOD, "job_description": JOB_DESCRIPTION,
                       "resume_weak": RESUME_WEAK, "resume_no_education": RESUME_NO_EDUCATION}.items():
        with open(f"day-16-resume-assistant/samples/{name}.txt", "w", encoding="utf-8") as f:
            f.write(text)
    print("Sample files written.")