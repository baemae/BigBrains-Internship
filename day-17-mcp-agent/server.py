from mcp.server.fastmcp import FastMCP

mcp = FastMCP("university-assistant")

COURSES = {
    "CS-101": {"title": "Intro to Programming", "credit_hours": 3, "instructor": "Dr. Sana Malik", "fee_per_credit_pkr": 9000},
    "CS-201": {"title": "Data Structures", "credit_hours": 4, "instructor": "Mr. Usman Tariq", "fee_per_credit_pkr": 9500},
    "AI-301": {"title": "Intro to Generative AI", "credit_hours": 3, "instructor": "Ms. Hina Raza", "fee_per_credit_pkr": 12000},
}
SEATS = {"CS-101": 12, "CS-201": 0, "AI-301": 5}
PENDING_REQUESTS = []  # enrollment requests waiting for staff approval


def _code(course_code: str) -> str:
    return course_code.strip().upper()


@mcp.tool()
def get_course_info(course_code: str) -> dict:
    """Get the title, credit hours, instructor and fee per credit hour (PKR) of a course, e.g. CS-101."""
    course = COURSES.get(_code(course_code))
    if course is None:
        return {"found": False, "error": f"No course found with code {course_code}."}
    return {"found": True, "course_code": _code(course_code), **course}


@mcp.tool()
def check_seats(course_code: str) -> dict:
    """Check how many seats are still available in a course."""
    code = _code(course_code)
    if code not in SEATS:
        return {"found": False, "error": f"No seat record for {course_code}."}
    return {"found": True, "course_code": code, "seats_left": SEATS[code]}


@mcp.tool()
def calculate_fee(credit_hours: int, fee_per_credit_pkr: float) -> dict:
    """Calculate the total course fee in PKR = credit hours x fee per credit hour."""
    if credit_hours <= 0 or fee_per_credit_pkr <= 0:
        return {"error": "credit_hours and fee_per_credit_pkr must be positive numbers."}
    return {"credit_hours": credit_hours, "fee_per_credit_pkr": fee_per_credit_pkr,
            "total_fee_pkr": credit_hours * fee_per_credit_pkr}


@mcp.tool()
def request_enrollment(student_name: str, course_code: str) -> dict:
    """Submit an enrollment REQUEST for a student. It stays pending until staff approve it."""
    code = _code(course_code)
    if code not in COURSES:
        return {"success": False, "error": f"No course found with code {course_code}."}
    if SEATS.get(code, 0) <= 0:
        return {"success": False, "error": f"No seats left in {code}."}
    PENDING_REQUESTS.append({"student": student_name, "course": code})
    return {"success": True, "status": "pending staff approval", "student": student_name, "course": code}


if __name__ == "__main__":
    mcp.run(transport="stdio")  # do not print() here: stdout is used by the protocol