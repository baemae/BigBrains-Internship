import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # same model name as your Day 10/11 code
MAX_STEPS = 8               # safety limit on the agent loop

# ---------- Fictional data ----------
PRODUCTS = {
    "laptop": {"name": "Laptop", "price_pkr": 145000, "category": "Computers"},
    "mechanical keyboard": {"name": "Mechanical Keyboard", "price_pkr": 8900, "category": "Accessories"},
    "wireless mouse": {"name": "Wireless Mouse", "price_pkr": 2400, "category": "Accessories"},
}
STOCK = {"laptop": 5, "mechanical keyboard": 0, "wireless mouse": 32}

# ---------- Tools ----------
def get_product_info(product_name: str) -> dict:
    p = PRODUCTS.get(product_name.strip().lower())
    if p is None:
        return {"found": False, "error": f"No product named '{product_name}'."}
    return {"found": True, **p}

def check_stock(product_name: str) -> dict:
    qty = STOCK.get(product_name.strip().lower())
    if qty is None:
        return {"found": False, "error": f"No stock record for '{product_name}'."}
    return {"found": True, "product": product_name, "in_stock": qty > 0, "units": qty}

def calculate_total(price: float, quantity: int) -> dict:
    return {"price": price, "quantity": int(quantity), "total": price * int(quantity)}

TOOLS = {
    "get_product_info": get_product_info,
    "check_stock": check_stock,
    "calculate_total": calculate_total,
}

S = types.Schema
T = types.Type
declarations = [
    types.FunctionDeclaration(
        name="get_product_info",
        description="Get the price (in PKR) and category of a product by name.",
        parameters=S(type=T.OBJECT, required=["product_name"],
                     properties={"product_name": S(type=T.STRING, description="e.g. laptop")}),
    ),
    types.FunctionDeclaration(
        name="check_stock",
        description="Check whether a product is in stock and how many units are available.",
        parameters=S(type=T.OBJECT, required=["product_name"],
                     properties={"product_name": S(type=T.STRING, description="e.g. laptop")}),
    ),
    types.FunctionDeclaration(
        name="calculate_total",
        description="Calculate total cost = price x quantity. Use the price returned by get_product_info.",
        parameters=S(type=T.OBJECT, required=["price", "quantity"],
                     properties={"price": S(type=T.NUMBER, description="Unit price in PKR"),
                                 "quantity": S(type=T.INTEGER, description="Number of units")}),
    ),
]

SYSTEM_INSTRUCTION = """You are a shopping assistant agent for a small electronics store.
Your responsibilities: answer questions about product prices, stock availability and order totals.
Tools available: get_product_info, check_stock, calculate_total.
Rules:
- Use tools for any price, stock or total. Never guess these values.
- Use several tools in sequence when needed (e.g. get the price first, then calculate the total).
- If a tool says a product was not found, tell the user that information is unavailable. Do not invent products, prices or stock.
- For general questions that need no store data, answer directly without tools.
- Keep final answers short and clear. Prices are in PKR."""

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[types.Tool(function_declarations=declarations)],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

def generate_with_retry(contents, retries=5):
    delay = 3
    for attempt in range(retries):
        try:
            return client.models.generate_content(model=MODEL, contents=contents, config=config)
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  [API error: {e}. Retrying in {delay}s...]")
            time.sleep(delay)
            delay *= 2

# ---------- The agent loop ----------
def run_agent(user_message: str) -> str:
    print("=" * 70)
    print(f"User: {user_message}")
    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]

    for step in range(1, MAX_STEPS + 1):
        response = generate_with_retry(contents)
        calls = response.function_calls or []

        if not calls:  # the model decided it is done
            if step == 1:
                print("[Agent decided: no tool needed]")
            print(f"[Final answer] {response.text}")
            return response.text

        contents.append(response.candidates[0].content)  # keep the model turn as returned
        result_parts = []
        for call in calls:
            print(f"[Step {step}] Agent chose tool: {call.name}({dict(call.args)})")
            func = TOOLS.get(call.name)
            result = func(**call.args) if func else {"error": f"Unknown tool {call.name}"}
            print(f"[Step {step}] Tool result: {result}")
            result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=result_parts))

    print("[Stopped: reached step limit]")
    return "Sorry, I couldn't complete that request."

if __name__ == "__main__":
    for q in [
        "What can you help me with?",
        "How much is a wireless mouse?",
        "Tell me the price of the laptop, check if it's available, and calculate the price for 2 units.",
        "Do you sell a gaming monitor?",
    ]:
        run_agent(q)

    print("\nNow try your own requests (type 'exit' to quit).")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            run_agent(q)