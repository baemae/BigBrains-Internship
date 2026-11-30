import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise SystemExit("Missing GEMINI_API_KEY. Add it to your .env file.")

client = genai.Client(api_key=API_KEY)
MODEL = "gemini-3.5-flash-lite"   # check the docs for the current model name

# ---------- Fictional data (no real database) ----------
ORDERS = {
    "ORD-101": {"status": "Shipped", "item": "Wireless Mouse", "delivery_date": "2026-12-02"},
    "ORD-102": {"status": "Delivered", "item": "Mechanical Keyboard", "delivery_date": "2026-11-20"},
    "ORD-103": {"status": "Processing", "item": "USB-C Hub", "delivery_date": "2026-12-05"},
}

PRODUCTS = {
    "wireless mouse": 2500,
    "mechanical keyboard": 8900,
    "usb-c hub": 4200,
    "laptop stand": 3100,
}


# ---------- Tools: normal Python functions the app controls ----------
def check_order_status(order_id: str) -> dict:
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        return {"error": f"No order found with ID {order_id}."}
    return {"order_id": order_id.strip().upper(), **order}


def get_product_price(product_name: str) -> dict:
    price = PRODUCTS.get(product_name.strip().lower())
    if price is None:
        return {"error": f"No product named '{product_name}' was found."}
    return {"product": product_name, "price_pkr": price}


# Only functions listed here can ever be executed
TOOL_REGISTRY = {
    "check_order_status": check_order_status,
    "get_product_price": get_product_price,
}

# ---------- Tool definitions: what the LLM is told about ----------
tool_definitions = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="check_order_status",
            description="Get the status, item and delivery date of a customer order using its order ID.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "order_id": types.Schema(
                        type=types.Type.STRING,
                        description="The order ID, for example ORD-101",
                    )
                },
                required=["order_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="get_product_price",
            description="Get the price in Pakistani rupees of a product in the store by its name.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "product_name": types.Schema(
                        type=types.Type.STRING,
                        description="The product name, for example wireless mouse",
                    )
                },
                required=["product_name"],
            ),
        ),
    ]
)

SYSTEM_PROMPT = (
    "You are a helpful customer support assistant for an online store. "
    "Use the available tools when you need order or price information. "
    "If a tool returns an error or no result, tell the user honestly that the "
    "information was not found. Never invent order details or prices. "
    "Questions unrelated to the store can be answered normally without tools."
)

config = types.GenerateContentConfig(
    system_instruction=SYSTEM_PROMPT,
    tools=[tool_definitions],
    # We run the tool loop ourselves so every step is visible
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

def generate_with_retry(**kwargs):
    """Retry when the server is busy (503) or rate-limited (429)."""
    delays = [3, 6, 12, 24, 40]
    for delay in delays + [None]:
        try:
            return client.models.generate_content(**kwargs)
        except errors.APIError as e:
            if e.code in (429, 500, 503) and delay is not None:
                print(f"[Server busy ({e.code}), retrying in {delay}s...]")
                time.sleep(delay)
            else:
                raise

def run_assistant(user_message: str) -> str:
    print("=" * 70)
    print(f"User: {user_message}")

    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]

    for round_num in range(5):  # safety limit on tool rounds
        # 1. Send the conversation to the LLM
        response = generate_with_retry(model=MODEL, contents=contents, config=config)
        model_content = response.candidates[0].content
        parts = model_content.parts or []
        calls = [p.function_call for p in parts if p.function_call]

        # 2. No tool requested -> this is the final answer
        if not calls:
            if round_num == 0:
                print("[No tool needed]")
            return response.text

        # 3. The LLM requested one or more tools
        contents.append(model_content)  # keep the model's request unchanged in the history
        result_parts = []
        for call in calls:
            args = dict(call.args)
            print(f"[LLM requested tool] {call.name}({args})")

            # 4. OUR application decides whether and how to run the function
            func = TOOL_REGISTRY.get(call.name)
            if func is None:
                result = {"error": f"Unknown tool: {call.name}"}
            else:
                try:
                    result = func(**args)
                except TypeError:
                    result = {"error": "Invalid arguments for this tool."}
            print(f"[App executed function] result = {result}")

            result_parts.append(
                types.Part.from_function_response(name=call.name, response={"result": result})
            )

        # 5. Send the tool result back so the LLM can write the final answer
        contents.append(types.Content(role="user", parts=result_parts))

    return "Stopped: too many tool rounds."


TEST_REQUESTS = [
    "Where is order ORD-101?",                                   # needs order tool
    "How much does the mechanical keyboard cost?",               # needs price tool
    "What is the capital of France?",                            # no tool needed
    "What is the status of order ORD-999?",                      # invalid order ID
    "Is ORD-102 delivered, and how much is a laptop stand?",     # two tools in one request
]


def main():
    for request in TEST_REQUESTS:
        try:
            print(f"[Final response] {run_assistant(request)}\n")
        except Exception as e:
            print(f"[Error] Request failed: {e}\n")

    print("Now try your own requests (type 'exit' to quit).")
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if user_input:
            try:
                print(f"[Final response] {run_assistant(user_input)}")
            except Exception as e:
                print(f"[Error] Request failed: {e}")


if __name__ == "__main__":
    main()