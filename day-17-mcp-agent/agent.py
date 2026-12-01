import asyncio
import json
import os
import sys
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # same string as your earlier days
MAX_STEPS = 8
SENSITIVE_TOOLS = {"request_enrollment"}  # these need human approval before running

SERVER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "server.py")

SYSTEM_INSTRUCTION = """You are a university course assistant.
Use the available tools for course details, seat availability, fees and enrollment requests.
Never guess course data. If a tool reports that something was not found, say the information is unavailable.
For total fees, get the course info first, then use calculate_fee with the returned values.
For enrollment you need the student's name; ask for it if it is missing.
Answer general questions directly without tools. Keep answers short. Prices are in PKR."""

TYPE_MAP = {"string": types.Type.STRING, "integer": types.Type.INTEGER,
            "number": types.Type.NUMBER, "boolean": types.Type.BOOLEAN}


def to_declaration(tool) -> types.FunctionDeclaration:
    """Convert an MCP tool definition into a Gemini function declaration."""
    schema = tool.inputSchema
    props = {
        name: types.Schema(type=TYPE_MAP.get(p.get("type"), types.Type.STRING),
                           description=p.get("description") or p.get("title", ""))
        for name, p in schema.get("properties", {}).items()
    }
    return types.FunctionDeclaration(
        name=tool.name,
        description=tool.description or "",
        parameters=types.Schema(type=types.Type.OBJECT, properties=props,
                                required=schema.get("required", [])),
    )


def generate(contents, config, retries=5):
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


async def run_agent(session: ClientSession, config, user_message: str):
    print("=" * 70)
    print(f"User: {user_message}")
    contents = [types.Content(role="user", parts=[types.Part(text=user_message)])]

    for step in range(1, MAX_STEPS + 1):
        response = generate(contents, config)
        calls = response.function_calls or []

        if not calls:
            if step == 1:
                print("[Agent decided: no tool needed]")
            print(f"[Final answer] {response.text}")
            return

        contents.append(response.candidates[0].content)
        result_parts = []
        for call in calls:
            args = dict(call.args)
            print(f"[Step {step}] Agent chose MCP tool: {call.name}({args})")

            # Permission check for sensitive tools
            if call.name in SENSITIVE_TOOLS:
                answer = input(f"  [Permission] Allow '{call.name}' with {args}? (y/n): ").strip().lower()
                if answer != "y":
                    result = {"error": "The user denied permission to run this tool."}
                    print(f"[Step {step}] Tool result: {result}")
                    result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
                    continue

            try:
                mcp_result = await session.call_tool(call.name, args)
                text = "".join(c.text for c in mcp_result.content if hasattr(c, "text"))
                try:
                    result = json.loads(text)
                except json.JSONDecodeError:
                    result = text
                if mcp_result.isError:
                    result = {"error": text}
            except Exception as e:
                result = {"error": f"Tool call failed: {e}"}

            print(f"[Step {step}] Tool result: {result}")
            result_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))

        contents.append(types.Content(role="user", parts=result_parts))

    print("[Stopped: reached step limit]")


async def main():
    params = StdioServerParameters(command=sys.executable, args=[SERVER_PATH])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print("[MCP] Server started (university-assistant) and connected over stdio")

            tools = (await session.list_tools()).tools
            print(f"[MCP] {len(tools)} tools available:")
            for t in tools:
                first_line = (t.description or "").split(".")[0]
                print(f"   - {t.name}: {first_line}")

            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=[types.Tool(function_declarations=[to_declaration(t) for t in tools])],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )

            demo = [
                "What can you help me with?",
                "Who teaches CS-201?",
                "How much will AI-301 cost in total, and are there any seats left?",
                "Tell me about the course ML-999.",
                "Request enrollment for Ali Hassan in CS-101.",
            ]
            for q in demo:
                await run_agent(session, config, q)

            print("\nNow try your own requests (type 'exit' to quit).")
            while True:
                q = input("\nYou: ").strip()
                if q.lower() in {"exit", "quit"}:
                    break
                if q:
                    await run_agent(session, config, q)


if __name__ == "__main__":
    asyncio.run(main())