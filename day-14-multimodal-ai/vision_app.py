import os
import sys
import time
import mimetypes
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"  # use the exact string from your Day 11/13 code

SYSTEM_INSTRUCTION = (
    "You are an image analysis assistant. Answer only from what is visible in the image. "
    "If the answer cannot be determined from the image, say clearly that it is not visible "
    "or cannot be determined. Never guess or invent details."
)

config = types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION)

def load_image(path: str) -> types.Part:
    mime_type, _ = mimetypes.guess_type(path)
    if mime_type is None or not mime_type.startswith("image/"):
        raise ValueError(f"'{path}' is not a supported image file (use PNG, JPG or WEBP).")
    with open(path, "rb") as f:
        return types.Part.from_bytes(data=f.read(), mime_type=mime_type)

def ask_about_image(image_path: str, question: str, retries: int = 5) -> str:
    image_part = load_image(image_path)
    delay = 3
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=[image_part, question],
                config=config,
            )
            return response.text
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"[API error: {e}. Retrying in {delay}s...]")
            time.sleep(delay)
            delay *= 2

if __name__ == "__main__":
    # Usage 1: uv run day-14-multimodal-ai/vision_app.py images/receipt.png "What is the total?"
    if len(sys.argv) == 3:
        print(ask_about_image(sys.argv[1], sys.argv[2]))
        sys.exit()

    # Usage 2: interactive
    print("Multimodal assistant (type 'exit' to quit)")
    while True:
        path = input("\nImage path: ").strip().strip('"')
        if path.lower() in {"exit", "quit"}:
            break
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        try:
            print(f"\nAI: {ask_about_image(path, question)}")
        except Exception as e:
            print(f"Error: {e}")