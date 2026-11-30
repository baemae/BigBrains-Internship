# Day 14: Multimodal AI Image Assistant

A Python script that sends an image plus a question to a multimodal model (Gemini 3.5 Flash Lite) and prints the answer.

## How it works
The image is read as bytes, wrapped with its MIME type, and sent to the model together with the text question. A system instruction tells the model to answer only from what is visible and to say when the answer cannot be determined.

## Run
```bash
uv run day-14-multimodal-ai/vision_app.py
```
Requires `GEMINI_API_KEY` in `.env` (not committed).

## Tests
Product image description, visual Q&A, receipt extraction to JSON, diagram explanation, missing-information case, vague vs clear prompt.

## Real-world use case
Receipt information extractor (see submission).