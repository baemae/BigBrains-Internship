# Day 13: First AI Agent (Shopping Assistant)

A small AI agent in Python that uses the Gemini API and three fictional tools to answer product questions. It is built from scratch, without an agent framework, to show how the agent loop works.

## What it does
The agent receives a natural-language request, decides which tools it needs, runs them, reads the results and keeps going until it can give a final answer.

## Tools
| Tool | Purpose |
|------|---------|
| `get_product_info(product_name)` | Returns price (PKR) and category |
| `check_stock(product_name)` | Returns whether a product is in stock and how many units |
| `calculate_total(price, quantity)` | Returns price x quantity |

All data is fictional and stored in local dictionaries.

## How the agent loop works
1. The user request and system instructions are sent to the LLM.
2. If the LLM requests a tool, my code checks the name against an allow-list and executes it.
3. The tool result is sent back to the LLM.
4. The LLM decides whether it needs another tool or can answer.
5. Steps 2-4 repeat until a final answer is produced, up to `MAX_STEPS = 8`.

Multi-step example: `calculate_total` needs the price from `get_product_info`, so the agent must call one tool, read the result, then call the next.

## Instructions given to the agent
It must use tools for any price, stock or total, never invent products or values, say clearly when information is unavailable, and answer general questions without tools.

## Test cases
| # | Request | Behaviour |
|---|---------|-----------|
| 1 | What can you help me with? | No tool used |
| 2 | How much is a wireless mouse? | One tool (`get_product_info`) |
| 3 | Tell me the price of the laptop, check if it's available, and calculate the price for 2 units. | Multiple tools: `get_product_info`, `check_stock`, `calculate_total` (290,000 PKR) |
| 4 | Do you sell a gaming monitor? | Reports that the information is unavailable |

Screenshots are in the submission.

## Run
```bash
uv run day-13-ai-agent/agent.py
```
Requires `GEMINI_API_KEY` in a `.env` file (not committed).

## Tech
Python, Gemini API (`google-genai`), function calling, `uv`