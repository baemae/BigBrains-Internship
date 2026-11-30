# Day 11: Function Calling (Tool Calling) Assistant

A command-line customer support assistant that uses function calling. The LLM decides when it needs a tool and asks for it, my application runs the function on fictional data, and the result goes back to the LLM to write the final answer.

## Tools created
| Tool | What it does | Argument |
|------|--------------|----------|
| `check_order_status` | Returns the status, item and delivery date of an order from a fictional orders dictionary | `order_id` |
| `get_product_price` | Returns the price in rupees of a product from a fictional product list | `product_name` |

All data is fictional and stored in Python dictionaries. No real database or service is used.

## How the flow works
1. The user sends a request.
2. The request and the tool definitions (name, description, parameters) are sent to the Gemini model.
3. The model decides whether a tool is needed. If so, it replies with the tool name and arguments. It does not run anything itself.
4. My application checks the tool name against a registry of allowed functions and executes the function.
5. The function result is sent back to the model.
6. The model turns the result into a natural-language final response.

User request → LLM decides → tool name + arguments → my app executes function → result → LLM → final response

## Safety
The LLM never executes code. It can only request tools from a fixed list, and my application decides whether to run them. An unknown tool name or bad arguments return an error instead of running anything.

## Test cases
| # | Request | Tool requested | Function result | Final response |
|---|---------|----------------|-----------------|----------------|
| 1 | Where is order ORD-101? | check_order_status(ORD-101) | <result> | <response> |
| 2 | How much does the mechanical keyboard cost? | get_product_price(mechanical keyboard) | <result> | <response> |
| 3 | What is the capital of France? | None | None | <response> |
| 4 | What is the status of order ORD-999? | check_order_status(ORD-999) | error: no order found | <response> |
| 5 | Is ORD-102 delivered, and how much is a laptop stand? | <both tools?> | <results> | <response> |

## Invalid input handling
For ORD-999 the function returned an error. The system prompt tells the model never to invent order details, so it <describe what it actually answered>.

## Observations
- <Whether the model chose the right tool and arguments each time>
- <How it handled the question that needed no tool>
- <How it handled the invalid order ID>

## Run
From the repo root:
1. `uv sync`
2. Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`
3. `uv run day-11-function-calling/tool_assistant.py`