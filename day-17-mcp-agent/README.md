# Day 17: MCP-Powered AI Agent

A university assistant built with the Model Context Protocol.
- `server.py`: MCP server exposing 4 tools (get_course_info, check_seats, calculate_fee, request_enrollment)
- `agent.py`: MCP client + Gemini agent loop that discovers the tools and calls them

## How it works
1. The client starts the server and connects over stdio.
2. It lists the server's tools and gives them to the LLM.
3. The LLM picks a tool; the client calls it through MCP and returns the result.
4. The loop repeats until the LLM answers (max 8 steps).

## Safety
Tools are limited to those the server exposes. `request_enrollment` needs human approval and only creates a pending request. Tool errors are caught and returned to the model.

## Run
`uv add "mcp[cli]" google-genai python-dotenv` then `uv run day-17-mcp-agent/agent.py` (needs GEMINI_API_KEY in .env)