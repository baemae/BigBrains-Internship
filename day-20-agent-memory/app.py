import json
import os
import re
import sqlite3
import time
from datetime import datetime

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"       # same string as your earlier days
EMBED_MODEL = "gemini-embedding-001"  # same embedding string as Day 18

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "memory.db")
HISTORY_WINDOW = 12   # short-term memory: only the last N messages are sent to the model
TOP_K = 3             # max memories retrieved per message

SENSITIVE = re.compile(r"password|passcode|\bcvv\b|\botp\b|cnic|passport|\b\d{9,}\b", re.I)

SYSTEM_PROMPT = """You are a friendly personal assistant with memory.
You are given "Relevant long-term memories" about the user. Use them naturally when they help.
Never claim to remember anything that is not in those memories or in the current conversation.

In "new_memories", list durable facts the user explicitly stated about themselves in their LATEST message
that would help in future conversations (name, preferences, goals, projects, study or work habits).
Rules:
- Each memory is one short third-person sentence, e.g. "The user's name is Sara."
- category must be one of: profile, preference, goal, project, other.
- Do NOT save passwords, card or bank numbers, ID numbers, health or medical details, exact addresses,
  one-off questions, things the assistant said, or guesses.
- Do not repeat a memory that is already listed.
- If nothing is worth saving, return an empty list."""


# ---------- Long-term memory store (SQLite) ----------
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT, content TEXT NOT NULL, category TEXT,
            vector TEXT NOT NULL, created_at TEXT NOT NULL)""")


def all_memories():
    with db() as c:
        return c.execute("SELECT * FROM memories ORDER BY id").fetchall()


def add_memory(content, category, vector):
    with db() as c:
        c.execute("INSERT INTO memories (content, category, vector, created_at) VALUES (?, ?, ?, ?)",
                  (content, category, json.dumps(vector.tolist()), datetime.now().strftime("%Y-%m-%d %H:%M")))


def delete_memory(memory_id):
    with db() as c:
        c.execute("DELETE FROM memories WHERE id = ?", (memory_id,))


def delete_all_memories():
    with db() as c:
        c.execute("DELETE FROM memories")


# ---------- API helpers ----------
def with_retry(fn, retries=5):
    delay = 3
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(delay)
            delay *= 2


def embed(texts, task_type):
    resp = with_retry(lambda: client.models.embed_content(
        model=EMBED_MODEL, contents=texts, config=types.EmbedContentConfig(task_type=task_type)))
    arr = np.array([e.values for e in resp.embeddings], dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


# ---------- Retrieval ----------
def retrieve_memories(query, threshold):
    mems = all_memories()
    if not mems:
        return []
    qv = embed([query], "RETRIEVAL_QUERY")[0]
    vectors = np.array([json.loads(m["vector"]) for m in mems], dtype=np.float32)
    scores = vectors @ qv
    order = np.argsort(-scores)[:TOP_K]
    return [(mems[i]["content"], float(scores[i])) for i in order if scores[i] >= threshold]


# ---------- Chat turn ----------
class NewMemory(BaseModel):
    content: str
    category: str


class Turn(BaseModel):
    reply: str
    new_memories: list[NewMemory]


def history_contents(messages):
    window = messages[-HISTORY_WINDOW:]
    while window and window[0]["role"] != "user":  # the history sent must start with a user message
        window = window[1:]
    return [types.Content(role="user" if m["role"] == "user" else "model",
                          parts=[types.Part(text=m["content"])]) for m in window]


def chat_turn(messages, retrieved):
    memory_text = "\n".join(f"- {text}" for text, _ in retrieved) or "(none)"
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT + f"\n\nRelevant long-term memories:\n{memory_text}",
        response_mime_type="application/json", response_schema=Turn, temperature=0.5)
    resp = with_retry(lambda: client.models.generate_content(
        model=MODEL, contents=history_contents(messages), config=config))
    return resp.parsed or Turn(reply=resp.text or "Sorry, something went wrong.", new_memories=[])


def save_new_memories(new_memories):
    saved = []
    for nm in new_memories:
        text = nm.content.strip()
        if not text or SENSITIVE.search(text):  # privacy guardrail in code
            continue
        vec = embed([text], "RETRIEVAL_DOCUMENT")[0]
        existing = all_memories()
        if any(m["content"].lower() == text.lower() or
               float(np.dot(np.array(json.loads(m["vector"])), vec)) > 0.92 for m in existing):
            continue  # skip duplicates
        add_memory(text, nm.category, vec)
        saved.append(text)
    return saved


# ---------- UI ----------
st.set_page_config(page_title="AI Assistant with Memory", page_icon="🧠")
init_db()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("🧠 Memory manager")
    st.caption(f"Short-term memory: {len(st.session_state.messages)} messages in this chat "
               f"(last {HISTORY_WINDOW} are sent to the model)")
    memories = all_memories()
    st.subheader(f"Long-term memories ({len(memories)})")
    if not memories:
        st.write("No memories stored yet.")
    for m in memories:
        col1, col2 = st.columns([5, 1])
        col1.markdown(f"**{m['category']}**: {m['content']}  \n<small>{m['created_at']}</small>",
                      unsafe_allow_html=True)
        if col2.button("🗑️", key=f"del_{m['id']}", help="Delete this memory"):
            delete_memory(m["id"])
            st.rerun()
    if memories:
        confirm = st.checkbox("Confirm delete ALL memories")
        if st.button("Delete all memories", disabled=not confirm):
            delete_all_memories()
            st.rerun()
    st.divider()
    threshold = st.slider("Retrieval similarity threshold", 0.0, 1.0, 0.5, 0.05,
                          help="Lower = recall more memories, higher = stricter")
    if st.button("🆕 New conversation (keeps long-term memory)"):
        st.session_state.messages = []
        st.rerun()
    st.caption("Memories are stored locally in memory.db. Do not share passwords or sensitive data.")

st.title("🧠 AI Assistant with Memory")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("retrieved"):
                st.caption("🔎 Memories retrieved: " + " | ".join(f"{t} (similarity {s:.2f})" for t, s in m["retrieved"]))
            if m.get("saved"):
                st.caption("💾 Saved to long-term memory: " + " | ".join(m["saved"]))

if prompt := st.chat_input("Message your assistant..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Thinking..."):
        retrieved = retrieve_memories(prompt, threshold)
        turn = chat_turn(st.session_state.messages, retrieved)
        saved = save_new_memories(turn.new_memories)
    st.session_state.messages.append(
        {"role": "assistant", "content": turn.reply, "retrieved": retrieved, "saved": saved})
    st.rerun()