import glob
import hashlib
import os
import pickle
import re
import sys
import time

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"       # same string as your earlier days
EMBED_MODEL = "gemini-embedding-001"  # use the exact embedding model string from your Day 8/9 code

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "docs")
CACHE_PATH = os.path.join(HERE, "index_cache.pkl")

MAX_WORDS = 60              # chunk size (try 40 / 60 / 120 and compare)
TOP_K = 8                   # candidates taken from each search method
FINAL_K = 3                 # chunks sent to the LLM after reranking
RELEVANCE_THRESHOLD = 5     # rerank score (0-10) needed to count as relevant
NOT_AVAILABLE = "The information is not available in the documents."


def with_retry(fn, retries=5):
    delay = 3
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  [API error, retrying in {delay}s: {e}]")
            time.sleep(delay)
            delay *= 2


# ---------- 1. Load documents ----------
def load_documents() -> dict:
    docs = {}
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*"))):
        ext = os.path.splitext(path)[1].lower()
        name = os.path.basename(path)
        if ext in (".txt", ".md"):
            with open(path, encoding="utf-8") as f:
                docs[name] = f.read()
        elif ext == ".pdf":
            from pypdf import PdfReader
            docs[name] = "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return docs


# ---------- 2. Chunking ----------
def chunk_text(text: str, source: str, max_words: int = MAX_WORDS, overlap: int = 20) -> list:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces, current, count = [], [], 0

    def flush():
        nonlocal current, count
        if current:
            pieces.append("\n\n".join(current))
            current, count = [], 0

    for p in paragraphs:
        words = p.split()
        if len(words) > max_words:          # long paragraph: sliding window with overlap
            flush()
            for i in range(0, len(words), max_words - overlap):
                pieces.append(" ".join(words[i:i + max_words]))
            continue
        if count + len(words) > max_words:
            flush()
        current.append(p)
        count += len(words)
    flush()
    return [{"source": source, "text": t} for t in pieces]


# ---------- 3. Embeddings + index ----------
def embed(texts: list, task_type: str) -> np.ndarray:
    vectors = []
    for i in range(0, len(texts), 50):
        batch = texts[i:i + 50]
        resp = with_retry(lambda: client.models.embed_content(
            model=EMBED_MODEL, contents=batch,
            config=types.EmbedContentConfig(task_type=task_type)))
        vectors.extend(e.values for e in resp.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())  # keeps codes like e-4021


def build_index():
    docs = load_documents()
    if not docs:
        sys.exit(f"No documents found in {DOCS_DIR}. Add .txt, .md or .pdf files.")
    chunks = []
    for source, text in docs.items():
        chunks += chunk_text(text, source)
    for i, c in enumerate(chunks):
        c["id"] = i

    key = hashlib.sha256((EMBED_MODEL + "||".join(c["text"] for c in chunks)).encode()).hexdigest()
    vectors = None
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            saved = pickle.load(f)
        if saved.get("key") == key:
            vectors = saved["vectors"]
    if vectors is None:
        print("Embedding chunks (first run only)...")
        vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
        with open(CACHE_PATH, "wb") as f:
            pickle.dump({"key": key, "vectors": vectors}, f)

    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    print(f"[Knowledge base] {len(docs)} document(s): {', '.join(docs)} -> {len(chunks)} chunks")
    return chunks, vectors, bm25


# ---------- 4. Search methods ----------
def semantic_search(question, vectors, k=TOP_K):
    qv = embed([question], "RETRIEVAL_QUERY")[0]
    scores = vectors @ qv
    return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k]]


def keyword_search(question, bm25, k=TOP_K):
    scores = bm25.get_scores(tokenize(question))
    return [(int(i), float(scores[i])) for i in np.argsort(-scores)[:k] if scores[i] > 0]


def reciprocal_rank_fusion(rankings, k=60):
    fused = {}
    for ranking in rankings:
        for rank, (idx, _) in enumerate(ranking, 1):
            fused[idx] = fused.get(idx, 0) + 1 / (k + rank)
    return sorted(fused.items(), key=lambda x: -x[1])


# ---------- 5. Reranking (LLM as relevance judge) ----------
class ChunkScore(BaseModel):
    id: int
    score: int


class RerankResult(BaseModel):
    scores: list[ChunkScore]


def rerank(question, candidate_ids, chunks):
    listing = "\n\n".join(f"[{i}] {chunks[i]['text']}" for i in candidate_ids)
    prompt = (f"Question: {question}\n\nScore each passage from 0 (irrelevant) to 10 "
              f"(directly answers the question). Return a score for every passage id.\n\nPassages:\n\n{listing}")
    config = types.GenerateContentConfig(
        system_instruction=("You are a strict relevance judge for a search system. Judge only from the passage text. "
                            "A passage that shares topic words but does not contain the answer must score 3 or lower."),
        response_mime_type="application/json", response_schema=RerankResult, temperature=0)
    result = with_retry(lambda: client.models.generate_content(model=MODEL, contents=prompt, config=config)).parsed
    score_map = {s.id: s.score for s in result.scores} if result else {}
    ranked = sorted(candidate_ids, key=lambda i: -score_map.get(i, 0))
    return [(i, score_map.get(i, 0)) for i in ranked]


# ---------- 6. Full pipeline ----------
def show(title, items, chunks, label):
    print(f"\n{title}")
    for i, s in items:
        print(f"  chunk #{i:<3} {label}={s:.3f}  | {chunks[i]['text'][:75].replace(chr(10), ' ')}...")


def retrieve(question, state, verbose=False):
    chunks, vectors, bm25 = state
    sem = semantic_search(question, vectors)
    kw = keyword_search(question, bm25)
    fused = reciprocal_rank_fusion([sem, kw])[:TOP_K]
    reranked = rerank(question, [i for i, _ in fused], chunks)
    if verbose:
        show("[Step 1] Semantic search (top 5):", sem[:5], chunks, "cosine")
        show("[Step 2] Keyword search / BM25 (top 5):", kw[:5], chunks, "bm25")
        show("[Step 3] Hybrid fusion (RRF) candidates:", fused[:5], chunks, "rrf")
        show("[Step 4] After reranking (LLM relevance 0-10):", reranked[:5], chunks, "score")
    return sem, kw, fused, reranked


ANSWER_PROMPT = ("Answer the question using ONLY the context provided. Be concise. "
                 "Cite the sources you used like [file #chunk]. If the context does not contain the answer, "
                 f"reply exactly: {NOT_AVAILABLE}")


def answer_question(question, state, verbose=True):
    chunks = state[0]
    _, _, _, reranked = retrieve(question, state, verbose)
    top = [(i, s) for i, s in reranked[:FINAL_K] if s >= RELEVANCE_THRESHOLD]
    if not top:  # guardrail in code: nothing relevant enough, so do not call the LLM at all
        return NOT_AVAILABLE
    context = "\n\n".join(f"[{chunks[i]['source']} #{i}]\n{chunks[i]['text']}" for i, _ in top)
    config = types.GenerateContentConfig(system_instruction=ANSWER_PROMPT, temperature=0)
    resp = with_retry(lambda: client.models.generate_content(
        model=MODEL, contents=f"Context:\n{context}\n\nQuestion: {question}", config=config))
    return resp.text.strip()


# ---------- 7. Evaluation ----------
EVAL_CASES = [  # (question, keyword that must appear in a retrieved chunk)
    ("What does error E-4021 mean?", "e-4021"),
    ("How long is the warranty on the router?", "two-year"),
    ("What is the response time for a P2 ticket?", "p2"),
    ("Can I return the router after three weeks?", "14 days"),
    ("How many devices can the app manage?", "25 connected"),
]
OUT_OF_SCOPE = ["What is the price of the NT-X200?", "Who is the CEO of NovaTech?"]


def run_eval(state):
    chunks, vectors, _ = state
    lines = ["| Question | Semantic-only top-3 hit | Hybrid + rerank top-3 hit |", "|---|---|---|"]
    sem_hits = hyb_hits = 0
    for q, kw in EVAL_CASES:
        sem = semantic_search(q, vectors)[:FINAL_K]
        sem_hit = any(kw in chunks[i]["text"].lower() for i, _ in sem)
        _, _, _, reranked = retrieve(q, state)
        hyb_hit = any(kw in chunks[i]["text"].lower() for i, _ in reranked[:FINAL_K])
        sem_hits += sem_hit
        hyb_hits += hyb_hit
        print(f"{'HIT ' if sem_hit else 'MISS'} semantic | {'HIT ' if hyb_hit else 'MISS'} hybrid+rerank | {q}")
        lines.append(f"| {q} | {'HIT' if sem_hit else 'MISS'} | {'HIT' if hyb_hit else 'MISS'} |")
        time.sleep(1)
    refusals = 0
    for q in OUT_OF_SCOPE:
        ok = answer_question(q, state, verbose=False) == NOT_AVAILABLE
        refusals += ok
        print(f"{'PASS' if ok else 'FAIL'} refusal | {q}")
        lines.append(f"| {q} (should refuse) | n/a | {'PASS' if ok else 'FAIL'} |")
    summary = (f"\nRetrieval hits: semantic-only {sem_hits}/{len(EVAL_CASES)}, "
               f"hybrid+rerank {hyb_hits}/{len(EVAL_CASES)}; correct refusals {refusals}/{len(OUT_OF_SCOPE)}")
    print(summary)
    with open(os.path.join(HERE, "eval_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n" + summary + "\n")


if __name__ == "__main__":
    state = build_index()
    if "--eval" in sys.argv:
        run_eval(state)
        sys.exit()
    print("Advanced RAG assistant (type 'exit' to quit)")
    while True:
        q = input("\nQuestion: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print(f"\n[Final answer] {answer_question(q, state)}")