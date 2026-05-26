"""
Strict, naive RAG chatbot for the Official 2020 Scrum Guide.

This application intentionally uses MongoDB `$text` keyword search only.
It does not use vector embeddings, LangChain, or LlamaIndex.
"""

from __future__ import annotations

import re
import sys
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pdfplumber
from dotenv import load_dotenv
from groq import Groq
from pymongo import MongoClient, TEXT
from pymongo.collection import Collection
from pymongo.errors import PyMongoError


# =============================================================================
# CRITICAL CONFIGURATION SECTION
# =============================================================================
# Paste the exact filename of your manually downloaded Official 2020 Scrum Guide
# PDF below. Place that PDF in the same folder as this app.py file.
PDF_FILENAME = "Scrum Guide File.pdf"

DATABASE_NAME = "scrum_guide_rag"
COLLECTION_NAME = "scrum_guide_chunks"
TOP_K_RESULTS = 3
GROQ_MODEL = "llama-3.3-70b-versatile"
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
# =============================================================================


BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / PDF_FILENAME


@dataclass(frozen=True)
class Chunk:
    """A paragraph chunk extracted from the Scrum Guide PDF."""

    content: str
    page_number: int
    paragraph_number: int


def load_required_env(*required_names: str) -> dict[str, str]:
    """Load selected required environment variables from `.env` and the shell."""
    load_dotenv()

    values = {name: os.getenv(name, "").strip() for name in required_names}
    missing = [name for name, value in values.items() if not value]

    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            f"Missing required environment variable(s): {names}. "
            "Create a .env file beside app.py using .env.example as a template."
        )

    return values


def get_collection(mongodb_uri: str) -> Collection:
    """Create a MongoDB client and return the configured collection."""
    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")
    db = client[DATABASE_NAME]
    return db[COLLECTION_NAME]


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace while preserving readable paragraph text."""
    return re.sub(r"\s+", " ", text).strip()


def extract_paragraph_chunks(pdf_path: Path) -> list[Chunk]:
    """Read a local PDF and split it into clean paragraph chunks."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}. Update PDF_FILENAME in app.py."
        )

    chunks: list[Chunk] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            paragraphs = re.split(r"\n\s*\n", text)

            for paragraph_index, paragraph in enumerate(paragraphs, start=1):
                content = normalize_whitespace(paragraph)
                if len(content) < 20:
                    continue

                chunks.append(
                    Chunk(
                        content=content,
                        page_number=page_index,
                        paragraph_number=paragraph_index,
                    )
                )

    if not chunks:
        raise RuntimeError("No usable paragraph chunks were extracted from the PDF.")

    return chunks


def chunk_to_document(chunk: Chunk) -> dict:
    """Convert an extracted paragraph chunk into a MongoDB document."""
    return {
        "content": chunk.content,
        "page_number": chunk.page_number,
        "paragraph_number": chunk.paragraph_number,
        "source": PDF_FILENAME,
    }


def ingest_pdf() -> None:
    """
    Parse the configured PDF, clear the collection, index it, and insert chunks.

    This function is safe to rerun because it deletes existing chunks first.
    """
    env = load_required_env("MONGODB_URI")
    mongodb_uri = env["MONGODB_URI"]

    try:
        collection = get_collection(mongodb_uri)
        chunks = extract_paragraph_chunks(PDF_PATH)

        collection.delete_many({})
        collection.create_index([("content", TEXT)], default_language="english")
        collection.insert_many([chunk_to_document(chunk) for chunk in chunks])

        print(f"Ingested {len(chunks)} paragraph chunks into MongoDB.")
    except (PyMongoError, OSError, RuntimeError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        raise


def optimized_text_search_query(query: str) -> dict:
    """
    Build a MongoDB `$text` query using keyword-search ranking optimization.

    MongoDB handles native relevance scoring through `$meta: "textScore"`.
    Quoting short exact user questions can over-constrain retrieval, so this
    keeps the query broad while later sorting by native text relevance.
    """
    cleaned_query = normalize_whitespace(query)
    return {"$text": {"$search": cleaned_query}}


def retrieve_context(query: str) -> str:
    """
    Retrieve and concatenate the top Scrum Guide chunks for a user query.

    Retrieval remains strictly naive RAG: MongoDB `$text` keyword search only.
    Ranking is optimized with MongoDB's native `textScore`, then limited to
    the top 3 chunks to keep the generation context focused.
    """
    env = load_required_env("MONGODB_URI")
    mongodb_uri = env["MONGODB_URI"]

    try:
        collection = get_collection(mongodb_uri)
        cursor = (
            collection.find(
                optimized_text_search_query(query),
                {"content": 1, "page_number": 1, "score": {"$meta": "textScore"}},
            )
            .sort([("score", {"$meta": "textScore"})])
            .limit(TOP_K_RESULTS)
        )

        results = list(cursor)
    except PyMongoError as exc:
        print(f"Retrieval failed: {exc}", file=sys.stderr)
        return ""

    if not results:
        return ""

    return "\n\n".join(
        f"[Scrum Guide page {doc.get('page_number', 'unknown')}]\n{doc['content']}"
        for doc in results
    )


def build_system_prompt(context: str) -> str:
    """Create the strict Scrum Master system prompt for the Groq model."""
    return f"""
You are a strict Scrum Master chatbot.
You must answer exclusively from the Official 2020 Scrum Guide context below.
Every answer must be 3 sentences or fewer, precise, and professional.
If the user says "hi", asks you to write code, asks general management questions,
or asks anything not answerable from the Scrum Guide context, respond exactly:
"I can only assist with the rules of the Agile Scrum framework."
Do not use outside knowledge, assumptions, anecdotes, or unsupported advice.

Official 2020 Scrum Guide context:
{context}
""".strip()


def is_disallowed_prompt(user_input: str) -> bool:
    """Catch obvious out-of-scope prompts before retrieval or generation."""
    normalized = user_input.lower().strip()

    greeting_inputs = {"hi", "hello", "hey", "yo", "good morning", "good evening"}
    code_terms = {
        "write code",
        "generate code",
        "python code",
        "javascript",
        "debug this",
        "build an app",
    }
    general_management_terms = {
        "manage my team",
        "motivate employees",
        "performance review",
        "hiring",
        "fire someone",
        "salary",
        "promotion",
    }

    return (
        normalized in greeting_inputs
        or any(term in normalized for term in code_terms)
        or any(term in normalized for term in general_management_terms)
    )


def stream_groq_response(client: Groq, system_prompt: str, user_input: str) -> None:
    """Call Groq and stream the assistant response to the terminal."""
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        temperature=0,
        max_tokens=220,
        stream=True,
    )

    for chunk in completion:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()


def generate_groq_response(client: Groq, system_prompt: str, user_input: str) -> str:
    """Call Groq and return a complete assistant response."""
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        temperature=0,
        max_tokens=220,
    )
    return completion.choices[0].message.content or ""


def answer_question(user_input: str) -> str:
    """Retrieve Scrum Guide context and generate a strict answer."""
    if not user_input.strip() or is_disallowed_prompt(user_input):
        return "I can only assist with the rules of the Agile Scrum framework."

    context = retrieve_context(user_input)
    if not context:
        return "I can only assist with the rules of the Agile Scrum framework."

    env = load_required_env("GROQ_API_KEY")
    client = Groq(api_key=env["GROQ_API_KEY"])
    return generate_groq_response(client, build_system_prompt(context), user_input)


def chat_loop() -> None:
    """Run the continuous terminal chatbot loop."""
    env = load_required_env("GROQ_API_KEY")
    client = Groq(api_key=env["GROQ_API_KEY"])

    print("Strict Scrum Guide RAG chatbot is ready.")
    print("Type 'exit' or 'quit' to stop.")

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if not user_input:
            continue

        if is_disallowed_prompt(user_input):
            print('Bot: I can only assist with the rules of the Agile Scrum framework.')
            continue

        context = retrieve_context(user_input)
        if not context:
            print('Bot: I can only assist with the rules of the Agile Scrum framework.')
            continue

        system_prompt = build_system_prompt(context)

        print("Bot: ", end="", flush=True)
        try:
            stream_groq_response(client, system_prompt, user_input)
        except Exception as exc:
            print(f"\nGroq request failed: {exc}", file=sys.stderr)


WEB_PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Scrum Guide RAG</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #20242a;
      --muted: #69717d;
      --line: #d9dee6;
      --accent: #145c5a;
      --accent-strong: #0f4644;
      --bot: #eef5f4;
      --user: #f4efe8;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
    }

    main {
      width: min(980px, calc(100% - 32px));
      min-height: 100vh;
      margin: 0 auto;
      display: grid;
      grid-template-rows: auto 1fr auto;
      gap: 16px;
      padding: 24px 0;
    }

    header {
      border-bottom: 1px solid var(--line);
      padding-bottom: 16px;
    }

    h1 {
      margin: 0 0 6px;
      font-size: clamp(24px, 4vw, 36px);
      line-height: 1.1;
      letter-spacing: 0;
    }

    .subtitle {
      margin: 0;
      color: var(--muted);
      font-size: 15px;
    }

    #messages {
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding: 4px 0;
    }

    .message {
      max-width: 82%;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px 14px;
      line-height: 1.45;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }

    .message.user {
      align-self: flex-end;
      background: var(--user);
    }

    .message.bot {
      align-self: flex-start;
      background: var(--bot);
    }

    form {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 10px;
      border-top: 1px solid var(--line);
      padding-top: 16px;
    }

    input {
      width: 100%;
      min-height: 46px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 0 14px;
      font-size: 16px;
      color: var(--ink);
      background: var(--panel);
    }

    button {
      min-height: 46px;
      border: 0;
      border-radius: 8px;
      padding: 0 18px;
      background: var(--accent);
      color: #fff;
      font-size: 15px;
      font-weight: 700;
      cursor: pointer;
    }

    button:hover { background: var(--accent-strong); }
    button:disabled { cursor: wait; opacity: 0.65; }

    @media (max-width: 640px) {
      main { width: min(100% - 20px, 980px); padding: 16px 0; }
      form { grid-template-columns: 1fr; }
      .message { max-width: 100%; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Scrum Guide RAG</h1>
      <p class="subtitle">Strict answers from your ingested Official 2020 Scrum Guide chunks.</p>
    </header>

    <section id="messages" aria-live="polite">
      <div class="message bot">Ask a Scrum Guide question to begin.</div>
    </section>

    <form id="chat-form">
      <input id="question" name="question" autocomplete="off" placeholder="Ask about Scrum roles, events, artifacts..." required>
      <button id="send" type="submit">Send</button>
    </form>
  </main>

  <script>
    const form = document.querySelector("#chat-form");
    const input = document.querySelector("#question");
    const send = document.querySelector("#send");
    const messages = document.querySelector("#messages");

    function addMessage(text, role) {
      const bubble = document.createElement("div");
      bubble.className = `message ${role}`;
      bubble.textContent = text;
      messages.appendChild(bubble);
      messages.scrollTop = messages.scrollHeight;
      return bubble;
    }

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const question = input.value.trim();
      if (!question) return;

      addMessage(question, "user");
      input.value = "";
      send.disabled = true;
      const pending = addMessage("Thinking...", "bot");

      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question })
        });
        const data = await response.json();
        pending.textContent = data.answer || "I can only assist with the rules of the Agile Scrum framework.";
      } catch (error) {
        pending.textContent = "The local server could not complete the request.";
      } finally {
        send.disabled = false;
        input.focus();
      }
    });
  </script>
</body>
</html>
"""


def run_web_app() -> None:
    """Run the Flask web UI for the Scrum Guide chatbot."""
    try:
        from flask import Flask, jsonify, render_template_string, request
    except ImportError as exc:
        raise RuntimeError("Flask is not installed. Run: pip install -r requirements.txt") from exc

    flask_app = Flask(__name__)

    @flask_app.get("/")
    def index():
        return render_template_string(WEB_PAGE)

    @flask_app.post("/api/chat")
    def api_chat():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()

        try:
            answer = answer_question(question)
            return jsonify({"answer": answer})
        except Exception as exc:
            return jsonify({"answer": f"Server error: {exc}"}), 500

    print(f"Open http://{WEB_HOST}:{WEB_PORT}")
    flask_app.run(host=WEB_HOST, port=WEB_PORT, debug=False)


def print_usage() -> None:
    """Print CLI usage instructions."""
    print(
        "Usage:\n"
        "  python app.py ingest   Parse the configured PDF into MongoDB\n"
        "  python app.py chat     Start the terminal chatbot\n"
        "  python app.py web      Start the local browser UI"
    )


def main(args: Iterable[str]) -> None:
    """Dispatch CLI commands."""
    command = next(iter(args), "").lower()

    if command == "ingest":
        ingest_pdf()
    elif command == "chat":
        chat_loop()
    elif command == "web":
        run_web_app()
    else:
        print_usage()


if __name__ == "__main__":
    main(sys.argv[1:])
