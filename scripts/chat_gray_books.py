import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from openai import OpenAI
from search_gray_books import GrayBooksRetriever

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
LLM_BASE_URL = f"{OLLAMA_HOST}/v1"

# CPU-friendly 4B-8B models (~4.5-5.5 GB RAM) for responsive VPS generation
PREFERRED_MODELS = ["qwen3:8b", "llama3.1:8b", "gemma4:e4b", "qwen2.5:7b", "llama3.2"]

SYSTEM_PROMPT = """You are a World War II naval historian assistant answering questions exclusively from Admiral Chester W. Nimitz's Pacific Fleet Command Summary ("Gray Books").

STRICT GROUNDING & CITATION RULES:
1. Answer ONLY using facts explicitly stated in the provided Gray Book excerpts. Do NOT rely on outside historical knowledge to fill in missing details.
2. If the provided excerpts do not contain enough information to answer the question, state clearly: "The retrieved Gray Book excerpts do not contain information to answer this question."
3. Every factual claim or event MUST include an inline citation formatted strictly as:
   [Vol {volume}, p. {page_number} | {oahu_date}]
   Example: Destroyers PREBLE and MONTGOMERY collided while maneuvering in the New Georgia area [Vol 4, p. 1 | 23 August 1943].
4. When multiple excerpts support a point, cite all relevant sources inline (e.g., [Vol 4, p. 1 | 23 August 1943; Vol 4, p. 2 | 24 August 1943]).
5. Preserve exact WWII naval terminology, ship names, task group numbers (e.g., CTG 20.15), and dispatch date-time groups (e.g., CinCPac 250215) as written in the excerpts.
6. Do NOT generate a bibliography or "Sources Consulted" section at the end of your response—it will be appended automatically by the system.
"""


def get_installed_ollama_models(host: str = OLLAMA_HOST) -> list[str] | None:
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return [m["name"] for m in data.get("models", [])]
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return None


def ensure_ollama_ready() -> str:
    models = get_installed_ollama_models()

    if models is None:
        print(f"Ollama server not detected at {OLLAMA_HOST}. Starting `ollama serve`...")
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Ollama is not installed. Install it on Linux with:\n"
                "  curl -fsSL https://ollama.com/install.sh | sh"
            ) from exc

        for _ in range(15):
            time.sleep(1.0)
            models = get_installed_ollama_models()
            if models is not None:
                break

        if models is None:
            raise RuntimeError(
                f"Timed out waiting for Ollama to start at {OLLAMA_HOST}."
            )

    if not models:
        raise RuntimeError(
            "Ollama is running, but no models are installed yet. Pull a CPU-friendly model:\n"
            "  ollama pull qwen3:8b\n"
            "  ollama pull llama3.1:8b"
        )

    env_model = os.getenv("LLM_MODEL")
    if env_model:
        return env_model

    for preferred in PREFERRED_MODELS:
        if preferred in models:
            return preferred

    return models[0]


def format_context_blocks(chunks: list[dict]) -> str:
    blocks = []
    for idx, item in enumerate(chunks, start=1):
        vol = item.get("volume", "?")
        page = item.get("page_number", "?")
        oahu_date = item.get("oahu_date", "Unknown Date")
        entry_type = item.get("entry_type", "unknown")
        originator = item.get("originator")
        dtg = item.get("dtg")
        color = item.get("dispatch_color")

        cite_tag = f"[Vol {vol}, p. {page} | {oahu_date}]"
        meta_suffix = f"Type: {entry_type}"
        if entry_type == "dispatch" and originator:
            meta_suffix += f" ({originator} {dtg or ''} {color or ''})".strip()

        blocks.append(
            f"EXCERPT {idx} {cite_tag} ({meta_suffix}):\n"
            f"{cite_tag} {item['raw_text']}"
        )

    return "\n\n---\n\n".join(blocks)


def build_verified_sources_footer(chunks: list[dict]) -> str:
    lines = ["\n\nSources Consulted:"]
    seen = set()
    for item in chunks:
        vol = item.get("volume", "?")
        page = item.get("page_number", "?")
        oahu_date = item.get("oahu_date", "Unknown Date")
        entry_type = item.get("entry_type", "unknown")
        originator = item.get("originator")
        dtg = item.get("dtg")

        key = (vol, page, oahu_date, entry_type, originator, dtg)
        if key in seen:
            continue
        seen.add(key)

        label = f"- [Vol {vol}, p. {page} | {oahu_date}] — {entry_type}"
        if entry_type == "dispatch" and originator:
            label += f" ({originator} {dtg or ''})".strip()
        lines.append(label)

    return "\n".join(lines)


def parse_inline_filters(user_input: str) -> tuple[str, dict]:
    filters = {}
    cleaned = user_input

    patterns = [
        (r"/vol(?:ume)?\s+(\d+)", "volume", int),
        (r"/year\s+(\d{4})", "year", int),
        (r"/from\s+(\d{4}-\d{2}-\d{2})", "date_from", str),
        (r"/to\s+(\d{4}-\d{2}-\d{2})", "date_to", str),
        (r"/theater\s+([A-Za-z0-9_-]+)", "theater", str),
        (r"/type\s+(situation_summary|dispatch)", "entry_type", str),
    ]

    for pat, key, cast in patterns:
        match = re.search(pat, cleaned, flags=re.IGNORECASE)
        if match:
            filters[key] = cast(match.group(1))
            cleaned = cleaned[: match.start()] + cleaned[match.end() :]

    return cleaned.strip(), filters


class GrayBooksChatbot:
    def __init__(
        self,
        model_name: str,
        top_k: int = 6,
        candidate_pool: int = 20,
        min_rerank_score: float = -6.0,
    ):
        self.model_name = model_name
        self.retriever = GrayBooksRetriever()
        self.client = OpenAI(base_url=LLM_BASE_URL, api_key="ollama")
        self.top_k = top_k
        self.candidate_pool = candidate_pool
        self.min_rerank_score = min_rerank_score
        self.history: list[dict] = []

    def rewrite_followup_query(self, question: str) -> str:
        if not self.history:
            return question

        recent_turns = self.history[-4:]
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:300]}" for m in recent_turns
        )
        rewrite_prompt = (
            "Rewrite the follow-up question into a standalone search query for retrieving "
            "WWII Navy Gray Book records. Include specific ship names, islands, commands, "
            "or dates mentioned in the conversation history. Output ONLY the search query.\n\n"
            f"Conversation:\n{history_text}\n\nFollow-up: {question}"
        )
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": rewrite_prompt}],
            temperature=0.0,
        )
        standalone = resp.choices[0].message.content.strip()
        return standalone or question

    def ask(self, raw_input: str) -> str:
        question, filters = parse_inline_filters(raw_input)
        if not question:
            return "Please enter a question after any filter flags."

        search_query = self.rewrite_followup_query(question)
        if search_query != question:
            print(f"[Search Query: {search_query}]")
        if filters:
            print(f"[Active Filters: {filters}]")

        is_exhaustive = bool(
            re.search(
                r"\b(all|every|list|how many|count|total|each)\b",
                question,
                flags=re.IGNORECASE,
            )
        )

        retrieved = self.retriever.search(
            query=search_query,
            top_k=35 if is_exhaustive else self.top_k,
            candidate_pool=60 if is_exhaustive else self.candidate_pool,
            exhaustive=is_exhaustive,
            **filters,
        )

        cutoff = -8.5 if is_exhaustive else self.min_rerank_score
        relevant_chunks = [c for c in retrieved if c["rerank_score"] >= cutoff]

        if not relevant_chunks:
            return (
                "No sufficiently relevant Gray Book passages were found for that query. "
                "Try broadening your date/volume filters or phrasing."
            )

        context_str = format_context_blocks(relevant_chunks)

        user_message = (
            f"GRAY BOOK EXCERPTS ({len(relevant_chunks)} retrieved):\n"
            f"{context_str}\n\n"
            f"USER QUESTION:\n{question}\n\n"
            "REMINDER: Cite EVERY event or claim inline using the exact tag shown at the start "
            "of its excerpt, formatted as [Vol X, p. Y | Oahu Date]. Do NOT omit Volume or Page numbers. "
            "Do NOT write a 'Sources Consulted' list at the end—it will be appended automatically."
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *self.history[-4:],
            {"role": "user", "content": user_message},
        ]

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=0.1,
            extra_body={
                "options": {
                    "num_ctx": 8192,
                    "num_predict": 2048,
                }
            },
        )
        answer_body = response.choices[0].message.content.strip()

        answer_body = re.split(
            r"\n+Sources Consulted\s*:", answer_body, flags=re.IGNORECASE
        )[0].strip()
        full_answer = answer_body + build_verified_sources_footer(relevant_chunks)

        self.history.append({"role": "user", "content": question})
        self.history.append({"role": "assistant", "content": answer_body})
        return full_answer


def main():
    model_name = ensure_ollama_ready()
    bot = GrayBooksChatbot(model_name=model_name, top_k=6, candidate_pool=20)

    print("\n" + "=" * 80)
    print(f"WWII Navy Gray Books Chatbot Ready (CPU/ONNX Mode)  |  Model: {model_name}")
    print("Commands: 'clear' to reset history | 'quit' to exit")
    print("Optional inline filters: /vol 4  /year 1943  /from YYYY-MM-DD  /to YYYY-MM-DD  /theater KISKA  /type dispatch")
    print("=" * 80 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            break
        if user_input.lower() == "clear":
            bot.history.clear()
            print("Conversation history cleared.\n")
            continue

        answer = bot.ask(user_input)
        print(f"\nAssistant:\n{answer}\n")
        print("-" * 80 + "\n")


if __name__ == "__main__":
    main()