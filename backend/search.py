import os
import httpx
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from backend.ingest import generate_embedding, search_endee

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemma-4-31b-it",
]
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


async def search_documents(query: str, top_k: int = 5) -> List[Dict]:
    """Search for relevant documents using vector search"""

    query_embedding = generate_embedding(query)
    results = await search_endee(query_embedding, top_k)

    formatted_results = []
    for result in results:
        meta = result.get("meta", {})
        formatted_results.append({
            "text": meta.get("text", ""),
            "score": result.get("similarity", 0.0),
            "metadata": {k: v for k, v in meta.items() if k != "text"}
        })

    return formatted_results


def _build_prompt(question: str, context: str) -> str:
    """Build RAG + placement assistant prompt for the LLM."""
    context_block = context if context else "No matching local documents found."
    return f"""You are a Campus Placement Copilot helping engineering students prepare for campus placements (company selection processes, coding/DSA, CS fundamentals like DBMS/OS/CN/OOPs, aptitude, HR rounds, and resume tips).

Use the retrieved knowledge base context below as your primary reference when it is relevant to the student's question. If the retrieved context does not cover the specific company or topic (or only partially covers it), answer thoroughly using accurate campus placement preparation knowledge (selection rounds, syllabus/topics, common questions, and actionable tips).

Keep your response clear, practical, and well-structured with bullet points.

Retrieved Knowledge Base Context:
{context_block}

Student Question: {question}

Answer:"""


async def ask_question(question: str, top_k: int = 5) -> Tuple[str, List[Dict]]:
    """Answer question using RAG retrieval + Gemini API (with fallback)."""

    query_embedding = generate_embedding(question)
    results = await search_endee(query_embedding, top_k)

    sources = []
    context_parts = []

    for idx, result in enumerate(results, 1):
        meta = result.get("meta", {})
        text = meta.get("text", "")
        if not text:
            continue

        sources.append({
            "text": text,
            "score": result.get("similarity", 0.0),
            "metadata": {k: v for k, v in meta.items() if k != "text"}
        })
        context_parts.append(f"[{idx}] {text}")

    context = "\n\n".join(context_parts)
    answer = await generate_answer(question, context)

    return answer, sources


async def generate_answer(question: str, context: str) -> str:
    """Generate an answer using Gemini API (primary) or Groq (optional fallback)."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return await call_gemini(question, context, gemini_key)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        return await call_groq(question, context, groq_key)

    if context:
        return f"Based on the retrieved information (configure GEMINI_API_KEY in .env for full AI answers):\n\n{context}"
    return "No GEMINI_API_KEY configured and no matching documents found in the local database."


async def call_gemini(question: str, context: str, api_key: str) -> str:
    """Call Google Gemini API generateContent endpoint with automatic model fallback."""
    configured = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    models_to_try = [configured] + [m for m in GEMINI_FALLBACK_MODELS if m != configured]
    prompt = _build_prompt(question, context)
    last_error = None

    async with httpx.AsyncClient(timeout=12) as http:
        for model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                response = await http.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                    },
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.4,
                            "maxOutputTokens": 1024,
                        },
                    },
                )
                response.raise_for_status()
                data = response.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts).strip()
                    if text:
                        print(f"✓ Gemini ({model}) generated answer")
                        return text
                last_error = ValueError(f"Empty Gemini response from {model}")
            except Exception as e:
                last_error = e
                print(f"✗ Gemini ({model}) error: {e}")

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        return await call_groq(question, context, groq_key)
    if context:
        return f"Based on the retrieved information:\n\n{context}"
    return f"Unable to reach Gemini API right now ({last_error})."


async def call_groq(question: str, context: str, api_key: str) -> str:
    """Optional Groq LLaMA3 fallback if GROQ_API_KEY is set instead of Gemini."""
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    prompt = _build_prompt(question, context)

    try:
        async with httpx.AsyncClient(timeout=30) as http:
            response = await http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1024,
                    "temperature": 0.4,
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"✗ Groq API error: {e}")
        if context:
            return f"Based on the retrieved information:\n\n{context}"
        return f"Unable to reach Groq API right now ({e})."