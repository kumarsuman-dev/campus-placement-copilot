import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field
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


class SolutionSection(BaseModel):
    """Structured breakdown section (interview round, concept step, or rule group)."""
    heading: str
    points: List[str] = Field(default_factory=list)


class PracticeQA(BaseModel):
    """Expected interview or practice question with concise solution guidance."""
    question: str
    answer_hint: str


class CodeExample(BaseModel):
    """Optional code, SQL, or template example supporting the solution."""
    title: str
    language: str
    snippet: str
    explanation: str


class StructuredSolution(BaseModel):
    """Predefined backend schema rendered in the full-page solution view."""
    title: str
    category: str
    difficulty: str
    summary: str
    sections: List[SolutionSection] = Field(default_factory=list)
    practice_questions: List[PracticeQA] = Field(default_factory=list)
    code_or_example: Optional[CodeExample] = None
    preparation_tips: List[str] = Field(default_factory=list)


GEMINI_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "category": {"type": "STRING"},
        "difficulty": {"type": "STRING"},
        "summary": {"type": "STRING"},
        "sections": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "heading": {"type": "STRING"},
                    "points": {"type": "ARRAY", "items": {"type": "STRING"}},
                },
                "required": ["heading", "points"],
            },
        },
        "practice_questions": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "question": {"type": "STRING"},
                    "answer_hint": {"type": "STRING"},
                },
                "required": ["question", "answer_hint"],
            },
        },
        "code_or_example": {
            "type": "OBJECT",
            "nullable": True,
            "properties": {
                "title": {"type": "STRING"},
                "language": {"type": "STRING"},
                "snippet": {"type": "STRING"},
                "explanation": {"type": "STRING"},
            },
            "required": ["title", "language", "snippet", "explanation"],
        },
        "preparation_tips": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": [
        "title",
        "category",
        "difficulty",
        "summary",
        "sections",
        "practice_questions",
        "preparation_tips",
    ],
}


async def search_documents(query: str, top_k: int = 5) -> List[Dict]:
    """Search for relevant documents using vector search."""
    query_embedding = generate_embedding(query)
    results = await search_endee(query_embedding, top_k)

    formatted_results = []
    for result in results:
        meta = result.get("meta", {})
        formatted_results.append({
            "text": meta.get("text", ""),
            "score": result.get("similarity", 0.0),
            "metadata": {k: v for k, v in meta.items() if k != "text"},
        })

    return formatted_results


def _build_prompt(question: str, context: str) -> str:
    """Build RAG + structured JSON prompt for campus placement preparation."""
    context_block = context if context else "No matching local documents found."
    return f"""You are a Campus Placement Copilot helping engineering students prepare for campus placements (company selection processes, coding/DSA, CS fundamentals like DBMS/OS/CN/OOPs, aptitude, HR rounds, and resume tips).

Use the retrieved knowledge base context below as your primary reference when relevant. If the retrieved context does not cover the specific company or topic (or only partially covers it), answer thoroughly using accurate campus placement preparation knowledge.

Return ONLY valid JSON matching this exact structure:
- title: concise clear title for the solution
- category: one of "Company Prep", "DSA", "CS Fundamentals", "HR Round", "Resume", "Aptitude"
- difficulty: one of "Easy", "Medium", "Hard"
- summary: 2-4 sentence executive overview directly answering the question
- sections: 3-5 structured sections (each with "heading" and 3-5 clear bullet "points")
- practice_questions: 3-5 likely interview/practice questions (each with "question" and "answer_hint")
- code_or_example: null if not relevant, OR an object with "title", "language", "snippet", "explanation" (include code/SQL/STAR example whenever helpful)
- preparation_tips: 4-6 actionable preparation checklist tips

Retrieved Knowledge Base Context:
{context_block}

Student Question: {question}"""


def _parse_structured_json(raw_text: str) -> StructuredSolution:
    """Extract and validate JSON into StructuredSolution."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    data = json.loads(cleaned)
    return StructuredSolution.model_validate(data)


def _format_plain_answer(structured: StructuredSolution) -> str:
    """Render StructuredSolution as plain readable text for backward compatibility."""
    lines = [f"{structured.title} ({structured.category} - {structured.difficulty})", "", structured.summary]
    for sec in structured.sections:
        lines.extend(["", f"## {sec.heading}"])
        lines.extend(f"- {pt}" for pt in sec.points)
    if structured.code_or_example:
        ex = structured.code_or_example
        lines.extend(["", f"## {ex.title} ({ex.language})", ex.snippet, ex.explanation])
    if structured.practice_questions:
        lines.extend(["", "## Practice Questions"])
        for qa in structured.practice_questions:
            lines.append(f"Q: {qa.question}")
            lines.append(f"Hint: {qa.answer_hint}")
    if structured.preparation_tips:
        lines.extend(["", "## Preparation Tips"])
        lines.extend(f"- {tip}" for tip in structured.preparation_tips)
    return "\n".join(lines)


def _build_fallback_structured(question: str, context: str, notice: str = "") -> StructuredSolution:
    """Build a valid StructuredSolution when LLM output is unavailable."""
    sections: List[SolutionSection] = []
    if context:
        chunks = [c.strip() for c in context.split("\n\n") if c.strip()]
        sections.append(SolutionSection(heading="Retrieved Knowledge Base Notes", points=chunks))
    else:
        sections.append(
            SolutionSection(
                heading="Status",
                points=[notice or "No matching local documents found and LLM is currently unavailable."],
            )
        )

    return StructuredSolution(
        title=question.strip().rstrip("?") or "Placement Preparation Guide",
        category="Placement Prep",
        difficulty="Medium",
        summary=notice or "Showing relevant context retrieved from the local placement knowledge base.",
        sections=sections,
        practice_questions=[],
        code_or_example=None,
        preparation_tips=[
            "Configure a valid GEMINI_API_KEY in .env for full AI-structured solutions.",
            "Expand data/placement_data.json and run quick_ingest.py for richer local retrieval.",
        ],
    )


async def ask_question(question: str, top_k: int = 5) -> Tuple[str, StructuredSolution, List[Dict]]:
    """Answer question using RAG retrieval + Gemini structured JSON generation."""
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
            "metadata": {k: v for k, v in meta.items() if k != "text"},
        })
        context_parts.append(f"[{idx}] {text}")

    context = "\n\n".join(context_parts)
    structured = await generate_structured_answer(question, context)
    plain_answer = _format_plain_answer(structured)

    return plain_answer, structured, sources


async def generate_structured_answer(question: str, context: str) -> StructuredSolution:
    """Generate a StructuredSolution using Gemini API (primary) or Groq fallback."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    if gemini_key:
        return await call_gemini(question, context, gemini_key)

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        return await call_groq(question, context, groq_key)

    return _build_fallback_structured(
        question,
        context,
        "Configure GEMINI_API_KEY in .env for full structured AI solutions.",
    )


async def call_gemini(question: str, context: str, api_key: str) -> StructuredSolution:
    """Call Google Gemini API with responseSchema and automatic model fallback."""
    configured = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    models_to_try = [configured] + [m for m in GEMINI_FALLBACK_MODELS if m != configured]
    prompt = _build_prompt(question, context)
    last_error = None

    async with httpx.AsyncClient(timeout=15) as http:
        for model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            generation_config: Dict[str, Any] = {
                "temperature": 0.35,
                "maxOutputTokens": 2048,
            }
            if model.startswith("gemini"):
                generation_config["responseMimeType"] = "application/json"
                generation_config["responseSchema"] = GEMINI_RESPONSE_SCHEMA

            try:
                response = await http.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        "x-goog-api-key": api_key,
                    },
                    json={
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": generation_config,
                    },
                )
                response.raise_for_status()
                data = response.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    raw_text = "".join(p.get("text", "") for p in parts).strip()
                    if raw_text:
                        structured = _parse_structured_json(raw_text)
                        print(f"✓ Gemini ({model}) generated structured solution")
                        return structured
                last_error = ValueError(f"Empty Gemini response from {model}")
            except Exception as e:
                last_error = e
                print(f"✗ Gemini ({model}) error: {e}")

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        return await call_groq(question, context, groq_key)

    return _build_fallback_structured(
        question,
        context,
        f"Unable to reach Gemini API right now ({last_error})." if not context else "",
    )


async def call_groq(question: str, context: str, api_key: str) -> StructuredSolution:
    """Optional Groq fallback returning StructuredSolution JSON."""
    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    prompt = _build_prompt(question, context)

    try:
        async with httpx.AsyncClient(timeout=25) as http:
            response = await http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"},
                    "max_tokens": 2048,
                    "temperature": 0.35,
                },
            )
            response.raise_for_status()
            raw_text = response.json()["choices"][0]["message"]["content"].strip()
            return _parse_structured_json(raw_text)
    except Exception as e:
        print(f"✗ Groq API error: {e}")
        return _build_fallback_structured(
            question,
            context,
            f"Unable to reach Groq API right now ({e})." if not context else "",
        )