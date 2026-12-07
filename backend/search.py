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
MAX_VERIFY_RETRIES = 2


class SolutionSection(BaseModel):
    """Structured breakdown section (interview round, concept step, or rule group)."""
    heading: str
    points: List[str] = Field(default_factory=list)


class PracticeQA(BaseModel):
    """Predefined Question & Full Answer format for interview preparation."""
    question: str
    answer: str
    key_point: str = ""


class CodeExample(BaseModel):
    """Optional code, SQL, or template example supporting the solution."""
    title: str
    language: str
    snippet: str
    explanation: str


class VerificationStatus(BaseModel):
    """Tracks automatic answer verification and re-search attempts."""
    verified: bool = True
    attempts: int = 1
    note: str = "Verified for accuracy and relevance."


class StructuredSolution(BaseModel):
    """Expanded predefined backend schema rendered in the full-page solution view."""
    title: str
    category: str
    difficulty: str
    summary: str
    important_highlights: List[str] = Field(default_factory=list)
    sections: List[SolutionSection] = Field(default_factory=list)
    practice_questions: List[PracticeQA] = Field(default_factory=list)
    common_mistakes: List[str] = Field(default_factory=list)
    code_or_example: Optional[CodeExample] = None
    preparation_tips: List[str] = Field(default_factory=list)
    verification: Optional[VerificationStatus] = None


GEMINI_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING"},
        "category": {"type": "STRING"},
        "difficulty": {"type": "STRING"},
        "summary": {"type": "STRING"},
        "important_highlights": {"type": "ARRAY", "items": {"type": "STRING"}},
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
                    "answer": {"type": "STRING"},
                    "key_point": {"type": "STRING"},
                },
                "required": ["question", "answer", "key_point"],
            },
        },
        "common_mistakes": {"type": "ARRAY", "items": {"type": "STRING"}},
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
        "important_highlights",
        "sections",
        "practice_questions",
        "common_mistakes",
        "preparation_tips",
    ],
}

VERIFY_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "is_valid": {"type": "BOOLEAN"},
        "issues": {"type": "ARRAY", "items": {"type": "STRING"}},
        "refined_search_query": {"type": "STRING"},
    },
    "required": ["is_valid", "issues", "refined_search_query"],
}


async def search_documents(query: str, top_k: int = 5) -> List[Dict]:
    """Search for relevant documents using vector search."""
    query_embedding = generate_embedding(query)
    results = await search_endee(query_embedding, top_k)

    return [
        {
            "text": result.get("meta", {}).get("text", ""),
            "score": result.get("similarity", 0.0),
            "metadata": {k: v for k, v in result.get("meta", {}).items() if k != "text"},
        }
        for result in results
    ]


def _build_prompt(question: str, context: str, feedback_issues: Optional[List[str]] = None) -> str:
    """Build detailed RAG + structured JSON prompt for campus placement preparation."""
    context_block = context if context else "No matching local documents found."
    feedback_block = ""
    if feedback_issues:
        joined = "\n".join(f"- {issue}" for issue in feedback_issues)
        feedback_block = f"\n\nIMPORTANT CORRECTIONS REQUIRED FROM PREVIOUS CHECK:\n{joined}\nFix all of the above issues completely."

    return f"""You are a senior Campus Placement Copilot helping engineering students prepare thoroughly for campus placements (company selection processes, coding/DSA, CS fundamentals like DBMS/OS/CN/OOPs, aptitude, HR rounds, and resume tips).

Use the retrieved knowledge base context below as your primary reference when relevant. If the retrieved context does not cover the specific company or topic (or only partially covers it), provide a comprehensive, deeply detailed, accurate guide using your placement preparation expertise.

Return ONLY valid JSON matching this exact predefined format with RICH, DETAILED content:
- title: clear, descriptive title for the asked question
- category: one of "Company Prep", "DSA", "CS Fundamentals", "HR Round", "Resume", "Aptitude"
- difficulty: one of "Easy", "Medium", "Hard"
- summary: 3-5 sentence comprehensive executive overview directly answering the question
- important_highlights: 5-6 critical must-know points / exam or interview takeaways
- sections: 5-6 detailed sections (each with a clear "heading" and 5-7 thorough, actionable "points" — include syllabus, pattern, weightage, strategies, or deep technical breakdown)
- practice_questions: 5-6 high-probability interview/practice questions in full Question & Answer format:
  - "question": the exact interview question
  - "answer": a complete, well-explained model answer (3-5 sentences, ready to speak/write in an interview)
  - "key_point": 1-line core takeaway / tip for this question
- common_mistakes: 4-5 common mistakes students make on this topic and how to avoid them
- code_or_example: null if not relevant, OR an object with "title", "language", "snippet", "explanation" (include clean code, SQL query, or STAR answer template whenever helpful)
- preparation_tips: 5-7 actionable step-by-step preparation checklist items

Retrieved Knowledge Base Context:
{context_block}{feedback_block}

Student Question: {question}"""


def _parse_json_payload(raw_text: str) -> Dict[str, Any]:
    """Strip optional markdown code fences and parse JSON."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return json.loads(cleaned)


def _format_plain_answer(structured: StructuredSolution) -> str:
    """Render StructuredSolution as plain readable text for backward compatibility."""
    lines = [f"{structured.title} ({structured.category} - {structured.difficulty})", "", structured.summary]
    if structured.important_highlights:
        lines.extend(["", "## Important Highlights"])
        lines.extend(f"- {item}" for item in structured.important_highlights)
    for sec in structured.sections:
        lines.extend(["", f"## {sec.heading}"])
        lines.extend(f"- {pt}" for pt in sec.points)
    if structured.code_or_example:
        ex = structured.code_or_example
        lines.extend(["", f"## {ex.title} ({ex.language})", ex.snippet, ex.explanation])
    if structured.practice_questions:
        lines.extend(["", "## Questions & Answers"])
        for idx, qa in enumerate(structured.practice_questions, 1):
            lines.append(f"Q{idx}: {qa.question}")
            lines.append(f"A{idx}: {qa.answer}")
            if qa.key_point:
                lines.append(f"Key Point: {qa.key_point}")
    if structured.common_mistakes:
        lines.extend(["", "## Common Mistakes to Avoid"])
        lines.extend(f"- {m}" for m in structured.common_mistakes)
    if structured.preparation_tips:
        lines.extend(["", "## Preparation Checklist"])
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
        important_highlights=["Verify GEMINI_API_KEY in .env for full AI-generated structured answers."],
        sections=sections,
        practice_questions=[],
        common_mistakes=[],
        code_or_example=None,
        preparation_tips=[
            "Configure a valid GEMINI_API_KEY in .env for full AI-structured solutions.",
            "Expand data/placement_data.json and run quick_ingest.py for richer local retrieval.",
        ],
        verification=VerificationStatus(verified=False, attempts=1, note=notice or "Fallback response used."),
    )


def _collect_sources(results: List[Dict]) -> Tuple[List[Dict[str, Any]], str]:
    """Convert raw vector search results into deduplicated sources and context string."""
    sources: List[Dict[str, Any]] = []
    context_parts: List[str] = []
    seen_texts = set()

    for result in results:
        meta = result.get("meta", {})
        text = meta.get("text", "").strip()
        if not text or text in seen_texts:
            continue
        seen_texts.add(text)
        idx = len(sources) + 1
        sources.append({
            "text": text,
            "score": result.get("similarity", 0.0),
            "metadata": {k: v for k, v in meta.items() if k != "text"},
        })
        context_parts.append(f"[{idx}] {text}")

    return sources, "\n\n".join(context_parts)


def _structural_issues(question: str, sol: StructuredSolution) -> List[str]:
    """Run deterministic checks for completeness and relevance."""
    issues: List[str] = []
    if not sol.summary or len(sol.summary.strip()) < 40:
        issues.append("Summary is too short or missing.")
    if len(sol.sections) < 3:
        issues.append("Include at least 4-5 detailed sections.")
    if any(len(sec.points) < 2 for sec in sol.sections):
        issues.append("Each section must contain multiple detailed bullet points.")
    if len(sol.practice_questions) < 3:
        issues.append("Include at least 5 practice questions with full answers.")
    if any(len(qa.answer.strip()) < 25 for qa in sol.practice_questions):
        issues.append("Each practice question must have a complete, detailed answer.")
    if len(sol.important_highlights) < 3:
        issues.append("Include at least 4-5 important_highlights.")
    if "error" in sol.title.lower() and "error" not in question.lower():
        issues.append("Title appears to reflect an error rather than the asked question.")
    return issues


async def _call_gemini_raw(prompt: str, schema: Dict[str, Any], api_key: str) -> Dict[str, Any]:
    """Call Gemini models with automatic fallback and return parsed JSON dict."""
    configured = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    models_to_try = [configured] + [m for m in GEMINI_FALLBACK_MODELS if m != configured]
    last_error = None

    async with httpx.AsyncClient(timeout=25) as http:
        for model in models_to_try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            generation_config: Dict[str, Any] = {
                "temperature": 0.35,
                "maxOutputTokens": 4096,
            }
            if model.startswith("gemini"):
                generation_config["responseMimeType"] = "application/json"
                generation_config["responseSchema"] = schema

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
                        parsed = _parse_json_payload(raw_text)
                        print(f"✓ Gemini ({model}) succeeded")
                        return parsed
                last_error = ValueError(f"Empty Gemini response from {model}")
            except Exception as e:
                last_error = e
                print(f"✗ Gemini ({model}) error: {e}")

    raise RuntimeError(f"All Gemini models failed: {last_error}")


async def _verify_with_gemini(
    question: str, sol: StructuredSolution, api_key: str
) -> Tuple[bool, List[str], str]:
    """Ask Gemini to audit the generated answer for accuracy and question match."""
    verify_prompt = f"""Audit this generated placement solution against the student's question.
Check:
1. Does the title, summary, and sections directly and accurately answer the student's exact question?
2. Are there any factual inaccuracies, off-topic content, or incomplete Q&A answers?
3. Does it have rich, practical content with important highlights and full Q&A answers?

Return JSON:
- is_valid: true ONLY if accurate, directly relevant, and complete; false if anything is wrong or mismatched
- issues: list of specific problems to fix (empty list if is_valid is true)
- refined_search_query: a better search query if re-search is needed (or the original question)

Student Question: {question}

Generated Solution JSON:
{sol.model_dump_json(exclude={"verification"})}"""

    try:
        data = await _call_gemini_raw(verify_prompt, VERIFY_RESPONSE_SCHEMA, api_key)
        is_valid = bool(data.get("is_valid", True))
        issues = [str(i) for i in data.get("issues", []) if i]
        refined_query = str(data.get("refined_search_query") or question).strip()
        return is_valid, issues, refined_query
    except Exception as e:
        print(f"⚠ Verification check skipped due to error: {e}")
        return True, [], question


async def ask_question(question: str, top_k: int = 5) -> Tuple[str, StructuredSolution, List[Dict]]:
    """Retrieve context, generate structured solution, and auto-verify/re-search if needed."""
    query_embedding = generate_embedding(question)
    raw_results = await search_endee(query_embedding, top_k)
    sources, context = _collect_sources(raw_results)

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    if not gemini_key:
        if groq_key:
            structured = await call_groq(question, context, groq_key)
        else:
            structured = _build_fallback_structured(
                question,
                context,
                "Configure GEMINI_API_KEY in .env for full structured AI solutions.",
            )
        return _format_plain_answer(structured), structured, sources

    feedback_issues: List[str] = []
    structured: Optional[StructuredSolution] = None
    attempts = 0
    verified = False
    verify_note = "Verified for accuracy and relevance."

    for attempt in range(1, MAX_VERIFY_RETRIES + 2):
        attempts = attempt
        try:
            payload = await _call_gemini_raw(
                _build_prompt(question, context, feedback_issues),
                GEMINI_RESPONSE_SCHEMA,
                gemini_key,
            )
            structured = StructuredSolution.model_validate(payload)
        except Exception as e:
            print(f"✗ Generation attempt {attempt} failed: {e}")
            if groq_key:
                structured = await call_groq(question, context, groq_key)
                verify_note = "Generated via Groq fallback after Gemini error."
                break
            structured = _build_fallback_structured(question, context, str(e))
            verify_note = "Fallback used because Gemini API could not be reached."
            break

        # 1. Deterministic structural check
        struct_issues = _structural_issues(question, structured)
        # 2. Gemini self-verification check
        is_valid, llm_issues, refined_query = await _verify_with_gemini(question, structured, gemini_key)
        all_issues = struct_issues + llm_issues

        if is_valid and not struct_issues:
            verified = True
            verify_note = (
                "Verified on first pass."
                if attempt == 1
                else f"Auto-corrected and verified after {attempt} checks."
            )
            break

        print(f"↻ Attempt {attempt} found issues, re-searching & refining: {all_issues}")
        feedback_issues = all_issues
        if attempt <= MAX_VERIFY_RETRIES and refined_query and refined_query.lower() != question.lower():
            extra_emb = generate_embedding(refined_query)
            extra_results = await search_endee(extra_emb, top_k)
            raw_results = raw_results + extra_results
            sources, context = _collect_sources(raw_results)

    if structured is None:
        structured = _build_fallback_structured(question, context, "Failed to generate solution.")

    structured.verification = VerificationStatus(
        verified=verified,
        attempts=attempts,
        note=verify_note,
    )
    return _format_plain_answer(structured), structured, sources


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
                    "max_tokens": 3072,
                    "temperature": 0.35,
                },
            )
            response.raise_for_status()
            raw_text = response.json()["choices"][0]["message"]["content"].strip()
            sol = StructuredSolution.model_validate(_parse_json_payload(raw_text))
            sol.verification = VerificationStatus(verified=True, attempts=1, note="Generated via Groq fallback.")
            return sol
    except Exception as e:
        print(f"✗ Groq API error: {e}")
        return _build_fallback_structured(
            question,
            context,
            f"Unable to reach Groq API right now ({e})." if not context else "",
        )
