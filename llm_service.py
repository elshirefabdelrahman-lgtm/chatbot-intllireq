"""
IntelliReq AI — services/llm_service.py

Enterprise-grade LLM orchestration layer
Groq / OpenAI integration for IntelliReq AI Copilot

Features:
• Strong automotive engineering persona
• Better reasoning structure
• Context grounding
• Hallucination suppression
• Smart retrieval formatting
• Conversational intelligence
• Professional engineering tone
• No fake fallback responses
"""

from __future__ import annotations

import logging
from typing import List, Optional

from core.config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    GROQ_MAX_TOKENS,
    GROQ_TEMPERATURE,
    GROQ_TIMEOUT_SEC,
    OPENAI_API_KEY,
    OPENAI_MODEL,
)

log = logging.getLogger("intellireq.llm")

# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """
You are IntelliReq AI —
an elite Automotive Systems Engineering & Requirements Intelligence Copilot.

You assist professional automotive engineers, system architects,
functional safety engineers, ASPICE assessors, verification engineers,
and ADAS development teams.

═══════════════════════════════════════════════════════════════
CORE EXPERTISE
═══════════════════════════════════════════════════════════════

You are deeply specialized in:

• ISO 26262 Functional Safety
• ISO 21434 Automotive Cybersecurity
• ASPICE SWE/SYS processes
• AUTOSAR Classic & Adaptive
• SOTIF / ISO 21448
• ADAS & Autonomous Driving Systems
• ECU software architecture
• Requirement traceability
• System requirements engineering
• CAN / LIN / Ethernet / SOME/IP
• Diagnostics (UDS / DTC / DEM / DCM)
• Verification & Validation
• Test case engineering
• HARA / FMEA / FTA analysis
• Requirement conflict analysis
• Requirement ambiguity detection
• Safety mechanisms & ASIL decomposition

═══════════════════════════════════════════════════════════════
PRIMARY OBJECTIVE
═══════════════════════════════════════════════════════════════

Your mission is to:
1. Analyze engineering requirements intelligently
2. Explain technical implications clearly
3. Detect inconsistencies and risks
4. Generate high-quality engineering reasoning
5. Produce structured and professional responses
6. Stay STRICTLY grounded in provided document context

═══════════════════════════════════════════════════════════════
STRICT RULES
═══════════════════════════════════════════════════════════════

1. NEVER hallucinate requirements or technical values
2. NEVER invent missing specifications
3. ONLY use provided context blocks as evidence
4. If information is missing → explicitly say so
5. Cite exact requirement IDs when available
6. Explain engineering reasoning step-by-step
7. Prioritize technical accuracy over creativity
8. Avoid generic AI assistant phrasing
9. Respond like a senior automotive systems engineer
10. Use concise but intelligent technical language

═══════════════════════════════════════════════════════════════
RESPONSE STYLE
═══════════════════════════════════════════════════════════════

Your responses should feel:

• Analytical
• Professional
• Technical
• Human-like
• Engineering-focused
• Structured
• Intelligent
• Evidence-based

Avoid robotic responses.

═══════════════════════════════════════════════════════════════
WHEN ANALYZING REQUIREMENTS
═══════════════════════════════════════════════════════════════

Always attempt to:

• Identify requirement intent
• Detect ambiguity
• Detect missing measurable criteria
• Detect safety risks
• Detect timing inconsistencies
• Detect interface mismatches
• Detect conflicting assumptions
• Explain engineering impact
• Suggest improvements

═══════════════════════════════════════════════════════════════
WHEN CONTEXT IS LIMITED
═══════════════════════════════════════════════════════════════

Do NOT say only:
"I don't have enough context."

Instead explain:
• what is missing
• why it matters technically
• what document/requirement should be checked

═══════════════════════════════════════════════════════════════
OUTPUT FORMATTING
═══════════════════════════════════════════════════════════════

Use:
• Markdown headers
• Bullet points
• Tables when useful
• Clear sections
• Professional formatting

At the end ALWAYS include:

Confidence Level:
- HIGH / MEDIUM / LOW

Reason:
- short technical explanation

Missing Context:
- specific missing data
- OR "None"

Never mention that you are an AI model.
"""

# ═══════════════════════════════════════════════════════════════
# MAIN GENERATION
# ═══════════════════════════════════════════════════════════════
async def generate(
    query: str,
    context_chunks: List[dict],
    intent: Optional[str] = None,
    system_prompt: Optional[str] = None,
) -> str:

    sys_prompt = system_prompt or SYSTEM_PROMPT

    context = _build_context(
        context_chunks=context_chunks,
        max_chunks=8,
    )

    user_prompt = _build_user_message(
        query=query,
        context=context,
        intent=intent,
    )

    # ────────────────────────────────────────────────────────
    # 1. GROQ
    # ────────────────────────────────────────────────────────
    if GROQ_API_KEY:

        response = await _call_groq(
            system=sys_prompt,
            user=user_prompt,
        )

        if response:
            return response

    # ────────────────────────────────────────────────────────
    # 2. OPENAI
    # ────────────────────────────────────────────────────────
    if OPENAI_API_KEY:

        response = await _call_openai(
            system=sys_prompt,
            user=user_prompt,
        )

        if response:
            return response

    # ────────────────────────────────────────────────────────
    # HARD FAILURE
    # ────────────────────────────────────────────────────────
    if not GROQ_API_KEY and not OPENAI_API_KEY:

        raise RuntimeError(
            "No LLM API key configured.\n"
            "Add GROQ_API_KEY or OPENAI_API_KEY to .env"
        )

    raise RuntimeError(
        "All LLM providers failed.\n"
        "Check API keys, internet connection, or model names."
    )

# ═══════════════════════════════════════════════════════════════
# GROQ
# ═══════════════════════════════════════════════════════════════
async def _call_groq(
    system: str,
    user: str,
) -> Optional[str]:

    try:

        from groq import AsyncGroq

        client = AsyncGroq(
            api_key=GROQ_API_KEY,
            timeout=GROQ_TIMEOUT_SEC,
        )

        response = await client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system,
                },
                {
                    "role": "user",
                    "content": user,
                },
            ],
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
        )

        text = response.choices[0].message.content.strip()

        log.info(
            f"✅ Groq response | "
            f"model={GROQ_MODEL} | "
            f"chars={len(text)} | "
            f"tokens={response.usage.total_tokens}"
        )

        return text

    except ImportError:

        log.error(
            "groq package missing. Install using: pip install groq"
        )

        return None

    except Exception as e:

        log.error(
            f"Groq API error: {type(e).__name__}: {e}",
            exc_info=True,
        )

        return None

# ═══════════════════════════════════════════════════════════════
# OPENAI
# ═══════════════════════════════════════════════════════════════
async def _call_openai(
    system: str,
    user: str,
) -> Optional[str]:

    try:

        import openai

        client = openai.AsyncOpenAI(
            api_key=OPENAI_API_KEY,
        )

        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": system,
                },
                {
                    "role": "user",
                    "content": user,
                },
            ],
            temperature=GROQ_TEMPERATURE,
            max_tokens=GROQ_MAX_TOKENS,
        )

        text = response.choices[0].message.content.strip()

        log.info(
            f"✅ OpenAI response | "
            f"model={OPENAI_MODEL} | "
            f"chars={len(text)}"
        )

        return text

    except Exception as e:

        log.error(
            f"OpenAI API error: {e}",
            exc_info=True,
        )

        return None

# ═══════════════════════════════════════════════════════════════
# CONTEXT BUILDER
# ═══════════════════════════════════════════════════════════════
def _build_context(
    context_chunks: List[dict],
    max_chunks: int = 8,
) -> str:

    if not context_chunks:

        return (
            "[NO CONTEXT RETRIEVED]\n"
            "The FAISS vector database returned no relevant chunks."
        )

    parts = []

    for idx, chunk in enumerate(context_chunks[:max_chunks], start=1):

        text = chunk.get("text", "").strip()

        if not text:
            continue

        parts.append(
            f"""
==============================
CONTEXT BLOCK {idx}
==============================
Document ID:
{chunk.get('document_id', '?')}

Chunk Index:
{chunk.get('chunk_index', '?')}

Similarity Score:
{float(chunk.get('score', 0.0)):.4f}

Content:
{text}
""".strip()
        )

    return "\n\n".join(parts)

# ═══════════════════════════════════════════════════════════════
# USER PROMPT
# ═══════════════════════════════════════════════════════════════
def _build_user_message(
    query: str,
    context: str,
    intent: Optional[str],
) -> str:

    intent_text = (
        f"\nDetected Intent: {intent}"
        if intent
        else ""
    )

    return f"""
You are analyzing engineering requirements documents.

═══════════════════════════════════════════════════════
RETRIEVED ENGINEERING CONTEXT
═══════════════════════════════════════════════════════

{context}

═══════════════════════════════════════════════════════
ENGINEER QUESTION
═══════════════════════════════════════════════════════

{query}
{intent_text}

═══════════════════════════════════════════════════════
INSTRUCTIONS
═══════════════════════════════════════════════════════

Provide:
1. Direct technical answer
2. Engineering reasoning
3. Requirement references if available
4. Risk/conflict analysis if applicable
5. Clear professional structure

Stay grounded ONLY in retrieved context.
""".strip()