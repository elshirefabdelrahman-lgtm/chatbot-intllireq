"""
IntelliReq AI — rag/intent_analyzer.py

Query intent analyzer — makes the chatbot behave like an AI Copilot.

Before FAISS retrieval, every query is analyzed to:
1. Detect the engineer's intent (conflict_check, ambiguity_detect, etc.)
2. Expand the query with domain keywords for better retrieval
3. Set retrieval parameters based on intent
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional


class Intent(str, Enum):
    CONFLICT_CHECK    = "conflict_check"
    AMBIGUITY_DETECT  = "ambiguity_detect"
    REQUIREMENT_FIND  = "requirement_find"
    COMPLIANCE_CHECK  = "compliance_check"
    TEST_CASE_GEN     = "test_case_generation"
    TRACEABILITY      = "traceability"
    SUMMARY           = "summary"
    COMPARISON        = "comparison"
    SAFETY_ANALYSIS   = "safety_analysis"
    GENERAL           = "general"


@dataclass
class QueryAnalysis:
    original_query: str
    intent: Intent
    expanded_query: str        # query augmented with domain keywords
    retrieval_top_k: int       # how many chunks to retrieve
    intent_label: str          # human-readable intent description
    requires_full_doc: bool    # whether to retrieve from all docs


_INTENT_PATTERNS = [
    (Intent.CONFLICT_CHECK,   r"conflict|contradict|inconsisten|clash|overlap|same.*different|incompatib"),
    (Intent.AMBIGUITY_DETECT, r"ambig|unclear|vague|undefined|missing.*criteria|imprecise|TBD|TBC"),
    (Intent.TEST_CASE_GEN,    r"test case|test plan|verification|validate|verify|TC-|testing strategy|HILS|SILS"),
    (Intent.COMPLIANCE_CHECK, r"iso 26262|aspice|autosar|sotif|r155|r156|21434|compliance|conform|standard"),
    (Intent.TRACEABILITY,     r"trace|link|map|depend|upstream|downstream|REQ-.*to|covers"),
    (Intent.SUMMARY,          r"summar|overview|brief|list all|what are|show me all|enumerate"),
    (Intent.COMPARISON,       r"compare|versus|vs|difference|between.*and|contrast"),
    (Intent.SAFETY_ANALYSIS,  r"asil|hazard|ftti|safety goal|safe state|fail.*safe|fmea|fta|risk"),
    (Intent.REQUIREMENT_FIND, r"find|search|locate|REQ-\d+|requirement.*about|which.*require"),
]

_INTENT_LABELS = {
    Intent.CONFLICT_CHECK:   "Requirement Conflict Analysis",
    Intent.AMBIGUITY_DETECT: "Ambiguity Detection",
    Intent.REQUIREMENT_FIND: "Requirement Search",
    Intent.COMPLIANCE_CHECK: "Standards Compliance Check",
    Intent.TEST_CASE_GEN:    "Test Case Generation",
    Intent.TRACEABILITY:     "Traceability Analysis",
    Intent.SUMMARY:          "Requirements Summary",
    Intent.COMPARISON:       "Specification Comparison",
    Intent.SAFETY_ANALYSIS:  "Safety Analysis",
    Intent.GENERAL:          "General Engineering Query",
}

# Domain keyword expansion per intent
_EXPANSIONS = {
    Intent.CONFLICT_CHECK:   "requirement conflict contradictory incompatible specification clash interface",
    Intent.AMBIGUITY_DETECT: "ambiguous vague unclear undefined criteria measurable acceptance threshold",
    Intent.TEST_CASE_GEN:    "test verification validation method analysis inspection review simulation",
    Intent.COMPLIANCE_CHECK: "ISO 26262 ASIL functional safety standard compliance conformance",
    Intent.TRACEABILITY:     "requirement trace upstream downstream link dependency parent child",
    Intent.SAFETY_ANALYSIS:  "ASIL hazard risk safe state FTTI diagnostic coverage fault tolerant",
    Intent.COMPARISON:       "compare specification difference vs requirement analysis",
    Intent.SUMMARY:          "overview summary list all requirement status",
    Intent.REQUIREMENT_FIND: "requirement specification system shall must",
    Intent.GENERAL:          "requirement engineering automotive specification",
}

_RETRIEVAL_K = {
    Intent.CONFLICT_CHECK:   12,
    Intent.AMBIGUITY_DETECT: 10,
    Intent.TEST_CASE_GEN:    8,
    Intent.COMPLIANCE_CHECK: 10,
    Intent.TRACEABILITY:     10,
    Intent.SAFETY_ANALYSIS:  12,
    Intent.SUMMARY:          15,
    Intent.COMPARISON:       12,
    Intent.REQUIREMENT_FIND: 6,
    Intent.GENERAL:          8,
}


def analyze_query(query: str) -> QueryAnalysis:
    """
    Analyze query intent and produce an expanded retrieval query.

    This is the key differentiator between a dumb RAG retriever
    and an intelligent AI Copilot — we understand WHAT the engineer
    wants before we start searching.
    """
    q_lower = query.lower()
    detected_intent = Intent.GENERAL

    for intent, pattern in _INTENT_PATTERNS:
        if re.search(pattern, q_lower, re.IGNORECASE):
            detected_intent = intent
            break

    # Expand query with domain keywords for better FAISS matching
    domain_expansion = _EXPANSIONS.get(detected_intent, "")
    expanded = f"{query} {domain_expansion}"

    return QueryAnalysis(
        original_query  = query,
        intent          = detected_intent,
        expanded_query  = expanded,
        retrieval_top_k = _RETRIEVAL_K.get(detected_intent, 8),
        intent_label    = _INTENT_LABELS[detected_intent],
        requires_full_doc = detected_intent in (
            Intent.CONFLICT_CHECK,
            Intent.SUMMARY,
            Intent.TRACEABILITY,
            Intent.COMPARISON,
        ),
    )