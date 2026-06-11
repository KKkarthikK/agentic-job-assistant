"""
Agent Graph — LangGraph State Machine
Defines the full multi-step agentic pipeline with:
- Typed state
- 8 nodes
- Conditional routing (confidence gate + human-in-the-loop)
- Full audit trail
"""

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

from src.agents.nodes import (
    parse_jd_node,
    research_company_node,
    score_fit_node,
    confidence_check_node,
    human_escalation_node,
    generate_summary_node,
    generate_cover_letter_node,
    audit_log_node,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── SHARED STATE ──────────────────────────────────────────────────────────────
class AgentState(TypedDict):
    # ── Inputs
    job_description:    str
    candidate_profile:  dict
    auto_proceed:       bool          # skip human escalation in CI/test mode

    # ── Parsed from JD
    company_name:       str
    role_title:         str
    required_skills:    list
    nice_to_have:       list
    responsibilities:   list

    # ── Research
    company_summary:    str
    company_culture:    str
    recent_news:        str

    # ── Scoring
    fit_score:          float         # 0.0 – 1.0
    confidence:         float         # agent's self-assessed confidence
    matched_skills:     list
    missing_skills:     list
    fit_reasoning:      str

    # ── Outputs
    tailored_summary:   str
    cover_letter:       str

    # ── Control flow
    needs_human_review: bool
    human_feedback:     str

    # ── Tracking
    messages:           Annotated[list[BaseMessage], add_messages]
    audit_trail:        list
    error:              str


# ── ROUTING ───────────────────────────────────────────────────────────────────
def route_confidence(state: AgentState) -> Literal["generate_summary", "human_escalation"]:
    """
    Confidence gate after scoring.
    If fit_score < 0.40 or confidence < 0.65 → escalate to human.
    auto_proceed=True bypasses this (useful for testing / CI).
    """
    if state.get("auto_proceed", False):
        return "generate_summary"

    score      = state.get("fit_score", 0.5)
    confidence = state.get("confidence", 0.5)

    if score < 0.40 or confidence < 0.65:
        logger.warning(f"Gate: ESCALATE (score={score:.2f}, conf={confidence:.2f})")
        return "human_escalation"

    logger.info(f"Gate: PROCEED (score={score:.2f}, conf={confidence:.2f})")
    return "generate_summary"


def route_post_human(state: AgentState) -> Literal["generate_summary", "__end__"]:
    """After human review, proceed or abort."""
    feedback = state.get("human_feedback", "proceed").lower()
    if feedback in ["abort", "stop", "cancel", "no"]:
        logger.info("Human chose to abort run.")
        return "__end__"
    return "generate_summary"


# ── BUILD GRAPH ───────────────────────────────────────────────────────────────
def build_graph() -> StateGraph:
    """
    Constructs and compiles the LangGraph agent.

    Pipeline:
        parse_jd → research_company → score_fit → confidence_check
                                                        │
                                          ┌─────────────┴──────────────┐
                                     (high conf)                 (low conf)
                                          │                            │
                                   generate_summary          human_escalation
                                          │                            │
                                   generate_cover_letter    generate_summary
                                          │
                                      audit_log → END
    """
    g = StateGraph(AgentState)

    g.add_node("parse_jd",              parse_jd_node)
    g.add_node("research_company",      research_company_node)
    g.add_node("score_fit",             score_fit_node)
    g.add_node("confidence_check",      confidence_check_node)
    g.add_node("human_escalation",      human_escalation_node)
    g.add_node("generate_summary",      generate_summary_node)
    g.add_node("generate_cover_letter", generate_cover_letter_node)
    g.add_node("audit_log",             audit_log_node)

    g.set_entry_point("parse_jd")

    g.add_edge("parse_jd",          "research_company")
    g.add_edge("research_company",  "score_fit")
    g.add_edge("score_fit",         "confidence_check")

    g.add_conditional_edges(
        "confidence_check",
        route_confidence,
        {
            "generate_summary":  "generate_summary",
            "human_escalation":  "human_escalation",
        }
    )

    g.add_conditional_edges(
        "human_escalation",
        route_post_human,
        {
            "generate_summary": "generate_summary",
            "__end__":          END,
        }
    )

    g.add_edge("generate_summary",      "generate_cover_letter")
    g.add_edge("generate_cover_letter", "audit_log")
    g.add_edge("audit_log",             END)

    return g.compile()


# ── RUNNER ────────────────────────────────────────────────────────────────────
def run_agent(job_description: str, candidate_profile: dict,
              auto_proceed: bool = False) -> AgentState:
    """
    Run the full agentic pipeline.

    Args:
        job_description:   Raw JD text
        candidate_profile: Candidate background dict
        auto_proceed:      Skip human escalation (test/CI mode)

    Returns:
        Final AgentState with all outputs and audit trail
    """
    agent = build_graph()

    initial: AgentState = {
        "job_description":    job_description,
        "candidate_profile":  candidate_profile,
        "auto_proceed":       auto_proceed,
        "messages":           [],
        "audit_trail":        [],
        "needs_human_review": False,
        "human_feedback":     "",
        "error":              "",
        # Pre-fill optional fields with defaults
        "company_name":       "",
        "role_title":         "",
        "required_skills":    [],
        "nice_to_have":       [],
        "responsibilities":   [],
        "company_summary":    "",
        "company_culture":    "",
        "recent_news":        "",
        "fit_score":          0.0,
        "confidence":         0.0,
        "matched_skills":     [],
        "missing_skills":     [],
        "fit_reasoning":      "",
        "tailored_summary":   "",
        "cover_letter":       "",
    }

    logger.info("Agent pipeline started.")
    result = agent.invoke(initial)
    logger.info("Agent pipeline complete.")
    return result
