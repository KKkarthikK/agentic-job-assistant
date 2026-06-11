"""
Agent Nodes — one function per LangGraph node.
Each receives full AgentState, does its job, returns only updated fields.
"""

import json
import re
from datetime import datetime, timezone

import anthropic
from src.utils.logger import get_logger
from src.utils.config import load_config
from src.tools.search_tool import search_company

logger = get_logger(__name__)
config = load_config()
client = anthropic.Anthropic()


# ── HELPERS ───────────────────────────────────────────────────────────────────
def _llm(system: str, prompt: str, max_tokens: int = 1200) -> str:
    """Call Claude API."""
    resp = client.messages.create(
        model=config["agent"]["model"],
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.content[0].text.strip()


def _parse_json(raw: str) -> dict:
    """Extract JSON from LLM output safely."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass
    return {}


def _audit(state: dict, node: str, data: dict) -> list:
    trail = list(state.get("audit_trail", []))
    trail.append({
        "node":      node,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data":      data,
    })
    return trail


# ── NODE 1 — PARSE JD ─────────────────────────────────────────────────────────
def parse_jd_node(state: dict) -> dict:
    """Extract structured fields from raw job description."""
    logger.info("[1/8] parse_jd")

    result = _parse_json(_llm(
        system="You are a job description parser. Return ONLY valid JSON. No markdown.",
        prompt=f"""Parse this job description. Return JSON with exactly these keys:
{{
  "company_name": "...",
  "role_title": "...",
  "required_skills": ["skill1", "skill2"],
  "nice_to_have": ["skill1"],
  "responsibilities": ["resp1", "resp2", "resp3"]
}}

JD:
{state['job_description']}"""
    ))

    return {
        "company_name":    result.get("company_name", "Unknown Company"),
        "role_title":      result.get("role_title", "Unknown Role"),
        "required_skills": result.get("required_skills", []),
        "nice_to_have":    result.get("nice_to_have", []),
        "responsibilities":result.get("responsibilities", []),
        "audit_trail":     _audit(state, "parse_jd", {
            "company": result.get("company_name"),
            "role":    result.get("role_title"),
            "skills_found": len(result.get("required_skills", [])),
        }),
    }


# ── NODE 2 — RESEARCH COMPANY ─────────────────────────────────────────────────
def research_company_node(state: dict) -> dict:
    """Research company using web search + LLM summarization."""
    logger.info(f"[2/8] research_company — {state['company_name']}")

    raw_results = search_company(state["company_name"])

    info = _parse_json(_llm(
        system="You are a company research analyst. Return ONLY valid JSON. No markdown.",
        prompt=f"""Summarize this company for a job applicant. Return JSON:
{{
  "summary": "2-3 sentence company overview",
  "culture": "1-2 sentence culture/values",
  "news": "Most relevant recent development (1 sentence)"
}}

Search results about {state['company_name']}:
{raw_results[:3000]}""",
        max_tokens=400
    ))

    return {
        "company_summary": info.get("summary", f"{state['company_name']} is a leading company in its field."),
        "company_culture": info.get("culture", ""),
        "recent_news":     info.get("news", ""),
        "audit_trail":     _audit(state, "research_company", {
            "company": state["company_name"],
            "data_found": bool(info),
        }),
    }


# ── NODE 3 — SCORE FIT ────────────────────────────────────────────────────────
def score_fit_node(state: dict) -> dict:
    """Score candidate fit against JD. Returns 0-1 score + reasoning."""
    logger.info("[3/8] score_fit")

    profile = state["candidate_profile"]

    result = _parse_json(_llm(
        system="You are a technical recruiter. Score objectively. Return ONLY valid JSON.",
        prompt=f"""Score this candidate for the role. Return JSON:
{{
  "fit_score": 0.0-1.0,
  "confidence": 0.0-1.0,
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["skill1"],
  "fit_reasoning": "2-3 sentence explanation of fit"
}}

Role: {state['role_title']} at {state['company_name']}
Required Skills: {state['required_skills']}
Nice to Have: {state.get('nice_to_have', [])}
Key Responsibilities: {state.get('responsibilities', [])}

Candidate Profile:
- Skills: {profile.get('skills', [])}
- Experience: {[f"{e['role']} at {e['company']}" for e in profile.get('experience', [])]}
- Top achievements: {[h for e in profile.get('experience', []) for h in e.get('highlights', [])[:1]]}
""",
        max_tokens=500
    ))

    return {
        "fit_score":      float(result.get("fit_score", 0.5)),
        "confidence":     float(result.get("confidence", 0.5)),
        "matched_skills": result.get("matched_skills", []),
        "missing_skills": result.get("missing_skills", []),
        "fit_reasoning":  result.get("fit_reasoning", ""),
        "audit_trail":    _audit(state, "score_fit", {
            "fit_score":  result.get("fit_score"),
            "confidence": result.get("confidence"),
        }),
    }


# ── NODE 4 — CONFIDENCE CHECK ─────────────────────────────────────────────────
def confidence_check_node(state: dict) -> dict:
    """
    Passthrough node. Routing logic lives in graph.py route_confidence().
    This node just logs the gate decision.
    """
    score = state.get("fit_score", 0)
    conf  = state.get("confidence", 0)
    decision = "ESCALATE" if (score < 0.40 or conf < 0.65) else "PROCEED"
    logger.info(f"[4/8] confidence_check — fit={score:.0%} conf={conf:.0%} → {decision}")

    return {
        "audit_trail": _audit(state, "confidence_check", {
            "fit_score":  score,
            "confidence": conf,
            "decision":   decision,
        })
    }


# ── NODE 5 — HUMAN ESCALATION ─────────────────────────────────────────────────
def human_escalation_node(state: dict) -> dict:
    """
    Pauses the agent. In production: sends Slack/email notification.
    In demo: terminal prompt.
    """
    logger.warning("[5/8] human_escalation — requesting human review")

    print("\n" + "="*60)
    print("⚠️  AGENT ESCALATION — Human Review Required")
    print("="*60)
    print(f"  Company   : {state.get('company_name')}")
    print(f"  Role      : {state.get('role_title')}")
    print(f"  Fit Score : {state.get('fit_score', 0):.0%}")
    print(f"  Confidence: {state.get('confidence', 0):.0%}")
    print(f"  Reasoning : {state.get('fit_reasoning', '')}")
    print(f"  Missing   : {state.get('missing_skills', [])}")
    print()
    print("  Type 'proceed' to continue generating outputs")
    print("  Type 'abort' to stop")
    print("="*60)

    feedback = input("  Your decision: ").strip().lower() or "proceed"

    return {
        "needs_human_review": True,
        "human_feedback":     feedback,
        "audit_trail": _audit(state, "human_escalation", {
            "feedback":   feedback,
            "fit_score":  state.get("fit_score"),
        }),
    }


# ── NODE 6 — GENERATE TAILORED SUMMARY ───────────────────────────────────────
def generate_summary_node(state: dict) -> dict:
    """
    Generates 3-sentence resume summary:
    - Sentence 1: years + top JD-matched skills
    - Sentence 2: strongest achievement with metric
    - Sentence 3: why this company specifically
    """
    logger.info("[6/8] generate_summary")

    profile = state.get("candidate_profile", {})
    human_note = ""
    if state.get("human_feedback") and state["human_feedback"] not in ["abort", "stop", "cancel"]:
        human_note = f"\nAlso incorporate this human reviewer feedback: {state['human_feedback']}"

    summary = _llm(
        system="""You are an expert resume writer for senior tech roles.
Write powerful, ATS-optimized, human-readable summaries.
Use exact skill names from the JD. No filler words.""",
        prompt=f"""Write a 3-sentence resume summary.

Role: {state.get('role_title')} at {state.get('company_name')}
Required JD skills (use these exact names): {state.get('required_skills')}
Candidate matched skills: {state.get('matched_skills')}
Fit reasoning: {state.get('fit_reasoning')}
Candidate years of experience: {profile.get('years_experience')}
Candidate top achievements:
{chr(10).join([h for e in profile.get('experience', []) for h in e.get('highlights', [])[:1]])}
{human_note}

Rules:
1. Sentence 1: X years of experience + 3 exact JD skill names
2. Sentence 2: Strongest quantified achievement from experience above
3. Sentence 3: One specific reason for applying to THIS company
Output only the 3 sentences. No labels. No intro.""",
        max_tokens=250
    )

    return {
        "tailored_summary": summary,
        "audit_trail": _audit(state, "generate_summary", {"chars": len(summary)}),
    }


# ── NODE 7 — GENERATE COVER LETTER ───────────────────────────────────────────
def generate_cover_letter_node(state: dict) -> dict:
    """
    Generates 4-paragraph cover letter:
    Para 1 — Hook specific to company
    Para 2 — Strongest relevant experience + metric
    Para 3 — Why this company (culture/news)
    Para 4 — CTA
    """
    logger.info("[7/8] generate_cover_letter")

    profile = state.get("candidate_profile", {})

    letter = _llm(
        system="""You are an expert cover letter writer for senior engineering roles.
Write specific, confident, non-generic letters.
Never use: 'I am excited', 'I am passionate', 'I am writing to apply'.
Sound like a senior professional, not a job seeker.""",
        prompt=f"""Write a cover letter for:

Candidate: {profile.get('name')}
Role: {state.get('role_title')}
Company: {state.get('company_name')}
Company overview: {state.get('company_summary')}
Company culture: {state.get('company_culture')}
Recent news: {state.get('recent_news')}
Matched skills: {state.get('matched_skills')}
Top responsibilities from JD: {state.get('responsibilities', [])[:3]}
Candidate summary: {state.get('tailored_summary')}

Structure (write exactly 4 paragraphs):
Para 1 (2 sentences): Specific hook about what {state.get('company_name')} is building + role name
Para 2 (3 sentences): Most relevant experience with a number/metric
Para 3 (2 sentences): Why THIS company using company_culture or recent_news
Para 4 (1 sentence): Professional close with call to action

No greeting line needed. Start directly with Para 1.""",
        max_tokens=500
    )

    return {
        "cover_letter": letter,
        "audit_trail": _audit(state, "generate_cover_letter", {"chars": len(letter)}),
    }


# ── NODE 8 — AUDIT LOG ────────────────────────────────────────────────────────
def audit_log_node(state: dict) -> dict:
    """Write complete audit trail to JSON. Every run is traceable."""
    logger.info("[8/8] audit_log")

    import os
    os.makedirs("outputs", exist_ok=True)

    ts      = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    company = state.get("company_name", "unknown").replace(" ", "_").lower()
    path    = f"outputs/audit_{company}_{ts}.json"

    payload = {
        "metadata": {
            "timestamp":   datetime.now(timezone.utc).isoformat(),
            "company":     state.get("company_name"),
            "role":        state.get("role_title"),
            "fit_score":   state.get("fit_score"),
            "confidence":  state.get("confidence"),
            "escalated":   state.get("needs_human_review", False),
        },
        "outputs": {
            "tailored_summary": state.get("tailored_summary"),
            "cover_letter":     state.get("cover_letter"),
            "matched_skills":   state.get("matched_skills"),
            "missing_skills":   state.get("missing_skills"),
            "fit_reasoning":    state.get("fit_reasoning"),
        },
        "audit_trail": state.get("audit_trail", []),
    }

    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

    logger.info(f"Audit saved → {path}")

    return {
        "audit_trail": _audit(state, "audit_log", {"file": path}),
    }
