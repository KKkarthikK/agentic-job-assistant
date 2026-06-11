"""
Tests for the Agentic Job Assistant.
Run: pytest tests/ -v
"""

import pytest
from unittest.mock import patch, MagicMock
from src.agents.nodes import parse_jd_node, score_fit_node, confidence_check_node

SAMPLE_JD = """
Data Engineer at Tesla.
Required: Python, PySpark, Kafka, Airflow, PyTorch, Scikit-Learn.
Build anomaly detection platforms for manufacturing quality.
"""

SAMPLE_PROFILE = {
    "name": "Kartheek Kamadana",
    "years_experience": 7,
    "skills": ["Python", "PySpark", "Kafka", "Airflow", "PyTorch", "Scikit-Learn"],
    "experience": [
        {
            "company": "Toyota Motor North America",
            "role": "Data Engineer",
            "highlights": ["Built LSTM anomaly detection — $50M impact"]
        }
    ]
}

SAMPLE_STATE = {
    "job_description": SAMPLE_JD,
    "candidate_profile": SAMPLE_PROFILE,
    "audit_trail": [],
    "company_name": "Tesla",
    "role_title": "Data Engineer",
    "required_skills": ["Python", "PySpark", "Kafka", "PyTorch"],
    "nice_to_have": [],
    "responsibilities": ["Build anomaly detection", "Design ETL pipelines"],
    "fit_score": 0.85,
    "confidence": 0.80,
    "matched_skills": ["Python", "PySpark", "Kafka", "PyTorch"],
    "missing_skills": [],
    "fit_reasoning": "Strong match across all required skills.",
    "tailored_summary": "",
    "auto_proceed": True,
    "needs_human_review": False,
    "human_feedback": "",
    "messages": [],
    "error": "",
}


def test_confidence_check_proceeds():
    """High confidence state should route to generate_summary."""
    state = {**SAMPLE_STATE, "fit_score": 0.85, "confidence": 0.80}
    result = confidence_check_node(state)
    assert "audit_trail" in result
    assert result["audit_trail"][-1]["data"]["decision"] == "PROCEED"


def test_confidence_check_escalates():
    """Low confidence state should route to human_escalation."""
    state = {**SAMPLE_STATE, "fit_score": 0.30, "confidence": 0.50}
    result = confidence_check_node(state)
    assert result["audit_trail"][-1]["data"]["decision"] == "ESCALATE"


@patch("src.agents.nodes._llm")
def test_parse_jd_extracts_fields(mock_llm):
    """parse_jd_node should extract company, role, skills from JD."""
    mock_llm.return_value = '''{
        "company_name": "Tesla",
        "role_title": "Data Engineer",
        "required_skills": ["Python", "PySpark", "Kafka"],
        "nice_to_have": ["Scala"],
        "responsibilities": ["Build ETL", "Anomaly detection"]
    }'''

    state = {"job_description": SAMPLE_JD, "audit_trail": []}
    result = parse_jd_node(state)

    assert result["company_name"] == "Tesla"
    assert result["role_title"] == "Data Engineer"
    assert "Python" in result["required_skills"]
    assert len(result["audit_trail"]) == 1


@patch("src.agents.nodes._llm")
def test_score_fit_returns_float(mock_llm):
    """score_fit_node should return numeric fit_score and confidence."""
    mock_llm.return_value = '''{
        "fit_score": 0.88,
        "confidence": 0.82,
        "matched_skills": ["Python", "PySpark"],
        "missing_skills": [],
        "fit_reasoning": "Strong match."
    }'''

    result = score_fit_node(SAMPLE_STATE)

    assert isinstance(result["fit_score"], float)
    assert isinstance(result["confidence"], float)
    assert 0.0 <= result["fit_score"] <= 1.0
    assert "matched_skills" in result
