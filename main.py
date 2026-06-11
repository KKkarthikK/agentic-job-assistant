"""
Agentic Job Assistant — Main Entry Point
Author: Kartheek Kamadana
GitHub: github.com/kartheek-kamadana/agentic-job-assistant

Run: python main.py --jd "path/to/jd.txt" or paste JD interactively
"""

import argparse
import json
import sys
from pathlib import Path

from src.agents.graph import run_agent
from src.utils.logger import get_logger
from src.utils.display import print_banner, print_results

logger = get_logger(__name__)


SAMPLE_PROFILE = {
    "name": "Kartheek Kamadana",
    "email": "karthi.kamadana@gmail.com",
    "years_experience": 7,
    "current_role": "Senior ML Engineer",
    "skills": [
        "Python", "PySpark", "Kafka", "Apache Airflow", "Delta Lake",
        "PyTorch", "Scikit-Learn", "LangGraph", "LangChain", "Claude API",
        "FAISS", "Sentence-BERT", "MLflow", "AWS SageMaker", "Docker",
        "Kubernetes", "FastAPI", "SQL", "XGBoost", "LightGBM", "LSTM", "ARIMA"
    ],
    "experience": [
        {
            "company": "Chicago Education Advocacy Cooperative",
            "role": "Senior ML Engineer — ML Lead",
            "duration": "Aug 2025 – Present",
            "highlights": [
                "Built agentic AI pipeline (LangGraph + Claude API) — 60% reduction in manual review",
                "Deployed anomaly detection platform on 2M+ records — 35% accuracy improvement",
                "Built ETL pipeline (PySpark + Airflow) — 40% latency reduction"
            ]
        },
        {
            "company": "Optum (UnitedHealth Group)",
            "role": "Senior Data Engineer & ML Engineer",
            "duration": "Jul 2021 – Mar 2023",
            "highlights": [
                "Fine-tuned BERT on 120K records — 68% to 91% accuracy — Bravo Award",
                "Built Spark ETL processing 100M+ records from MicrosoftSQL and Oracle",
                "Deployed ML anomaly detection with XGBoost + LightGBM + statistical control charts"
            ]
        },
        {
            "company": "Toyota Motor North America",
            "role": "Data Engineer & ML Researcher",
            "duration": "Jan 2019 – Jul 2021",
            "highlights": [
                "LSTM + ARIMA anomaly detection on manufacturing sensor data — $50M+ budget impact",
                "PySpark + Kafka pipeline for 100M+ records from 5 global equipment sources",
                "GPT-3 inference pipeline — published GDIA Research Series 2021"
            ]
        }
    ],
    "education": "M.S. Data Analytics, Clark University (GPA 3.8) — 2023–2025",
    "certifications": [
        "TensorFlow Developer Certificate — DeepLearning.AI",
        "Microsoft Azure Data Scientist Associate"
    ]
}


def load_jd(path: str) -> str:
    """Load job description from file."""
    return Path(path).read_text(encoding="utf-8")


def interactive_jd() -> str:
    """Prompt user to paste JD interactively."""
    print("\nPaste the job description below.")
    print("When done, press Enter twice:\n")
    lines = []
    blank_count = 0
    while blank_count < 2:
        line = input()
        if line == "":
            blank_count += 1
        else:
            blank_count = 0
        lines.append(line)
    return "\n".join(lines).strip()


def main():
    parser = argparse.ArgumentParser(
        description="Agentic Job Assistant — AI-powered job application generator"
    )
    parser.add_argument("--jd",      type=str, help="Path to job description text file")
    parser.add_argument("--profile", type=str, help="Path to candidate profile JSON file")
    parser.add_argument("--output",  type=str, default="outputs/result.json",
                        help="Output file path (default: outputs/result.json)")
    parser.add_argument("--no-escalation", action="store_true",
                        help="Disable human-in-the-loop escalation (auto-proceed)")
    args = parser.parse_args()

    print_banner()

    # Load JD
    if args.jd:
        logger.info(f"Loading JD from {args.jd}")
        job_description = load_jd(args.jd)
    else:
        job_description = interactive_jd()

    if not job_description.strip():
        print("Error: No job description provided.")
        sys.exit(1)

    # Load profile
    if args.profile:
        with open(args.profile) as f:
            candidate_profile = json.load(f)
    else:
        candidate_profile = SAMPLE_PROFILE
        logger.info("Using default candidate profile (Kartheek Kamadana)")

    # Run agent
    print("\n🤖 Starting Agentic AI pipeline...\n")
    final_state = run_agent(
        job_description=job_description,
        candidate_profile=candidate_profile,
        auto_proceed=args.no_escalation,
    )

    # Display and save results
    print_results(final_state)

    Path(args.output).parent.mkdir(exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({
            "company":          final_state.get("company_name"),
            "role":             final_state.get("role_title"),
            "fit_score":        final_state.get("fit_score"),
            "matched_skills":   final_state.get("matched_skills"),
            "missing_skills":   final_state.get("missing_skills"),
            "tailored_summary": final_state.get("tailored_summary"),
            "cover_letter":     final_state.get("cover_letter"),
        }, f, indent=2)

    print(f"\n✅ Results saved to {args.output}")


if __name__ == "__main__":
    main()
