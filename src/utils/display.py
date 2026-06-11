"""Terminal display helpers — clean output for demos."""


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║          🤖  Agentic Job Assistant                       ║
║          Built with LangGraph + Claude API               ║
║          github.com/kartheek-kamadana                    ║
╚══════════════════════════════════════════════════════════╝
""")


def print_results(state: dict):
    score = state.get("fit_score", 0)
    bar   = "█" * int(score * 20) + "░" * (20 - int(score * 20))

    print("\n" + "="*60)
    print("📊  RESULTS")
    print("="*60)
    print(f"  Company   : {state.get('company_name')}")
    print(f"  Role      : {state.get('role_title')}")
    print(f"  Fit Score : [{bar}] {score:.0%}")
    print(f"  Escalated : {'Yes ⚠️' if state.get('needs_human_review') else 'No ✅'}")

    print("\n📌  Matched Skills:")
    for s in state.get("matched_skills", []):
        print(f"     ✓ {s}")

    if state.get("missing_skills"):
        print("\n⚠️   Missing Skills:")
        for s in state.get("missing_skills", []):
            print(f"     ✗ {s}")

    print("\n📝  Tailored Resume Summary:")
    print("─"*60)
    print(state.get("tailored_summary", ""))

    print("\n📬  Cover Letter:")
    print("─"*60)
    print(state.get("cover_letter", ""))
    print("="*60)
