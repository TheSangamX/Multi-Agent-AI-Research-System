"""
Research pipeline: runs all agents and chains in order.

topic -> search agent -> reader agent -> writer -> critic
                                           ^          |
                                           +----------+
                          (if score is low, rewrite once using the critic's feedback)
"""

from agents import critic_chain, reader_agent, search_agent, writer_chain

MIN_GOOD_SCORE = 7   # below this, the report is rewritten once


def _last_message(result) -> str:
    """Get the final text answer from an agent result."""
    return result["messages"][-1].content


def run_research(topic: str, on_step=None) -> dict:
    """
    Run the full research pipeline for a topic.

    on_step: optional function called with a short status message at each step
             (used by the Streamlit UI to show progress).
    Returns a dict with every stage's output.
    """

    def update(message: str):
        if on_step:
            on_step(message)

    # ---------- Step 1: Search ----------
    update("🔎 Searching the web...")
    search_result = search_agent.invoke(
        {"messages": [{"role": "user", "content": f"Find sources about: {topic}"}]}
    )
    search_output = _last_message(search_result)

    # ---------- Step 2: Read ----------
    update("📖 Reading the best sources...")
    reader_result = reader_agent.invoke(
        {"messages": [{
            "role": "user",
            "content": f"Topic: {topic}\n\nSearch results:\n{search_output[:2500]}",
        }]}
    )
    research_notes = _last_message(reader_result)

    # ---------- Step 3: Write ----------
    update("✍️ Writing the report...")
    report = writer_chain.invoke({"topic": topic, "research": research_notes})

    # ---------- Step 4: Critique ----------
    update("🧐 Reviewing the report...")
    critique = critic_chain.invoke({"topic": topic, "report": report})

    # ---------- Step 5: Rewrite once if the score is low ----------
    rewritten = False
    if critique.score < MIN_GOOD_SCORE:
        update(f"🔁 Score {critique.score}/10 is low. Improving the report...")

        feedback = "\n".join(f"- {item}" for item in critique.improvements)
        research_with_feedback = (
            f"{research_notes}\n\n"
            f"A reviewer gave the previous draft {critique.score}/10. "
            f"Fix these issues in the new report:\n{feedback}"
        )

        report = writer_chain.invoke({"topic": topic, "research": research_with_feedback})
        critique = critic_chain.invoke({"topic": topic, "report": report})
        rewritten = True

    update("✅ Done!")

    return {
        "topic": topic,
        "search_output": search_output,
        "research_notes": research_notes,
        "report": report,
        "critique": critique,
        "rewritten": rewritten,
    }


# ---------- Test in the terminal: `python pipeline.py` ----------
if __name__ == "__main__":
    topic = input("Research topic: ").strip() or "Latest developments in AI agents"

    result = run_research(topic, on_step=print)

    print("\n" + "=" * 60)
    print("REPORT")
    print("=" * 60)
    print(result["report"])

    critique = result["critique"]
    print("\n" + "=" * 60)
    print(f"CRITIQUE: {critique.score}/10  (rewritten: {result['rewritten']})")
    print("=" * 60)
    print("Verdict:", critique.verdict)
    print("\nStrengths:")
    for s in critique.strengths:
        print(" -", s)
    print("\nImprovements:")
    for i in critique.improvements:
        print(" -", i)