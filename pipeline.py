"""
Research pipeline: runs all agents and chains in order.

topic -> search agent -> reader agent -> writer -> critic
                                           ^          |
                                           +----------+
                          (if score is low, rewrite once using the critic's feedback)
"""

import re
import time

from agents import Critique, critic_chain, reader_agent, search_agent, writer_chain

MIN_GOOD_SCORE = 7          # below this, the report is rewritten once
MAX_SEARCH_CHARS = 2500     # limit search output sent to the reader (token limit)
MAX_RATE_LIMIT_RETRIES = 5  # how many times to wait and retry on a rate limit (429)


def _last_message(result) -> str:
    """Get the final text answer from an agent result."""
    return result["messages"][-1].content


def _is_rate_limit(error: Exception) -> bool:
    """True if the error is a short 'tokens per minute' (429) error worth waiting for."""
    text = str(error)
    if "tokens per day" in text:      # daily quota: waiting a few seconds won't help
        return False
    return "429" in text or ("rate_limit_exceeded" in text and "Request too large" not in text)


def _wait_seconds(error: Exception) -> float:
    """Read 'Please try again in 2.6s' or '1m5.2s' from the error message (default 15s)."""
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(error))
    if not match:
        return 15
    minutes = int(match.group(1) or 0)
    seconds = minutes * 60 + float(match.group(2)) + 1
    return min(seconds, 60)


def call_with_retry(func, payload, update):
    """
    Call func.invoke(payload). If Groq says 'rate limit', wait and try again.
    The free tier allows only 8000 tokens per minute, so the pipeline
    sometimes has to pause between steps.
    """
    for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
        try:
            return func.invoke(payload)
        except Exception as error:
            if not _is_rate_limit(error) or attempt == MAX_RATE_LIMIT_RETRIES:
                raise
            seconds = _wait_seconds(error)
            update(f"⏳ Rate limit reached. Waiting {seconds:.0f}s, then continuing...")
            time.sleep(seconds)


def safe_critique(topic: str, report: str, update) -> Critique:
    """Run the critic. Retry once, and return a placeholder if it still fails."""
    for _ in range(2):
        try:
            return call_with_retry(critic_chain, {"topic": topic, "report": report}, update)
        except Exception:
            continue

    return Critique(
        score=0,
        strengths=[],
        improvements=["Automatic review failed. Please review the report manually."],
        verdict="Review unavailable",
    )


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
    search_result = call_with_retry(
        search_agent,
        {"messages": [{"role": "user", "content": f"Find sources about: {topic}"}]},
        update,
    )
    search_output = _last_message(search_result)

    # ---------- Step 2: Read ----------
    update("📖 Reading the best sources...")
    reader_result = call_with_retry(
        reader_agent,
        {"messages": [{
            "role": "user",
            "content": f"Topic: {topic}\n\nSearch results:\n{search_output[:MAX_SEARCH_CHARS]}",
        }]},
        update,
    )
    research_notes = _last_message(reader_result)

    # ---------- Step 3: Write ----------
    update("✍️ Writing the report...")
    report = call_with_retry(writer_chain, {"topic": topic, "research": research_notes}, update)

    # ---------- Step 4: Critique ----------
    update("🧐 Reviewing the report...")
    critique = safe_critique(topic, report, update)

    # ---------- Step 5: Rewrite once if the score is low ----------
    # score 0 means the review failed, so we don't rewrite in that case
    rewritten = False
    if 0 < critique.score < MIN_GOOD_SCORE:
        update(f"🔁 Score {critique.score}/10 is low. Improving the report...")

        feedback = "\n".join(f"- {item}" for item in critique.improvements)
        research_with_feedback = (
            f"{research_notes}\n\n"
            f"A reviewer gave the previous draft {critique.score}/10. "
            f"Fix these issues in the new report:\n{feedback}"
        )

        report = call_with_retry(
            writer_chain, {"topic": topic, "research": research_with_feedback}, update
        )

        update("🧐 Reviewing the improved report...")
        critique = safe_critique(topic, report, update)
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